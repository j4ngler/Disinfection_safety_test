# app/camera_worker.py
import cv2, time, threading
import numpy as np
from queue import Queue
from shapely.geometry import Point, Polygon
from app.models.pose_detector import PoseDetector
from app.models.reid_backbone import ReIDBackbone
from app.processing.fusion_service import FusionService
from app.pipeline.workflow_engine import StageConfig, init_pipeline, update_pipeline, pipeline_status
from app.communication.mqtt_client import MqttClient
from app.config.settings import *
from threading import Lock

DEBUG_SHOE = False
REID_LOCK = Lock()

class CameraWorker:
    """
    Camera worker đơn giản và hiệu quả
    """
    def __init__(self, cam_name, cam_src, fusion_service, shutdown_event):
        self.cam_name = cam_name
        self.cam_src = cam_src
        self.shutdown_event = shutdown_event
        # Shared fusion service for cross-camera GID consistency
        self.fusion_service = fusion_service
        
        # Initialize components
        self.pose_detector = PoseDetector()
        self.reid = ReIDBackbone()
        
        # State tracking
        self.states = {}
        self.pipelines = {}
        self.frame_idx = 0
        
        # ROI setup
        self.queue_roi = self._safe_polygon(QUEUE_ROI_PTS)
        self.basin_roi = self._safe_polygon(BASIN_ROI_PTS)
        
        # MQTT
        self.mqtt = MqttClient(client_id=f'cam-{cam_name}')
        
        # Pipeline stages
        self.stages_cfg = [
            StageConfig("corridor_spray", "in_queue", REQ_CORRIDOR, False),
            StageConfig("shoe_change", "in_shoe_change_area", REQ_SHOE_CHANGE, False),
            StageConfig("foot_disinfection", "shoe_in_disinfect", REQ_FOOT_DISINFECT, True),
            StageConfig("hand_wash", "forearm_in_basin", REQ_HAND_WASH, True),
        ]
    
    def _safe_polygon(self, pts):
        """Tạo polygon an toàn"""
        if not pts or len(pts) < 3:
            return None
        try:
            return Polygon(pts)
        except:
            return None
    
    def extract_crops_and_features(self, frame, res):
        """Trích xuất crops và features"""
        if not res or not res.boxes or res.boxes.id is None:
            return [], []
        
        ids = res.boxes.id
        xyxys = res.boxes.xyxy.cpu().numpy()
        crops, metas = [], []
        H, W = frame.shape[:2]
        
        for i, tid in enumerate(ids):
            if tid is None:
                continue
                
            uid = int(tid.item())
            x1, y1, x2, y2 = map(int, xyxys[i])
            
            # Expand với margin
            margin = 25
            x1 = max(0, x1 - margin)
            y1 = max(0, y1 - margin) 
            x2 = min(W-1, x2 + margin)
            y2 = min(H-1, y2 + margin)
            
            # Kiểm tra kích thước (nới lỏng)
            if (x2-x1) < 40 or (y2-y1) < 80:
                continue
            
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # Kiểm tra blur (nới lỏng)
            blur_val = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            if blur_val < 20:
                continue
                
            crops.append(crop)
            metas.append(uid)
        
        return crops, metas
    
    def process_reid(self, frame, res=None):
        """Xử lý ReID mỗi frame"""
        self.frame_idx += 1
        if self.frame_idx % 1 != 0:
            return
        
        # Detect và track (nếu chưa có)
        if res is None:
            res = self.pose_detector.detect_and_track(frame, self.cam_name)
        
        # Extract crops
        crops, metas = self.extract_crops_and_features(frame, res)
        
        if not crops:
            return
        
        try:
            # Extract ReID features
            with REID_LOCK:
                feats_g, feats_v = self.reid.extract_features(crops)
            
            if feats_g is not None and len(feats_g) > 0:
                # Gửi tới fusion service
                self.fusion_service.process({
                    'cam': self.cam_name,
                    'tids': metas,
                    'G': feats_g.tolist() if hasattr(feats_g, 'tolist') else feats_g,
                    'V': feats_v.tolist() if hasattr(feats_v, 'tolist') else feats_v,
                    'timestamp': time.time()
                })
                
        except Exception as e:
            print(f"ReID error: {e}")
    
    def update_pipeline(self, uid, center, kps, now):
        """Cập nhật pipeline cho person"""
        cx, cy = center[:2]
        
        # ROI checks
        in_queue = self.queue_roi.contains(Point(cx, cy)) if self.queue_roi else False
        in_basin = self.basin_roi.contains(Point(cx, cy)) if self.basin_roi else False
        in_shoe_change_area = (not in_queue) and (not in_basin)
        
        # Hand washing check
        forearm_in_basin = False
        if len(kps) >= 11 and in_basin:
            le, re = kps[7], kps[8]  # elbows
            lw, rw = kps[9], kps[10]  # wrists
            forearm_in_basin = self._forearm_in_sink(le, lw, re, rw)
        
        signals = {
            "in_queue": in_queue,
            "in_shoe_change_area": in_shoe_change_area,
            "shoe_in_disinfect": False,  # TODO: implement
            "forearm_in_basin": forearm_in_basin,
        }
        
        # Update pipeline
        if uid not in self.pipelines:
            self.pipelines[uid] = init_pipeline(self.stages_cfg)
        
        update_pipeline(self.pipelines[uid], now, signals)
    
    def _forearm_in_sink(self, le, lw, re, rw, thresh=3):
        """Kiểm tra tay trong bồn rửa"""
        if not self.basin_roi:
            return False
        
        pts = []
        for (e, w) in ((le, lw), (re, rw)):
            if e[0] > 0 and w[0] > 0:
                for t in (0.0, 0.5, 1.0):
                    px = int(e[0] + t*(w[0]-e[0]))
                    py = int(e[1] + t*(w[1]-e[1]))
                    pts.append((px, py))
        
        return sum(self.basin_roi.contains(Point(p)) for p in pts) >= thresh
    
    def render_frame(self, frame, res=None):
        """Render tracking info lên frame"""
        now = time.time()
        
        # Get detections (nếu chưa có)
        if res is None:
            res = self.pose_detector.detect_and_track(frame, self.cam_name)
        if not res or not res.boxes or res.boxes.id is None:
            return frame
        
        ids = res.boxes.id
        xyxys = res.boxes.xyxy.cpu().numpy()
        keypoints = res.keypoints.xy.cpu().numpy() if res.keypoints else None
        
        for i, tid in enumerate(ids):
            if tid is None:
                continue
                
            uid = int(tid.item())
            x1, y1, x2, y2 = map(int, xyxys[i])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            
            # Update states
            kps = keypoints[i] if keypoints is not None and i < len(keypoints) else []
            self.states.setdefault(uid, {})['last_seen'] = now
            
            # Update pipeline
            self.update_pipeline(uid, (cx, cy), kps, now)
            
            # Draw bbox và IDs
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(frame, f"ID:{uid}", (x1, max(0, y1-8)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            
            # Draw Global ID
            gid = self.fusion_service.get_gid(self.cam_name, uid) if self.fusion_service else None
            if gid is not None:
                cv2.putText(frame, f"GID:{gid}", (x1, max(0, y1-26)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, f"GID:--", (x1, max(0, y1-26)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
            
            # Draw pipeline progress
            if uid in self.pipelines:
                stat = pipeline_status(self.pipelines[uid])
                cur = next((s for s in stat["stages"] if not s["done"]), None)
                if cur:
                    pct = min(1.0, cur["t"]/cur["req"])
                    cv2.rectangle(frame, (x1, y1-12), (x1+int(120*pct), y1-4), (0, 255, 0), -1)
                    cv2.putText(frame, f"{cur['name'][:8]} {cur['t']:.1f}s",
                               (x1, max(0, y1-18)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Cleanup old states
        current_ids = set(int(tid.item()) for tid in ids if tid is not None)
        for uid in list(self.states.keys()):
            if now - self.states[uid]['last_seen'] >= MISS_FORGET_SECONDS:
                self.states.pop(uid, None)
                self.pipelines.pop(uid, None)
        
        return frame
    
    def capture_worker(self, q, stop):
        """Camera capture worker"""
        print(f"Opening camera: {self.cam_src}")
        
        cam_src = int(self.cam_src) if str(self.cam_src).isdigit() else self.cam_src
        
        # Try different backends
        cap = None
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(cam_src, backend)
            if cap.isOpened():
                print(f"Camera opened with backend: {backend}")
                break
            cap.release()
        
        if not cap or not cap.isOpened():
            print("Cannot open camera")
            stop.set()
            return
        
        while not stop.is_set():
            ok, frame = cap.read()
            if ok:
                if not q.full():
                    q.put(frame)
                else:
                    try:
                        q.get_nowait()
                        q.put(frame)
                    except:
                        pass
            else:
                time.sleep(0.01)
        
        cap.release()
    
    def run(self):
        """Main processing loop"""
        q = Queue(maxsize=10)
        
        # Start capture thread
        cap_thread = threading.Thread(target=self.capture_worker, args=(q, self.shutdown_event), daemon=True)
        cap_thread.start()
        
        # Setup display
        win_name = f"PPE Monitor - {self.cam_name}"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, TARGET_W, TARGET_H)
        
        try:
            while not self.shutdown_event.is_set():
                try:
                    frame = q.get(timeout=1.0)
                except:
                    continue
                
                # Resize frame
                frame = cv2.resize(frame, (TARGET_W, TARGET_H))
                
                # Detect & track once, reuse for ReID + render
                res = self.pose_detector.detect_and_track(frame, self.cam_name)
                # Process ReID
                self.process_reid(frame, res)
                
                # Render display
                display_frame = self.render_frame(frame, res)
                
                # Show frame
                cv2.imshow(win_name, display_frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC key
                    break
        
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown_event.set()
            cap_thread.join(timeout=2)
            cv2.destroyAllWindows()

# Backward compatibility functions
def run_one_camera(cam_name, cam_src, fusion_service, shutdown_event):
    """Run one camera worker - backward compatibility"""
    worker = CameraWorker(cam_name, cam_src, fusion_service, shutdown_event)
    worker.run()

def main(cam_name, cam_src, fusion_service, shutdown_event):
    """Main function - backward compatibility"""
    run_one_camera(cam_name, cam_src, fusion_service, shutdown_event)