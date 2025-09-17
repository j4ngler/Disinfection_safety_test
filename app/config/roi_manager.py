#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Giám sát pipeline nối tiếp tại cổng vào:
1) Corridor spray (hành lang)
2) Shoe change (ra khỏi cả queue & basin)
3) Foot disinfection (mask dép overlap ROI)
4) Hand wash (ở trong bồn rửa)
- Có ReID (OSNet) để trích xuất embedding.
- Segmentation dép để xác định nhúng chân vững hơn.
"""

import os, cv2, time, logging, warnings, threading
import numpy as np
from queue import Queue
from shapely.geometry import Point, Polygon
from ultralytics import YOLO
from datetime import datetime
from dataclasses import dataclass, field
from app.models.reid_backbone import ReIDExtractor

# ==== TẮT LOG ====
os.environ["YOLO_VERBOSE"] = "False"
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)

# ==== CẤU HÌNH ====
CAM_SRC       = 'rtsp://admin:OANIHC@192.168.100.160:554/cam/realmonitor?channel=1&subtype=0'
POSE_MODEL    = "yolov8s-pose.pt"
PPE_MODEL     = "ppe.pt"
SHOE_SEG_MODEL= "best_segment.pt"

CONF_POSE     = 0.35
CONF_PPE      = 0.3
CONF_SHOE     = 0.35

TARGET_W      = 1920
TARGET_H      = 1080

# Thời gian yêu cầu cho từng công đoạn (giây)
REQ_CORRIDOR           = 10.0
REQ_SHOE_CHANGE        = 15.0
REQ_FOOT_DISINFECTION  = 20.0
REQ_HAND_WASH          = 30.0

MISS_FORGET_SECONDS    = 5

# Lớp dép trong model segmentation
SHOE_CLASSES = {"shoe", "slipper", "sandal", "dep", "Giay", "Sandal"}

# ==== ROI CÁC KHU VỰC ====
QUEUE_ROI_PTS = [(1859,312),(859,334),(749,336),(739,1081),(861,1210),
                 (969,1238),(1340,1220),(1750,1209),(1889,1145),(1929,1120),
                 (1941,829),(1932,350),(1919,310),(1858,314)]
BASIN_ROI_PTS = [(1454,801),(1338,818),(1330,912),(1469,987),(1585,970),(1592,850)]
FOOT_DISINFECTION_ROI_PTS = [(800,600),(1000,600),(1000,800),(800,800)]  # cần chỉnh theo thực tế

QUEUE_ROI = Polygon(QUEUE_ROI_PTS)
BASIN_ROI = Polygon(BASIN_ROI_PTS)
FOOT_DISINFECTION_ROI = Polygon(FOOT_DISINFECTION_ROI_PTS)

# ==== UI ====
cv2.namedWindow("3 Cong Doan Monitor", cv2.WINDOW_NORMAL)
cv2.resizeWindow("3 Cong Doan Monitor", TARGET_W, TARGET_H)

# ==== TIỆN ÍCH ====
def in_roi(pt, roi_polygon: Polygon):
    return roi_polygon.contains(Point(pt))

def draw_poly(img, pts, color, thick=3):
    cv2.polylines(img, [np.array(pts, np.int32)], True, color, thick)

def segm_to_binary_mask(mask_data):
    if mask_data is None:
        return []
    try:
        m = mask_data.cpu().numpy()
    except:
        m = mask_data
    if m.ndim == 3:
        return [(m[i] > 0.5).astype(np.uint8) for i in range(m.shape[0])]
    return []

def mask_overlap_ratio(binary_mask: np.ndarray, roi_pts, shape_hw):
    h, w = shape_hw
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [np.array(roi_pts, np.int32)], 1)
    if binary_mask.shape != roi_mask.shape:
        binary_mask = cv2.resize(binary_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    inter = np.logical_and(binary_mask > 0, roi_mask > 0).sum()
    area = (binary_mask > 0).sum() + 1e-6
    return float(inter) / float(area)

def associate_points_to_ids(points, centers):
    out = {}
    for idx, (sx, sy) in enumerate(points):
        best_uid, best_d = None, 1e9
        for uid, (px, py, _, _) in centers.items():
            d = abs(px - sx) + abs(py - sy)
            if d < best_d:
                best_uid, best_d = uid, d
        if best_uid is not None:
            out.setdefault(best_uid, []).append(idx)
    return out

# ==== WORKFLOW: Pipeline nối tiếp nhiều công đoạn ====
@dataclass
class StageConfig:
    name: str
    signal_key: str
    required_time: float
    continuous: bool = False  # nếu True, rời khỏi reset thời gian stage

@dataclass
class StageRuntime:
    t: float = 0.0
    done: bool = False

@dataclass
class PipelineState:
    stages: list[StageConfig] = field(default_factory=list)
    runtime: list[StageRuntime] = field(default_factory=list)
    tick: float = 0.0

def init_pipeline(stages_cfg: list[StageConfig]) -> PipelineState:
    return PipelineState(stages=stages_cfg, runtime=[StageRuntime() for _ in stages_cfg], tick=0.0)

def update_pipeline(p: PipelineState, now: float, signals: dict):
    if p.tick == 0.0:
        p.tick = now
        return
    dt = max(0.0, now - p.tick)
    p.tick = now
    for cfg, rt in zip(p.stages, p.runtime):
        if rt.done:
            continue
        active = bool(signals.get(cfg.signal_key, False))
        if active:
            rt.t += dt
            if rt.t >= cfg.required_time:
                rt.done = True
        elif cfg.continuous:
            rt.t = 0.0
        break  # chỉ tích lũy 1 stage cùng lúc

def pipeline_status(p: PipelineState):
    total = sum(rt.t for rt in p.runtime)
    done_all = all(rt.done for rt in p.runtime)
    return {
        "stages": [{"name": c.name, "t": r.t, "req": c.required_time, "done": r.done}
                   for c, r in zip(p.stages, p.runtime)],
        "total_time": total,
        "done_all": done_all
    }

# ==== STATE ====
states = {}      # uid -> dict runtime (last_seen, feat, feat_ts,...)
pipelines = {}   # uid -> PipelineState
frame_queue = Queue(maxsize=5)
stop_event  = threading.Event()

# ==== THREAD 1: Capture ====
def capture_worker(src, q, stop):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("Không mở được camera")
        stop.set()
        return
    while not stop.is_set():
        ok, frame = cap.read()
        if ok and not q.full():
            q.put(frame)
    cap.release()

# ==== THREAD 2: Processing ====
def process_worker(q, stop):
    pose_model = YOLO(POSE_MODEL)
    ppe_model  = YOLO(PPE_MODEL)
    shoe_model = YOLO(SHOE_SEG_MODEL)
    reid       = ReIDExtractor()

    # cấu hình pipeline
    stages_cfg = [
        StageConfig(name="corridor_spray",    signal_key="in_queue",            required_time=REQ_CORRIDOR,          continuous=False),
        StageConfig(name="shoe_change",       signal_key="in_shoe_change_area", required_time=REQ_SHOE_CHANGE,       continuous=False),
        StageConfig(name="foot_disinfection", signal_key="shoe_in_disinfect",   required_time=REQ_FOOT_DISINFECTION, continuous=True),
        StageConfig(name="hand_wash",         signal_key="in_basin",            required_time=REQ_HAND_WASH,         continuous=True),
    ]

    frame_idx = 0

    cv2.namedWindow("3 Cong Doan Monitor", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("3 Cong Doan Monitor", TARGET_W, TARGET_H)

    while not stop.is_set():
        try:
            frame = q.get(timeout=0.5)
        except:
            continue

        frame = cv2.resize(frame, (TARGET_W, TARGET_H))
        now = time.time()
        H, W = frame.shape[:2]

        # 1) POSE track (ID người)
        res = pose_model.track(frame, conf=CONF_POSE, persist=True, verbose=False, tracker="bytetrack.yaml")[0]
        ids = res.boxes.id
        centers = {}

        if ids is not None:
            for i, tid in enumerate(ids):
                if tid is None: continue
                uid = int(tid.item())
                xyxy = res.boxes.xyxy[i].cpu().numpy()
                cx, cy = (xyxy[0]+xyxy[2])//2, (xyxy[1]+xyxy[3])//2
                kps = res.keypoints.xy[i].cpu().numpy().astype(int)
                centers[uid] = (int(cx), int(cy), xyxy, kps)
                st = states.get(uid)
                if st is None:
                    st = {'last_seen': now}
                    states[uid] = st
                st['last_seen'] = now
                if pipelines.get(uid) is None:
                    p = init_pipeline(stages_cfg)
                    p.tick = now
                    pipelines[uid] = p

        # 2) PPE detect (nếu cần overlay áo) – có thể bỏ nếu chưa dùng
        _ = ppe_model(frame, conf=CONF_PPE, verbose=False)

        # 3) Segmentation dép -> tính shoe_in_disinfect
        seg_res = shoe_model(frame, conf=CONF_SHOE, verbose=False)
        shoe_masks, shoe_points = [], []
        for det in seg_res:
            names = det.names
            masks = segm_to_binary_mask(det.masks.data if det.masks is not None else None)
            if det.boxes is None: continue
            bxyxy = det.boxes.xyxy.cpu().numpy() if det.boxes.xyxy is not None else []
            bcls  = det.boxes.cls.cpu().numpy().astype(int) if det.boxes.cls is not None else []
            for idx, (box, cid) in enumerate(zip(bxyxy, bcls)):
                lbl = names[int(cid)]
                if lbl not in SHOE_CLASSES: continue
                x1,y1,x2,y2 = map(int, box)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                m = masks[idx] if idx < len(masks) else np.zeros((H,W), dtype=np.uint8)
                shoe_masks.append(m); shoe_points.append((cx,cy))

        shoe_in_disinfect_by_uid = {}
        if shoe_points and centers:
            assign = associate_points_to_ids(shoe_points, centers)
            for uid, idx_list in assign.items():
                in_any = False
                for k in idx_list:
                    m = shoe_masks[k]
                    ratio = mask_overlap_ratio(m, FOOT_DISINFECTION_ROI_PTS, (H, W))
                    if ratio >= 0.05:
                        in_any = True
                        overlay = (m>0).astype(np.uint8)*255
                        cnts,_ = cv2.findContours(overlay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(frame, cnts, -1, (0,255,0), 2)
                shoe_in_disinfect_by_uid[uid] = in_any

        # 4) ReID mỗi 5 khung
        frame_idx += 1
        if ids is not None and frame_idx % 5 == 0:
            crops, metas = [], []
            xyxys = res.boxes.xyxy.cpu().numpy()
            for i, tid in enumerate(ids):
                if tid is None: continue
                uid = int(tid.item())
                x1,y1,x2,y2 = map(int, xyxys[i])
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(W-1, x2); y2 = min(H-1, y2)
                if (x2 - x1) < 40 or (y2 - y1) < 80: continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0: continue
                crops.append(crop); metas.append(uid)
            if crops:
                feats = reid(crops)
                ts = time.time()
                for uid, feat in zip(metas, feats):
                    st = states.get(uid)
                    if st is None: continue
                    st['feat'] = feat.tolist()
                    st['feat_ts'] = ts

        # 5) Cập nhật pipeline cho từng người và hiển thị
        if ids is not None:
            for i, tid in enumerate(ids):
                if tid is None: continue
                uid = int(tid.item())
                if uid not in centers: continue
                cx, cy, xyxy, kps = centers[uid]

                # Tín hiệu pipeline
                in_queue  = in_roi((cx,cy), QUEUE_ROI)
                in_basin  = in_roi((cx,cy), BASIN_ROI)
                shoe_in   = shoe_in_disinfect_by_uid.get(uid, False)
                in_shoe_change_area = (not in_queue) and (not in_basin)

                signals = {
                    "in_queue": in_queue,
                    "in_shoe_change_area": in_shoe_change_area,
                    "shoe_in_disinfect": shoe_in,
                    "in_basin": in_basin
                }
                p = pipelines.get(uid)
                if p:
                    update_pipeline(p, now, signals)
                    stat = pipeline_status(p)

                    # Vẽ khung + tiến độ stage hiện tại
                    x1,y1,x2,y2 = map(int, xyxy)
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,255),2)
                    # stage đang chạy là stage đầu tiên chưa done
                    cur = next((s for s in stat["stages"] if not s["done"]), None)
                    if cur:
                        pct = min(1.0, cur["t"]/cur["req"])
                        bar_w = 120
                        cv2.rectangle(frame,(x1,y1-12),(x1+int(bar_w*pct),y1-4),(0,255,0),-1)
                        cv2.putText(frame, f"{cur['name']} {cur['t']:.1f}/{cur['req']:.0f}s",
                                    (x1, max(0,y1-18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
                    else:
                        if stat["done_all"]:
                            cv2.putText(frame, "DONE", (x1, max(0,y1-12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                    # (debug) ReID
                    if states.get(uid, {}).get('feat') is not None:
                        cv2.putText(frame, f"id:{uid} emb:256d", (x1, max(0,y1-28)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)

        # 6) Dọn người mất tín hiệu
        now_t = now
        for u in list(states.keys()):
            if now_t - states[u]['last_seen'] >= MISS_FORGET_SECONDS:
                states.pop(u, None)
                pipelines.pop(u, None)

        # 7) Vẽ ROI
        draw_poly(frame, QUEUE_ROI_PTS, (255,0,0), 3)
        draw_poly(frame, BASIN_ROI_PTS, (0,255,255), 3)
        draw_poly(frame, FOOT_DISINFECTION_ROI_PTS, (0,255,0), 3)

        # 8) Hiển thị tổng quan
        total_people = len(states)
        done_people = sum(1 for u in pipelines if pipelines[u] and pipeline_status(pipelines[u])["done_all"])
        cv2.putText(frame, f"Tong: {total_people} | Hoan tat: {done_people}",
                    (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow("3 Cong Doan Monitor", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cv2.destroyAllWindows()

# ==== KHỞI CHẠY THREADS ====
t1 = threading.Thread(target=capture_worker, args=(CAM_SRC, frame_queue, stop_event), daemon=True)
t2 = threading.Thread(target=process_worker, args=(frame_queue, stop_event), daemon=True)
t1.start(); t2.start()
try:
    while not stop_event.is_set():
        time.sleep(0.1)
except KeyboardInterrupt:
    stop_event.set()
t1.join(); t2.join()