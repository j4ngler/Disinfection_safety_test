# app/pipeline/safety_monitor.py
from shapely.geometry import Point, Polygon

class SafetyMonitor:
    """
    Safety monitoring cho ROI và pipeline compliance
    """
    def __init__(self, roi_config):
        self.queue_roi = self._safe_polygon(roi_config.get('queue'))
        self.basin_roi = self._safe_polygon(roi_config.get('basin'))
        self.foot_roi = self._safe_polygon(roi_config.get('foot'))
    
    def _safe_polygon(self, pts):
        if not pts or len(pts) < 3:
            return None
        try:
            return Polygon(pts)
        except:
            return None
    
    def check_safety_compliance(self, detections, keypoints=None):
        """Check safety compliance cho detected people"""
        compliance_status = {}
        
        if not detections or not detections.boxes:
            return compliance_status
        
        ids = detections.boxes.id
        if ids is None:
            return compliance_status
        
        xyxys = detections.boxes.xyxy.cpu().numpy()
        
        for i, tid in enumerate(ids):
            if tid is None:
                continue
            
            uid = int(tid.item())
            x1, y1, x2, y2 = map(int, xyxys[i])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            
            # ROI checks
            in_queue = self.queue_roi.contains(Point(cx, cy)) if self.queue_roi else False
            in_basin = self.basin_roi.contains(Point(cx, cy)) if self.basin_roi else False
            in_shoe_change = (not in_queue) and (not in_basin)
            
            # Keypoint analysis for hand washing
            forearm_in_basin = False
            if keypoints and i < len(keypoints):
                kps = keypoints[i]
                if len(kps) >= 11:
                    le, re = kps[7], kps[8]  # elbows
                    lw, rw = kps[9], kps[10]  # wrists
                    forearm_in_basin = self._forearm_in_sink(le, lw, re, rw, self.basin_roi)
            
            compliance_status[uid] = {
                'in_queue': in_queue,
                'in_basin': in_basin,
                'in_shoe_change_area': in_shoe_change,
                'forearm_in_basin': in_basin and forearm_in_basin,
                'center': (cx, cy),
                'bbox': (x1, y1, x2, y2)
            }
        
        return compliance_status
    
    def _forearm_in_sink(self, le, lw, re, rw, basin_roi, thresh=3):
        """Check if forearms are in sink"""
        if basin_roi is None:
            return False
        
        pts = []
        for (e, w) in ((le, lw), (re, rw)):
            if e[0] > 0 and w[0] > 0:  # Valid keypoints
                for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                    px = int(e[0] + t*(w[0]-e[0]))
                    py = int(e[1] + t*(w[1]-e[1]))
                    pts.append((px, py))
        
        return sum(basin_roi.contains(Point(p)) for p in pts) >= thresh
