# shoe_analyzer.py
import cv2, numpy as np
from shapely.geometry import Point, Polygon
from app.config.settings import SHOE_CLASSES  # ✅ ĐÚNG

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

def mask_overlap_ratio(mask, roi_pts, img_shape):
    if not roi_pts or len(roi_pts) < 3:
        return 0.0
    
    H, W = img_shape
    roi_mask = np.zeros((H, W), dtype=np.uint8)
    
    # Đảm bảo roi_pts là array 2D với dtype int32
    roi_array = np.array(roi_pts, dtype=np.int32)
    if roi_array.ndim == 1:
        roi_array = roi_array.reshape(-1, 2)
    
    cv2.fillPoly(roi_mask, [roi_array], 1)
    
    intersection = cv2.bitwise_and(mask, roi_mask)
    roi_area = np.sum(roi_mask)
    if roi_area == 0:
        return 0.0
    
    overlap_ratio = np.sum(intersection) / roi_area
    return overlap_ratio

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

def assign_shoes_to_people(seg_res, centers, foot_roi_pts, H, W, overlap_th=0.05, draw_contours_cb=None):
    if seg_res is None or not hasattr(seg_res, 'masks') or seg_res.masks is None:
        return {}
    
    masks = seg_res.masks.data.cpu().numpy()
    classes = seg_res.boxes.cls.cpu().numpy()
    confs = seg_res.boxes.conf.cpu().numpy()
    
    shoe_in = {}
    
    for i, (cls, conf) in enumerate(zip(classes, confs)):
        if cls not in SHOE_CLASSES or conf < 0.3:
            continue
        
        mask = (masks[i] * 255).astype(np.uint8)
        mask = cv2.resize(mask, (W, H))
        
        if draw_contours_cb:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            draw_contours_cb(contours)
        
        ratio = mask_overlap_ratio(mask, foot_roi_pts, (H, W))
        
        if ratio >= overlap_th:
            # Tìm người gần nhất
            best_person = None
            best_dist = float('inf')
            
            for person_id, (cx, cy, _, _) in centers.items():
                dist = np.sqrt((cx - W//2)**2 + (cy - H//2)**2)
                if dist < best_dist:
                    best_dist = dist
                    best_person = person_id
            
            if best_person is not None:
                shoe_in[best_person] = True
    
    return shoe_in

