# app/processing/feature_extractor.py
import cv2
import numpy as np
import threading
from typing import List, Tuple, Optional, Dict, Any

REID_LOCK = threading.Lock()

class FeatureExtractor:
    """
    Trích xuất features từ detections cho ReID
    """
    
    def __init__(self, reid_backbone, min_crop_size: int = 64, blur_threshold: float = 100.0):
        self.reid_backbone = reid_backbone
        self.min_crop_size = min_crop_size
        self.blur_threshold = blur_threshold
    
    def extract_crops_from_detections(self, frame: np.ndarray, detections: List[Dict]) -> Tuple[List[np.ndarray], List[int]]:
        """
        Trích xuất crops từ detections
        
        Args:
            frame: Khung hình gốc
            detections: List các detection với bbox và track_id
            
        Returns:
            Tuple[crops, track_ids]
        """
        crops = []
        track_ids = []
        
        h, w = frame.shape[:2]
        
        for det in detections:
            # Lấy thông tin detection
            track_id = det.get('track_id')
            bbox = det.get('bbox')
            
            if track_id is None or bbox is None:
                continue
                
            x1, y1, x2, y2 = map(int, bbox)
            
            # Kiểm tra bbox hợp lệ
            if x1 >= x2 or y1 >= y2:
                continue
                
            # Giới hạn bbox trong frame
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            crop_w = x2 - x1
            crop_h = y2 - y1
            
            # Kiểm tra kích thước tối thiểu
            if crop_w < self.min_crop_size or crop_h < self.min_crop_size:
                continue
            
            # Trích xuất crop
            crop = frame[y1:y2, x1:x2]
            
            if crop.size == 0:
                continue
            
            # Kiểm tra độ mờ (blur)
            if self._is_too_blurry(crop):
                continue
                
            crops.append(crop)
            track_ids.append(track_id)
        
        return crops, track_ids
    
    def _is_too_blurry(self, crop: np.ndarray) -> bool:
        """
        Kiểm tra crop có quá mờ không
        """
        if crop.size == 0:
            return True
            
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return blur_score < self.blur_threshold
    
    def extract_features(self, crops: List[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Trích xuất features từ crops với thread safety
        
        Args:
            crops: List các crop images
            
        Returns:
            Tuple[global_features, stripe_features] hoặc (None, None) nếu lỗi
        """
        if not crops:
            return None, None
            
        try:
            with REID_LOCK:  # Thread safety cho ReID model
                global_feats, stripe_feats = self.reid_backbone.extract_features(crops)
                
                if global_feats is None or len(global_feats) == 0:
                    return None, None
                    
                return global_feats, stripe_feats
                
        except Exception as e:
            print(f"[ERROR] Feature extraction failed: {e}")
            import traceback
            print(traceback.format_exc())
            return None, None
