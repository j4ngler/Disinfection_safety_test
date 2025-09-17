# app/models/pose_detector.py
import os
import warnings

# Tắt auto download và verbose logs
os.environ["YOLO_VERBOSE"] = "False"
os.environ["ULTRALYTICS_OFFLINE"] = "True"  # ✅ NGĂN DOWNLOAD
warnings.filterwarnings("ignore")

from ultralytics import YOLO
from app.config.settings import TRACKER_TYPE, TRACKER_PER_CAM, TRACKER_CFGS

class PoseDetector:
    """
    Pose detection và tracking wrapper
    Extract từ detectors.py với clean interface
    """
    def __init__(self, model_path='models/yolov8s-pose.pt'):
        # Kiểm tra file tồn tại
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        self.model = YOLO(model_path)
        print(f"✅ Loaded local pose model: {model_path}")
    
    def detect_and_track(self, frame, camera_name, conf_threshold=0.5):
        """
        Detect people và track với pose keypoints
        
        Args:
            frame: Input frame (BGR)
            camera_name: Camera identifier  
            conf_threshold: Detection confidence threshold
            
        Returns:
            Detection results với boxes, keypoints, track IDs
        """
        # Get tracker config for this camera
        tracker = TRACKER_PER_CAM.get(camera_name, TRACKER_TYPE)
        tracker_cfg = TRACKER_CFGS.get(tracker, 'bytetrack.yaml')
        
        # Run detection + tracking
        results = self.model.track(
            frame,
            conf=conf_threshold,
            persist=True,
            verbose=False,
            tracker=tracker_cfg
        )
        
        return results[0] if results else None
    
    def detect_only(self, frame, conf_threshold=0.5):
        """Detection only without tracking"""
        results = self.model(frame, conf=conf_threshold, verbose=False)
        return results[0] if results else None

