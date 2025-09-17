# app/models/model_manager.py
import os
from .reid_backbone import ReIDBackbone
from .pose_detector import PoseDetector

class ModelManager:
    """
    Centralized model loading và management
    """
    def __init__(self, model_config):
        self.config = model_config
        self.models = {}
        
    def load_all(self):
        """Load all required models"""
        print("Loading AI models...")
        
        # Load pose detection model
        self.models['pose'] = self._load_pose_model()
        
        # Load ReID model
        self.models['reid'] = self._load_reid_model()
        
        # PPE and shoe models (optional)
        if self.config.get('load_ppe', False):
            self.models['ppe'] = self._load_ppe_model()
            
        if self.config.get('load_shoe', False):
            self.models['shoe'] = self._load_shoe_model()
        
        print(f"Loaded {len(self.models)} models successfully")
        return self.models
    
    def _load_pose_model(self):
        """Load pose detection model"""
        model_path = self.config.get('pose_model', 'models/yolov8s-pose.pt')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Pose model not found: {model_path}")
        return PoseDetector(model_path)
    
    def _load_reid_model(self):
        """Load ReID model"""
        model_type = self.config.get('reid_type', 'auto')
        device = self.config.get('device', None)
        return ReIDBackbone(model_type=model_type, device=device)
    
    def _load_ppe_model(self):
        """Load PPE detection model (optional)"""
        model_path = self.config.get('ppe_model', 'models/ppe.pt')
        if os.path.exists(model_path):
            from ultralytics import YOLO
            return YOLO(model_path)
        return None
    
    def _load_shoe_model(self):
        """Load shoe segmentation model (optional)"""
        model_path = self.config.get('shoe_model', 'models/best_segment.pt')
        if os.path.exists(model_path):
            from ultralytics import YOLO
            return YOLO(model_path)
        return None
    
    def get_model(self, model_name):
        """Get specific model"""
        return self.models.get(model_name)
    
    def reload_model(self, model_name):
        """Reload specific model"""
        if model_name == 'pose':
            self.models['pose'] = self._load_pose_model()
        elif model_name == 'reid':
            self.models['reid'] = self._load_reid_model()
        elif model_name == 'ppe':
            self.models['ppe'] = self._load_ppe_model()
        elif model_name == 'shoe':
            self.models['shoe'] = self._load_shoe_model()
        else:
            raise ValueError(f"Unknown model: {model_name}")
