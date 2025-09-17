# app/config/settings.py
import os
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

# ===== Camera Configuration =====
CAM_LIST = [
    {"name": "cam_01", "src": 0},
    {"name": "cam_02", "src": 1},
]

# ===== Model Paths =====
POSE_MODEL = 'models/yolov8s-pose.pt'
PPE_MODEL = 'models/ppe.pt'
SHOE_SEG_MODEL = 'models/best_segment.pt'
REID_MODEL = 'models/reid_enhanced.pth'

# ===== Detection Thresholds =====
CONF_POSE = 0.5
CONF_PPE = 0.4
CONF_SHOE = 0.6
SHOE_OVERLAP_TH = 0.05
SHOE_CLASSES = {"0", "shoe", "slipper", "sandal", "dep", "Giay", "Sandal"}

# ===== Tracker Configuration =====
TRACKER_TYPE = 'bytetrack'
TRACKER_PER_CAM = {}
TRACKER_CFGS = {
    'bytetrack': 'bytetrack.yaml',
    'strongsort': 'app/trackers/strongsort.yaml'
}

# ===== Display Settings =====
TARGET_W, TARGET_H = 1280, 720
MISS_FORGET_SECONDS = 5.0

# ===== Pipeline Requirements =====
REQ_CORRIDOR = 10.0
REQ_SHOE_CHANGE = 15.0
REQ_FOOT_DISINFECT = 20.0
REQ_HAND_WASH = 30.0

# ===== MQTT Configuration =====
MQTT_HOST = "123.30.140.221"
MQTT_PORT = 1883
MQTT_USER = "iotuser"
MQTT_PASS = "ecomes"
MQTT_TOPIC_RAW = 'tracks/raw'
MQTT_TOPIC_GLOBAL = 'tracks/global'

# ===== Fusion Settings =====
APP_MATCH_TH = 0.45
FUSION_BUFFER_MS = 1500

# ===== ROI Configuration =====
ROI_DIR = 'config'
ROI_SINGLE_FILE = os.path.join(ROI_DIR, 'roi.json')

# Fallback ROI definitions
_FALLBACK_QUEUE = [(1859,312),(859,334),(749,336),(739,1081),(861,1210),
                   (969,1238),(1340,1220),(1750,1209),(1889,1145),(1929,1120),
                   (1941,829),(1932,350),(1919,310),(1858,314)]
_FALLBACK_BASIN = [(1454,801),(1338,818),(1330,912),(1469,987),(1585,970),(1592,850)]
_FALLBACK_FOOT = [(800,600),(1000,600),(1000,800),(800,800)]

@dataclass
class CameraConfig:
    """Camera configuration"""
    name: str
    src: int
    tracker: Optional[str] = None

@dataclass
class ModelConfig:
    """Model configuration"""
    pose_model: str = POSE_MODEL
    ppe_model: str = PPE_MODEL
    shoe_model: str = SHOE_SEG_MODEL
    reid_model: str = REID_MODEL
    reid_type: str = 'auto'
    device: Optional[str] = None
    load_ppe: bool = False
    load_shoe: bool = False

@dataclass
class FusionConfig:
    """Fusion service configuration"""
    match_threshold: float = APP_MATCH_TH
    buffer_ms: int = FUSION_BUFFER_MS
    gallery_ttl: float = 120.0
    gid_lock_ms: int = 5000
    cam_reuse_threshold: float = 3.0

@dataclass
class MQTTConfig:
    """MQTT configuration"""
    host: str = MQTT_HOST
    port: int = MQTT_PORT
    username: str = MQTT_USER
    password: str = MQTT_PASS
    topic_raw: str = MQTT_TOPIC_RAW
    topic_global: str = MQTT_TOPIC_GLOBAL

@dataclass
class AppConfig:
    """Main application configuration"""
    cameras: List[CameraConfig]
    models: ModelConfig
    fusion: FusionConfig
    mqtt: MQTTConfig
    display_size: tuple = (TARGET_W, TARGET_H)
    miss_forget_seconds: float = MISS_FORGET_SECONDS

def _load_roi_from_file():
    """Load ROI from JSON file"""
    if os.path.exists(ROI_SINGLE_FILE):
        try:
            with open(ROI_SINGLE_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                # Try to get default or first available camera config
                roi_data = data.get('default') or next(iter(data.values()), None)
                if roi_data and isinstance(roi_data, dict):
                    queue = roi_data.get('queue')
                    basin = roi_data.get('basin') 
                    foot = roi_data.get('foot')
                    
                    if queue and basin and foot:
                        return queue, basin, foot
        except Exception as e:
            print(f"Error loading ROI file: {e}")
    
    # Return fallback
    return _FALLBACK_QUEUE, _FALLBACK_BASIN, _FALLBACK_FOOT

# Load ROI on import
QUEUE_ROI_PTS, BASIN_ROI_PTS, FOOT_DISINFECTION_ROI_PTS = _load_roi_from_file()

def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load application configuration
    
    Args:
        config_path: Path to config file (optional)
        
    Returns:
        AppConfig instance
    """
    # Create camera configs
    cameras = [CameraConfig(name=cam["name"], src=cam["src"]) for cam in CAM_LIST]
    
    # Create model config
    models = ModelConfig()
    
    # Create fusion config
    fusion = FusionConfig()
    
    # Create MQTT config
    mqtt = MQTTConfig()
    
    # Create main config
    config = AppConfig(
        cameras=cameras,
        models=models,
        fusion=fusion,
        mqtt=mqtt
    )
    
    # Load from file if provided
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                file_config = json.load(f)
            # TODO: Override config with file values
        except Exception as e:
            print(f"Error loading config file: {e}")
    
    return config

def get_roi_for_camera(camera_name: str):
    """Get ROI points for specific camera"""
    # For now, return same ROI for all cameras
    # TODO: Load camera-specific ROI
    return QUEUE_ROI_PTS, BASIN_ROI_PTS, FOOT_DISINFECTION_ROI_PTS
