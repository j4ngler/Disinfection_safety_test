# app/communication/data_publisher.py
import time
from .mqtt_client import MqttClient
from app.config.settings import MQTT_TOPIC_RAW

class DataPublisher:
    """
    Data publishing service for tracking results
    """
    def __init__(self, client_id_suffix='publisher'):
        self.mqtt = MqttClient(f'ppe_{client_id_suffix}')
    
    def publish_detection(self, cam_id, track_id, bbox, confidence, features=None):
        """Publish detection data"""
        msg = {
            "cam_id": cam_id,
            "track_id_local": track_id,
            "cls": "person",
            "bbox": bbox,
            "conf": confidence,
            "feat": features.get('global') if features else None,
            "feat_v": features.get('stripe') if features else None,
            "ts": int(time.time() * 1000)
        }
        self.mqtt.publish(MQTT_TOPIC_RAW, msg)
    
    def publish_safety_status(self, cam_id, person_id, stage, progress, completed):
        """Publish safety pipeline status"""
        msg = {
            "cam_id": cam_id,
            "person_id": person_id,
            "stage": stage,
            "progress": progress,
            "completed": completed,
            "ts": int(time.time() * 1000)
        }
        self.mqtt.publish("safety/status", msg)
    
    def publish_system_health(self, metrics):
        """Publish system health metrics"""
        msg = {
            "type": "health",
            "metrics": metrics,
            "ts": int(time.time() * 1000)
        }
        self.mqtt.publish("system/health", msg)
