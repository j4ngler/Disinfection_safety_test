import json, time, threading
import paho.mqtt.client as mqtt
from app.config.settings import MQTT_HOST, MQTT_PORT, MQTT_USER, MQTT_PASS

class MqttClient:
    """
    MQTT client wrapper - nâng cấp từ mqtt_bus.py
    """
    def __init__(self, client_id='ppe_client'):
        self.client_id = client_id
        self.cli = mqtt.Client(client_id=client_id, protocol=mqtt.MQTTv311)
        
        # Authentication
        if MQTT_USER or MQTT_PASS:
            self.cli.username_pw_set(MQTT_USER, MQTT_PASS)
        
        # Connection
        try:
            self.cli.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            self.cli.loop_start()
            print(f"MQTT client connected: {client_id}")
        except Exception as e:
            print(f"MQTT connection failed: {e}")
    
    def publish(self, topic, msg: dict, qos=0, retain=False):
        """Publish message to topic"""
        try:
            if 'ts' not in msg:
                msg['ts'] = int(time.time() * 1000)
            
            payload = json.dumps(msg)
            self.cli.publish(topic, payload, qos=qos, retain=retain)
        except Exception as e:
            print(f"MQTT publish error: {e}")
    
    def subscribe(self, topic, on_message):
        """Subscribe to topic with callback"""
        def _callback(client, userdata, message):
            try:
                payload = json.loads(message.payload.decode('utf-8'))
                on_message(topic=message.topic, payload=payload)
            except Exception as e:
                print(f"MQTT message processing error: {e}")
        
        try:
            self.cli.subscribe(topic)
            self.cli.on_message = _callback
            print(f"Subscribed to topic: {topic}")
        except Exception as e:
            print(f"MQTT subscribe error: {e}")
    
    def stop(self):
        """Stop MQTT client"""
        try:
            self.cli.loop_stop()
            self.cli.disconnect()
        except Exception:
            pass

# Backward compatibility
class MqttBus(MqttClient):
    """Backward compatibility wrapper"""
    pass
