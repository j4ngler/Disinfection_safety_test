# tools/test_integration.py
import sys
import time
import threading
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.system_coordinator import SystemCoordinator
from app.config.settings import settings

class IntegrationTester:
    """
    Tool để test toàn bộ hệ thống integration
    """
    
    def __init__(self):
        self.coordinator = None
        self.test_results = {}
        
    def test_model_loading(self):
        """
        Test việc load các AI models
        """
        print("🔄 Testing model loading...")
        
        try:
            from app.models.model_manager import ModelManager
            model_manager = ModelManager()
            
            # Test pose detector
            pose_detector = model_manager.get_pose_detector()
            if pose_detector is not None:
                print("✅ Pose detector loaded successfully")
                self.test_results['pose_detector'] = True
            else:
                print("❌ Pose detector failed to load")
                self.test_results['pose_detector'] = False
                
            # Test ReID backbone
            reid_backbone = model_manager.get_reid_backbone()
            if reid_backbone is not None:
                print("✅ ReID backbone loaded successfully")
                self.test_results['reid_backbone'] = True
            else:
                print("❌ ReID backbone failed to load")
                self.test_results['reid_backbone'] = False
                
        except Exception as e:
            print(f"❌ Model loading test failed: {e}")
            self.test_results['models'] = False
            
    def test_camera_access(self):
        """
        Test việc truy cập cameras
        """
        print("🔄 Testing camera access...")
        
        try:
            import cv2
            
            camera_results = {}
            for cam_config in settings.cameras:
                cam_id = cam_config.camera_id
                
                cap = cv2.VideoCapture(cam_id)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"✅ Camera {cam_id} accessible")
                        camera_results[cam_id] = True
                    else:
                        print(f"❌ Camera {cam_id} cannot read frame")
                        camera_results[cam_id] = False
                else:
                    print(f"❌ Camera {cam_id} cannot be opened")
                    camera_results[cam_id] = False
                    
                cap.release()
                
            self.test_results['cameras'] = camera_results
            
        except Exception as e:
            print(f"❌ Camera access test failed: {e}")
            self.test_results['cameras'] = False
            
    def test_config_loading(self):
        """
        Test việc load configuration
        """
        print("🔄 Testing configuration loading...")
        
        try:
            # Test settings
            if hasattr(settings, 'cameras') and len(settings.cameras) > 0:
                print(f"✅ Found {len(settings.cameras)} camera configs")
                self.test_results['config_cameras'] = True
            else:
                print("❌ No camera configurations found")
                self.test_results['config_cameras'] = False
                
            # Test ROI
            if hasattr(settings, 'get_roi_for_camera'):
                roi_count = 0
                for cam_config in settings.cameras:
                    roi = settings.get_roi_for_camera(cam_config.camera_id)
                    if roi:
                        roi_count += 1
                        
                print(f"✅ Found ROI for {roi_count} cameras")
                self.test_results['config_roi'] = True
            else:
                print("❌ ROI configuration not available")
                self.test_results['config_roi'] = False
                
        except Exception as e:
            print(f"❌ Configuration test failed: {e}")
            self.test_results['config'] = False
            
    def test_mqtt_connection(self):
        """
        Test MQTT connection
        """
        print("🔄 Testing MQTT connection...")
        
        try:
            from app.communication.mqtt_client import MqttClient
            
            mqtt_client = MqttClient()
            
            # Test connection với timeout
            connected = False
            def on_connect_test():
                nonlocal connected
                connected = True
                
            mqtt_client.on_connect = on_connect_test
            
            # Thử connect
            mqtt_client.connect()
            
            # Wait for connection
            timeout = 5
            start_time = time.time()
            while not connected and (time.time() - start_time) < timeout:
                time.sleep(0.1)
                
            if connected:
                print("✅ MQTT connection successful")
                self.test_results['mqtt'] = True
                mqtt_client.disconnect()
            else:
                print("❌ MQTT connection timeout")
                self.test_results['mqtt'] = False
                
        except Exception as e:
            print(f"❌ MQTT test failed: {e}")
            self.test_results['mqtt'] = False
            
    def test_full_system(self, duration: int = 30):
        """
        Test toàn bộ hệ thống trong thời gian ngắn
        """
        print(f"🔄 Testing full system for {duration} seconds...")
        
        try:
            # Start system
            self.coordinator = SystemCoordinator()
            self.coordinator.start()
            
            print("✅ System started successfully")
            
            # Let it run
            time.sleep(duration)
            
            # Stop system
            self.coordinator.stop()
            print("✅ System stopped successfully")
            
            self.test_results['full_system'] = True
            
        except KeyboardInterrupt:
            print("⚠️ Test interrupted by user")
            if self.coordinator:
                self.coordinator.stop()
            self.test_results['full_system'] = False
            
        except Exception as e:
            print(f"❌ Full system test failed: {e}")
            if self.coordinator:
                self.coordinator.stop()
            self.test_results['full_system'] = False
            
    def print_results(self):
        """
        In kết quả test
        """
        print("\n" + "="*50)
        print("📋 INTEGRATION TEST RESULTS")
        print("="*50)
        
        total_tests = 0
        passed_tests = 0
        
        for test_name, result in self.test_results.items():
            total_tests += 1
            
            if isinstance(result, dict):
                # Detailed results (like cameras)
                success_count = sum(1 for v in result.values() if v)
                total_count = len(result)
                
                if success_count == total_count:
                    status = "✅ PASS"
                    passed_tests += 1
                else:
                    status = f"⚠️ PARTIAL ({success_count}/{total_count})"
                    
                print(f"{test_name}: {status}")
                for item, item_result in result.items():
                    item_status = "✅" if item_result else "❌"
                    print(f"  {item}: {item_status}")
                    
            else:
                # Simple boolean result
                if result:
                    status = "✅ PASS"
                    passed_tests += 1
                else:
                    status = "❌ FAIL"
                    
                print(f"{test_name}: {status}")
                
        print("="*50)
        print(f"SUMMARY: {passed_tests}/{total_tests} tests passed")
        
        if passed_tests == total_tests:
            print("🎉 All tests passed! System ready for deployment.")
        else:
            print("⚠️ Some tests failed. Please check the issues above.")
            
    def run_all_tests(self):
        """
        Chạy tất cả các test
        """
        print("🚀 Starting Integration Tests...")
        print("="*50)
        
        # Basic tests
        self.test_config_loading()
        self.test_model_loading()
        self.test_camera_access()
        self.test_mqtt_connection()
        
        # Full system test
        print("\n⚠️ Full system test will start cameras and run for 30 seconds")
        response = input("Continue? (y/N): ")
        
        if response.lower() == 'y':
            self.test_full_system()
        else:
            print("⏭️ Skipping full system test")
            
        # Print results
        self.print_results()

def main():
    """
    Main function
    """
    tester = IntegrationTester()
    
    try:
        tester.run_all_tests()
    except KeyboardInterrupt:
        print("\n⚠️ Test interrupted by user")
    finally:
        if tester.coordinator:
            tester.coordinator.stop()

if __name__ == "__main__":
    main()
