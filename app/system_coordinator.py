# app/system_coordinator.py
import threading
import time
from typing import List
from app.camera_worker import run_one_camera
from app.processing.fusion_service import FusionService
from app.config.settings import CAM_LIST

class SystemCoordinator:
    """
    Điều phối toàn bộ hệ thống multi-camera
    """
    
    def __init__(self):
        self.fusion_service = FusionService()
        self.camera_threads = []
        self.shutdown_event = threading.Event()
        self.running = False
        
    def start(self):
        """Khởi động hệ thống"""
        if self.running:
            print("System already running")
            return
            
        print("🚀 Starting PPE Safety Monitoring System...")
        
        # Start cameras
        for cam_config in CAM_LIST:
            cam_name = cam_config["name"]
            cam_src = cam_config["src"]
            
            print(f"Starting camera: {cam_name} (ID: {cam_src})")
            
            thread = threading.Thread(
                target=run_one_camera,
                args=(cam_name, cam_src, self.fusion_service, self.shutdown_event),
                name=f"Camera-{cam_name}",
                daemon=True
            )
            thread.start()
            self.camera_threads.append(thread)
            
        self.running = True
        print(f"✅ Started {len(self.camera_threads)} camera threads")
        
        # Keep main thread alive
        try:
            while not self.shutdown_event.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n⚠️ Keyboard interrupt received")
            self.stop()
            
    def stop(self):
        """Dừng hệ thống"""
        if not self.running:
            return
            
        print("🛑 Stopping PPE Safety Monitoring System...")
        
        # Signal shutdown
        self.shutdown_event.set()
        
        # Wait for camera threads
        for thread in self.camera_threads:
            thread.join(timeout=5)
            
        self.running = False
        print("✅ System stopped")
        
    def status(self):
        """Trạng thái hệ thống"""
        active_threads = sum(1 for t in self.camera_threads if t.is_alive())
        
        return {
            "running": self.running,
            "total_cameras": len(self.camera_threads),
            "active_cameras": active_threads,
            "fusion_service": self.fusion_service is not None
        }

def main():
    """Main entry point"""
    coordinator = SystemCoordinator()
    
    try:
        coordinator.start()
    except Exception as e:
        print(f"❌ System error: {e}")
        coordinator.stop()
    finally:
        print("👋 Goodbye!")

if __name__ == "__main__":
    main()