# tools/roi_editor.py
import cv2
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

class ROIEditor:
    """
    GUI tool để chỉnh sửa ROI regions
    """
    
    def __init__(self, camera_id: int = 0):
        self.camera_id = camera_id
        self.cap = None
        self.frame = None
        self.roi_data = {}
        self.current_roi = None
        self.drawing = False
        self.points = []
        
        # Colors for different ROI types
        self.roi_colors = {
            'queue': (0, 255, 0),     # Green
            'basin': (255, 0, 0),     # Blue  
            'foot': (0, 0, 255),      # Red
            'danger': (0, 255, 255)   # Yellow
        }
        
        self.roi_config_path = Path("config/roi.json")
        self.load_existing_roi()
        
    def load_existing_roi(self):
        """
        Load existing ROI configuration
        """
        if self.roi_config_path.exists():
            try:
                with open(self.roi_config_path, 'r') as f:
                    all_roi = json.load(f)
                    
                cam_key = f"cam_{self.camera_id:02d}"
                self.roi_data = all_roi.get(cam_key, {})
                print(f"Loaded existing ROI for {cam_key}")
                
            except Exception as e:
                print(f"Error loading ROI config: {e}")
                self.roi_data = {}
        else:
            self.roi_data = {}
            
    def save_roi_config(self):
        """
        Save ROI configuration
        """
        try:
            # Load existing config
            all_roi = {}
            if self.roi_config_path.exists():
                with open(self.roi_config_path, 'r') as f:
                    all_roi = json.load(f)
                    
            # Update camera config
            cam_key = f"cam_{self.camera_id:02d}"
            all_roi[cam_key] = self.roi_data
            
            # Save
            self.roi_config_path.parent.mkdir(exist_ok=True)
            with open(self.roi_config_path, 'w') as f:
                json.dump(all_roi, f, indent=2)
                
            print(f"ROI config saved for {cam_key}")
            
        except Exception as e:
            print(f"Error saving ROI config: {e}")
            
    def mouse_callback(self, event, x, y, flags, param):
        """
        Mouse callback for drawing ROI
        """
        if self.current_roi is None:
            return
            
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.points = [(x, y)]
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                # Show preview line
                temp_frame = self.frame.copy()
                if len(self.points) > 0:
                    cv2.line(temp_frame, self.points[-1], (x, y), 
                            self.roi_colors[self.current_roi], 2)
                self.display_frame(temp_frame)
                
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.points.append((x, y))
                
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Finish current ROI
            if len(self.points) >= 3:
                self.roi_data[self.current_roi] = self.points
                print(f"ROI '{self.current_roi}' saved with {len(self.points)} points")
                self.points = []
                self.current_roi = None
                self.drawing = False
                
    def display_frame(self, frame=None):
        """
        Display frame with ROI overlays
        """
        if frame is None:
            frame = self.frame.copy()
            
        # Draw existing ROIs
        for roi_name, points in self.roi_data.items():
            if points and len(points) >= 3:
                color = self.roi_colors.get(roi_name, (255, 255, 255))
                
                # Draw polygon
                pts = np.array(points, dtype=np.int32)
                cv2.polylines(frame, [pts], True, color, 2)
                cv2.fillPoly(frame, [pts], color + (50,))  # Semi-transparent fill
                
                # Draw label
                center = np.mean(pts, axis=0).astype(int)
                cv2.putText(frame, roi_name.upper(), tuple(center), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                           
        # Draw current drawing
        if self.current_roi and len(self.points) > 0:
            color = self.roi_colors[self.current_roi]
            for i in range(len(self.points) - 1):
                cv2.line(frame, self.points[i], self.points[i+1], color, 2)
                
            # Draw points
            for pt in self.points:
                cv2.circle(frame, pt, 5, color, -1)
                
        # Draw instructions
        instructions = [
            "ROI Editor - Instructions:",
            "Q/W/E/R: Select ROI type (queue/basin/foot/danger)",
            "Left click: Add point",
            "Right click: Finish current ROI", 
            "D: Delete last ROI",
            "S: Save config",
            "ESC: Exit"
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(frame, instruction, (10, 30 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                       
        cv2.imshow('ROI Editor', frame)
        
    def run(self):
        """
        Main loop
        """
        # Initialize camera
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"Cannot open camera {self.camera_id}")
            return
            
        cv2.namedWindow('ROI Editor')
        cv2.setMouseCallback('ROI Editor', self.mouse_callback)
        
        print(f"ROI Editor started for camera {self.camera_id}")
        print("Press Q/W/E/R to select ROI type, then draw with mouse")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Cannot read frame")
                break
                
            self.frame = frame
            self.display_frame()
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord('q'):
                self.current_roi = 'queue'
                self.points = []
                print("Selected ROI: queue")
            elif key == ord('w'): 
                self.current_roi = 'basin'
                self.points = []
                print("Selected ROI: basin")
            elif key == ord('e'):
                self.current_roi = 'foot'
                self.points = []
                print("Selected ROI: foot")
            elif key == ord('r'):
                self.current_roi = 'danger'
                self.points = []
                print("Selected ROI: danger")
            elif key == ord('d'):
                # Delete last ROI
                if self.roi_data:
                    deleted_roi = list(self.roi_data.keys())[-1]
                    del self.roi_data[deleted_roi]
                    print(f"Deleted ROI: {deleted_roi}")
            elif key == ord('s'):
                # Save config
                self.save_roi_config()
                
        self.cap.release()
        cv2.destroyAllWindows()

def main():
    """
    Main function
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='ROI Editor Tool')
    parser.add_argument('--camera', type=int, default=0, 
                       help='Camera ID (default: 0)')
    args = parser.parse_args()
    
    editor = ROIEditor(camera_id=args.camera)
    editor.run()

if __name__ == "__main__":
    main()
