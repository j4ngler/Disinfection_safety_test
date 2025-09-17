# tools/dataset_builder.py
import os
import cv2
import json
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from ultralytics import YOLO

class ReIDDatasetBuilder:
    """
    Công cụ tạo dataset ReID từ video recordings
    """
    
    def __init__(self, pose_model_path: str = "models/yolov8s-pose.pt"):
        self.pose_model = YOLO(pose_model_path)
        self.output_dir = Path("datasets/reid_dataset")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def extract_from_videos(self, video_paths: List[str], person_ids: List[str] = None):
        """
        Trích xuất person crops từ videos
        
        Args:
            video_paths: Danh sách đường dẫn video
            person_ids: Danh sách ID người tương ứng (nếu có)
        """
        if person_ids and len(person_ids) != len(video_paths):
            raise ValueError("person_ids length must match video_paths length")
            
        annotations = []
        
        for i, video_path in enumerate(video_paths):
            person_id = person_ids[i] if person_ids else f"person_{i:03d}"
            
            print(f"Processing video: {video_path} for person: {person_id}")
            
            crops_data = self._extract_crops_from_video(video_path, person_id)
            annotations.extend(crops_data)
            
        # Lưu annotations
        with open(self.output_dir / "annotations.json", 'w') as f:
            json.dump(annotations, f, indent=2)
            
        print(f"Dataset created at: {self.output_dir}")
        print(f"Total crops: {len(annotations)}")
        
    def _extract_crops_from_video(self, video_path: str, person_id: str) -> List[Dict]:
        """
        Trích xuất crops từ một video
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return []
            
        crops_data = []
        frame_count = 0
        
        # Tạo thư mục cho person
        person_dir = self.output_dir / "images" / person_id
        person_dir.mkdir(parents=True, exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Xử lý mỗi 5 frame để tránh quá nhiều data
            if frame_count % 5 != 0:
                continue
                
            # Detect poses
            results = self.pose_model.track(frame, persist=True, verbose=False)
            
            if not results[0].boxes:
                continue
                
            for j, box in enumerate(results[0].boxes):
                # Lấy bbox
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Kiểm tra kích thước
                if x2 - x1 < 64 or y2 - y1 < 64:
                    continue
                    
                # Trích xuất crop
                crop = frame[y1:y2, x1:x2]
                
                # Lấy keypoints nếu có
                keypoints = None
                if results[0].keypoints is not None and len(results[0].keypoints) > j:
                    kpts = results[0].keypoints[j].xy[0].cpu().numpy()
                    # Chuyển về tọa độ relative so với crop
                    kpts[:, 0] = (kpts[:, 0] - x1) / (x2 - x1)
                    kpts[:, 1] = (kpts[:, 1] - y1) / (y2 - y1)
                    keypoints = kpts.tolist()
                
                # Lưu crop
                crop_filename = f"{person_id}_{frame_count:06d}_{j:02d}.jpg"
                crop_path = person_dir / crop_filename
                cv2.imwrite(str(crop_path), crop)
                
                # Thêm annotation
                crop_data = {
                    "image_path": str(crop_path.relative_to(self.output_dir)),
                    "person_id": person_id,
                    "frame_id": frame_count,
                    "bbox": [x1, y1, x2, y2],
                    "crop_size": [x2-x1, y2-y1],
                    "keypoints": keypoints,
                    "video_source": video_path
                }
                crops_data.append(crop_data)
                
        cap.release()
        print(f"Extracted {len(crops_data)} crops from {video_path}")
        return crops_data
        
    def generate_train_test_split(self, train_ratio: float = 0.8):
        """
        Tạo train/test split
        """
        annotations_file = self.output_dir / "annotations.json"
        if not annotations_file.exists():
            print("No annotations.json found")
            return
            
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)
            
        # Group by person_id
        person_data = {}
        for ann in annotations:
            pid = ann['person_id']
            if pid not in person_data:
                person_data[pid] = []
            person_data[pid].append(ann)
            
        train_data = []
        test_data = []
        
        for pid, data in person_data.items():
            # Shuffle data
            np.random.shuffle(data)
            
            # Split
            n_train = int(len(data) * train_ratio)
            train_data.extend(data[:n_train])
            test_data.extend(data[n_train:])
            
        # Lưu splits
        with open(self.output_dir / "train_annotations.json", 'w') as f:
            json.dump(train_data, f, indent=2)
            
        with open(self.output_dir / "test_annotations.json", 'w') as f:
            json.dump(test_data, f, indent=2)
            
        print(f"Train samples: {len(train_data)}")
        print(f"Test samples: {len(test_data)}")

def main():
    """
    Example usage
    """
    builder = ReIDDatasetBuilder()
    
    # Example: extract from webcam recordings
    video_paths = [
        "recordings/person1_cam1.avi",
        "recordings/person1_cam2.avi",
        "recordings/person2_cam1.avi"
    ]
    
    person_ids = [
        "person_001", 
        "person_001",  # Same person different camera
        "person_002"
    ]
    
    builder.extract_from_videos(video_paths, person_ids)
    builder.generate_train_test_split()

if __name__ == "__main__":
    main()
