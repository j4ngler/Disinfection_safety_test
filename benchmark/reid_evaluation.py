# benchmark/reid_evaluation.py
import numpy as np
import torch
import cv2
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt

class ReIDEvaluator:
    """
    Đánh giá hiệu suất ReID model
    """
    
    def __init__(self, reid_extractor):
        self.reid_extractor = reid_extractor
        self.gallery_features = []
        self.gallery_labels = []
        self.query_features = []
        self.query_labels = []
        
    def build_gallery(self, image_paths: List[str], person_ids: List[str]):
        """
        Xây dựng gallery từ images
        """
        self.gallery_features = []
        self.gallery_labels = []
        
        for img_path, person_id in zip(image_paths, person_ids):
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Extract features
            features = self.reid_extractor.extract_features([img])
            if features[0] is not None:
                self.gallery_features.append(features[0][0])  # Global feature
                self.gallery_labels.append(person_id)
                
        self.gallery_features = np.array(self.gallery_features)
        self.gallery_labels = np.array(self.gallery_labels)
        
        print(f"Gallery built: {len(self.gallery_features)} samples")
        
    def add_queries(self, image_paths: List[str], person_ids: List[str]):
        """
        Thêm query images
        """
        self.query_features = []
        self.query_labels = []
        
        for img_path, person_id in zip(image_paths, person_ids):
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Extract features
            features = self.reid_extractor.extract_features([img])
            if features[0] is not None:
                self.query_features.append(features[0][0])  # Global feature
                self.query_labels.append(person_id)
                
        self.query_features = np.array(self.query_features)
        self.query_labels = np.array(self.query_labels)
        
        print(f"Queries added: {len(self.query_features)} samples")
        
    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Tính similarity matrix giữa queries và gallery
        """
        # Normalize features
        gallery_norm = self.gallery_features / np.linalg.norm(self.gallery_features, axis=1, keepdims=True)
        query_norm = self.query_features / np.linalg.norm(self.query_features, axis=1, keepdims=True)
        
        # Cosine similarity
        similarity_matrix = np.dot(query_norm, gallery_norm.T)
        
        return similarity_matrix
        
    def evaluate_rank_k(self, k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Tính Rank-k accuracy
        """
        similarity_matrix = self.compute_similarity_matrix()
        
        results = {}
        
        for k in k_values:
            correct = 0
            
            for i, query_label in enumerate(self.query_labels):
                # Get top-k matches
                similarities = similarity_matrix[i]
                top_k_indices = np.argsort(similarities)[::-1][:k]
                top_k_labels = self.gallery_labels[top_k_indices]
                
                # Check if correct label is in top-k
                if query_label in top_k_labels:
                    correct += 1
                    
            accuracy = correct / len(self.query_labels)
            results[f'Rank-{k}'] = accuracy
            
        return results
        
    def evaluate_map(self) -> float:
        """
        Tính mean Average Precision (mAP)
        """
        similarity_matrix = self.compute_similarity_matrix()
        
        average_precisions = []
        
        for i, query_label in enumerate(self.query_labels):
            # Get similarities for this query
            similarities = similarity_matrix[i]
            
            # Create binary relevance vector
            relevance = (self.gallery_labels == query_label).astype(int)
            
            # Skip if no relevant items
            if relevance.sum() == 0:
                continue
                
            # Compute average precision
            ap = average_precision_score(relevance, similarities)
            average_precisions.append(ap)
            
        return np.mean(average_precisions) if average_precisions else 0.0
        
    def create_confusion_matrix(self) -> np.ndarray:
        """
        Tạo confusion matrix cho các person IDs
        """
        unique_labels = np.unique(np.concatenate([self.query_labels, self.gallery_labels]))
        label_to_idx = {label: i for i, label in enumerate(unique_labels)}
        
        confusion_matrix = np.zeros((len(unique_labels), len(unique_labels)))
        similarity_matrix = self.compute_similarity_matrix()
        
        for i, query_label in enumerate(self.query_labels):
            # Get best match
            best_match_idx = np.argmax(similarity_matrix[i])
            predicted_label = self.gallery_labels[best_match_idx]
            
            # Update confusion matrix
            true_idx = label_to_idx[query_label]
            pred_idx = label_to_idx[predicted_label]
            confusion_matrix[true_idx, pred_idx] += 1
            
        return confusion_matrix, unique_labels
        
    def plot_confusion_matrix(self, save_path: str = "confusion_matrix.png"):
        """
        Plot confusion matrix
        """
        confusion_matrix, labels = self.create_confusion_matrix()
        
        plt.figure(figsize=(10, 8))
        plt.imshow(confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('ReID Confusion Matrix')
        plt.colorbar()
        
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=45)
        plt.yticks(tick_marks, labels)
        
        # Add text annotations
        thresh = confusion_matrix.max() / 2.
        for i, j in np.ndindex(confusion_matrix.shape):
            plt.text(j, i, format(confusion_matrix[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if confusion_matrix[i, j] > thresh else "black")
                    
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
        print(f"Confusion matrix saved to: {save_path}")
        
    def generate_evaluation_report(self, save_path: str = "reid_evaluation_report.json"):
        """
        Tạo báo cáo đánh giá đầy đủ
        """
        print("Generating evaluation report...")
        
        # Compute metrics
        rank_results = self.evaluate_rank_k([1, 5, 10, 20])
        map_score = self.evaluate_map()
        
        # Create report
        report = {
            'dataset_info': {
                'gallery_size': len(self.gallery_features),
                'query_size': len(self.query_features),
                'unique_persons': len(np.unique(self.gallery_labels))
            },
            'metrics': {
                'mAP': map_score,
                **rank_results
            },
            'per_person_analysis': self._analyze_per_person()
        }
        
        # Save report
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        # Print summary
        print(f"\n📊 ReID Evaluation Results:")
        print(f"mAP: {map_score:.4f}")
        for metric, value in rank_results.items():
            print(f"{metric}: {value:.4f}")
            
        print(f"\nDetailed report saved to: {save_path}")
        
        return report
        
    def _analyze_per_person(self) -> Dict:
        """
        Phân tích performance theo từng person
        """
        similarity_matrix = self.compute_similarity_matrix()
        per_person_results = {}
        
        unique_persons = np.unique(self.query_labels)
        
        for person in unique_persons:
            person_indices = np.where(self.query_labels == person)[0]
            
            # Rank-1 accuracy for this person
            correct = 0
            for idx in person_indices:
                similarities = similarity_matrix[idx]
                best_match_idx = np.argmax(similarities)
                predicted_label = self.gallery_labels[best_match_idx]
                
                if predicted_label == person:
                    correct += 1
                    
            accuracy = correct / len(person_indices) if len(person_indices) > 0 else 0
            
            per_person_results[person] = {
                'rank1_accuracy': accuracy,
                'num_queries': len(person_indices)
            }
            
        return per_person_results

def create_synthetic_evaluation():
    """
    Tạo synthetic evaluation cho testing
    """
    # Giả sử có ReID extractor
    try:
        from app.models.reid_backbone import ReIDBackbone
        reid_extractor = ReIDBackbone()
    except ImportError:
        print("ReID backbone not available")
        return
        
    evaluator = ReIDEvaluator(reid_extractor)
    
    # Giả sử có dataset
    dataset_path = Path("datasets/reid_dataset")
    if not dataset_path.exists():
        print("No dataset found for evaluation")
        return
        
    # Load annotations
    train_file = dataset_path / "train_annotations.json"
    test_file = dataset_path / "test_annotations.json"
    
    if not train_file.exists() or not test_file.exists():
        print("No annotation files found")
        return
        
    # Load train data as gallery
    with open(train_file, 'r') as f:
        train_data = json.load(f)
        
    # Load test data as queries
    with open(test_file, 'r') as f:
        test_data = json.load(f)
        
    # Build gallery
    gallery_paths = [str(dataset_path / ann['image_path']) for ann in train_data]
    gallery_labels = [ann['person_id'] for ann in train_data]
    evaluator.build_gallery(gallery_paths, gallery_labels)
    
    # Add queries
    query_paths = [str(dataset_path / ann['image_path']) for ann in test_data]
    query_labels = [ann['person_id'] for ann in test_data]
    evaluator.add_queries(query_paths, query_labels)
    
    # Generate evaluation
    report = evaluator.generate_evaluation_report()
    evaluator.plot_confusion_matrix()
    
    return report

if __name__ == "__main__":
    create_synthetic_evaluation()
