# tools/training_framework.py
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import time

class ReIDDataset(Dataset):
    """
    Dataset cho ReID training
    """
    
    def __init__(self, annotations_file: str, root_dir: str, transform=None):
        self.root_dir = Path(root_dir)
        
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
            
        self.transform = transform
        
        # Tạo person_id mapping
        unique_persons = list(set([ann['person_id'] for ann in self.annotations]))
        self.person_to_idx = {pid: idx for idx, pid in enumerate(unique_persons)}
        self.num_classes = len(unique_persons)
        
    def __len__(self):
        return len(self.annotations)
        
    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        
        # Load image
        img_path = self.root_dir / annotation['image_path']
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            
        # Get label
        person_id = annotation['person_id']
        label = self.person_to_idx[person_id]
        
        # Get keypoints if available
        keypoints = annotation.get('keypoints', None)
        if keypoints is not None:
            keypoints = torch.tensor(keypoints, dtype=torch.float32)
        else:
            keypoints = torch.zeros((17, 2), dtype=torch.float32)  # COCO format
            
        return {
            'image': image,
            'label': label,
            'keypoints': keypoints,
            'person_id': person_id
        }

class TripletLoss(nn.Module):
    """
    Triplet Loss cho ReID
    """
    
    def __init__(self, margin: float = 1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin
        
    def forward(self, anchor, positive, negative):
        distance_positive = (anchor - positive).pow(2).sum(1)
        distance_negative = (anchor - negative).pow(2).sum(1)
        
        losses = torch.relu(distance_positive - distance_negative + self.margin)
        return losses.mean()

class ReIDTrainer:
    """
    Training framework cho ReID models
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        
        # Transforms
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def prepare_data(self, dataset_dir: str, batch_size: int = 32):
        """
        Chuẩn bị DataLoaders
        """
        dataset_path = Path(dataset_dir)
        
        train_dataset = ReIDDataset(
            dataset_path / "train_annotations.json",
            dataset_path,
            transform=self.train_transform
        )
        
        val_dataset = ReIDDataset(
            dataset_path / "test_annotations.json", 
            dataset_path,
            transform=self.val_transform
        )
        
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=4
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4
        )
        
        self.num_classes = train_dataset.num_classes
        return self.train_loader, self.val_loader
        
    def train_epoch(self, optimizer, criterion, triplet_criterion=None):
        """
        Train một epoch
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            keypoints = batch['keypoints'].to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            if hasattr(self.model, 'forward_with_keypoints'):
                outputs, features = self.model.forward_with_keypoints(images, keypoints)
            else:
                outputs, features = self.model(images)
            
            # Classification loss
            cls_loss = criterion(outputs, labels)
            
            # Triplet loss (if provided)
            total_loss_val = cls_loss
            if triplet_criterion is not None and features is not None:
                # Simple triplet mining (random)
                anchor_idx = torch.arange(len(features))
                positive_idx = torch.randperm(len(features))
                negative_idx = torch.randperm(len(features))
                
                triplet_loss = triplet_criterion(
                    features[anchor_idx],
                    features[positive_idx], 
                    features[negative_idx]
                )
                total_loss_val = cls_loss + 0.5 * triplet_loss
            
            total_loss_val.backward()
            optimizer.step()
            
            total_loss += total_loss_val.item()
            
            # Accuracy
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, '
                      f'Loss: {total_loss_val.item():.4f}, '
                      f'Acc: {100.*correct/total:.2f}%')
                
        return total_loss / len(self.train_loader), 100. * correct / total
        
    def validate(self, criterion):
        """
        Validation
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                keypoints = batch['keypoints'].to(self.device)
                
                if hasattr(self.model, 'forward_with_keypoints'):
                    outputs, _ = self.model.forward_with_keypoints(images, keypoints)
                else:
                    outputs, _ = self.model(images)
                
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
        return total_loss / len(self.val_loader), 100. * correct / total
        
    def train(self, num_epochs: int = 100, lr: float = 0.001, save_dir: str = "checkpoints"):
        """
        Full training loop
        """
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        # Setup optimizers and criteria
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        criterion = nn.CrossEntropyLoss()
        triplet_criterion = TripletLoss(margin=1.0)
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 60)
            
            # Train
            train_loss, train_acc = self.train_epoch(optimizer, criterion, triplet_criterion)
            
            # Validate
            val_loss, val_acc = self.validate(criterion)
            
            scheduler.step()
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'num_classes': self.num_classes
                }, save_path / 'best_model.pth')
                print(f'Best model saved with accuracy: {best_acc:.2f}%')
                
        print(f'Training completed. Best accuracy: {best_acc:.2f}%')

def calculate_mAP(query_features, gallery_features, query_labels, gallery_labels):
    """
    Tính mAP cho ReID evaluation
    """
    num_queries = len(query_features)
    APs = []
    
    for i in range(num_queries):
        query_feat = query_features[i]
        query_label = query_labels[i]
        
        # Tính cosine similarity
        similarities = torch.cosine_similarity(query_feat.unsqueeze(0), gallery_features)
        
        # Sort theo similarity giảm dần
        sorted_indices = torch.argsort(similarities, descending=True)
        
        # Tính AP cho query này
        relevant_retrieved = 0
        total_relevant = (gallery_labels == query_label).sum().item()
        
        if total_relevant == 0:
            continue
            
        precisions = []
        for j, idx in enumerate(sorted_indices):
            if gallery_labels[idx] == query_label:
                relevant_retrieved += 1
                precision = relevant_retrieved / (j + 1)
                precisions.append(precision)
                
        if precisions:
            AP = sum(precisions) / total_relevant
            APs.append(AP)
            
    return sum(APs) / len(APs) if APs else 0.0

def main():
    """
    Example training
    """
    # Giả sử có enhanced model từ app.models.reid_backbone
    try:
        from app.models.reid_backbone import EnhancedReIDNet
        model = EnhancedReIDNet(num_classes=10)  # Sẽ được update với actual num_classes
    except ImportError:
        print("Enhanced model not available, using placeholder")
        return
        
    trainer = ReIDTrainer(model)
    
    # Prepare data
    train_loader, val_loader = trainer.prepare_data("datasets/reid_dataset")
    
    # Update model with actual number of classes
    trainer.model.classifier = nn.Linear(trainer.model.classifier.in_features, trainer.num_classes)
    
    # Train
    trainer.train(num_epochs=50, lr=0.001)

if __name__ == "__main__":
    main()
