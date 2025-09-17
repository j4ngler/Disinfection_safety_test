# app/models/reid_backbone.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import cv2, numpy as np
from PIL import Image
import json
import time

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        out = avg_out + max_out
        return self.sigmoid(out).view(b, c, 1, 1)

class PartPooling(nn.Module):
    def __init__(self, feat_dim=2048, num_parts=6):
        super().__init__()
        self.num_parts = num_parts
        self.feat_dim = feat_dim
        
        # Define body part regions based on COCO keypoints
        self.part_regions = {
            'head': [0, 1, 2, 3, 4],  # nose, eyes, ears
            'upper_body': [5, 6],      # shoulders
            'arms': [7, 8, 9, 10],     # elbows, wrists
            'torso': [11, 12],         # hips
            'legs': [13, 14],          # knees
            'feet': [15, 16]           # ankles
        }
        
        # Part-specific convolutions
        self.part_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(feat_dim, feat_dim//4, 3, padding=1),
                nn.BatchNorm2d(feat_dim//4),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1)
            ) for _ in range(num_parts)
        ])
        
    def create_part_mask(self, keypoints, H, W, part_indices):
        """Tạo mask cho body part từ keypoints"""
        B = keypoints.shape[0]
        masks = torch.zeros(B, H, W, device=keypoints.device)
        
        for b in range(B):
            kps = keypoints[b, part_indices]  # [N, 2]
            valid_kps = kps[kps[:, 0] > 0]  # Remove invalid keypoints
            
            if len(valid_kps) > 0:
                # Tạo bounding box từ keypoints
                x_min = max(0, int(valid_kps[:, 0].min() * W) - 20)
                x_max = min(W, int(valid_kps[:, 0].max() * W) + 20)
                y_min = max(0, int(valid_kps[:, 1].min() * H) - 20)
                y_max = min(H, int(valid_kps[:, 1].max() * H) + 20)
                
                # Gaussian mask centered on keypoints
                for kp in valid_kps:
                    if kp[0] > 0 and kp[1] > 0:
                        x, y = int(kp[0] * W), int(kp[1] * H)
                        if 0 <= x < W and 0 <= y < H:
                            # Gaussian kernel
                            sigma = 15
                            xx, yy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
                            xx, yy = xx.to(keypoints.device), yy.to(keypoints.device)
                            gaussian = torch.exp(-((xx - x)**2 + (yy - y)**2) / (2 * sigma**2))
                            masks[b] = torch.maximum(masks[b], gaussian.T)
        
        return masks.unsqueeze(1)  # [B, 1, H, W]
        
    def forward(self, feat_map, keypoints):
        B, C, H, W = feat_map.shape
        part_features = []
        
        for i, (part_name, kp_indices) in enumerate(self.part_regions.items()):
            if keypoints is not None and keypoints.shape[1] >= max(kp_indices) + 1:
                # Create attention mask for this body part
                mask = self.create_part_mask(keypoints, H, W, kp_indices)
                
                # Apply mask and extract features
                masked_feat = feat_map * mask
                part_feat = self.part_convs[i](masked_feat).flatten(1)
            else:
                # Fallback: uniform region pooling
                h_start = i * H // self.num_parts
                h_end = (i + 1) * H // self.num_parts
                region_feat = feat_map[:, :, h_start:h_end, :]
                part_feat = self.part_convs[i](region_feat).flatten(1)
            
            part_features.append(part_feat)
        
        return torch.cat(part_features, dim=1)  # [B, total_feat_dim]

class EnhancedReIDNet(nn.Module):
    def __init__(self, num_classes=1000, feat_dim=1024):
        super().__init__()
        
        # Backbone: ResNet50
        resnet = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove avgpool and fc
        
        backbone_dim = 2048
        
        # Attention modules
        self.spatial_attention = SpatialAttention()
        self.channel_attention = ChannelAttention(backbone_dim)
        
        # Multi-branch feature extraction
        self.global_branch = nn.Sequential(
            nn.Conv2d(backbone_dim, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.part_pooling = PartPooling(backbone_dim, num_parts=6)
        part_feat_dim = (backbone_dim // 4) * 6
        
        # Clothing-specific branch (focus on torso region)
        self.clothing_branch = nn.Sequential(
            nn.Conv2d(backbone_dim, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 2))  # Focus on middle region
        )
        
        # Face/upper body branch
        self.face_branch = nn.Sequential(
            nn.Conv2d(backbone_dim, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))  # Focus on upper region
        )
        
        # Feature fusion
        total_feat_dim = 512 + part_feat_dim + 256*8 + 256*4
        self.fusion = nn.Sequential(
            nn.Linear(total_feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(feat_dim, feat_dim)
        )
        
        # Classification head (for training)
        self.classifier = nn.Linear(feat_dim, num_classes)
        
    def forward(self, x, keypoints=None):
        # Extract backbone features
        feat_map = self.backbone(x)  # [B, 2048, H, W]
        
        # Apply attention mechanisms
        feat_map_att = self.channel_attention(feat_map) * feat_map
        feat_map_att = self.spatial_attention(feat_map_att) * feat_map_att
        
        # Global features
        global_feat = self.global_branch(feat_map_att).flatten(1)
        
        # Part-aware features
        part_feat = self.part_pooling(feat_map_att, keypoints)
        
        # Clothing features (middle region)
        clothing_feat = self.clothing_branch(feat_map_att).flatten(1)
        
        # Face/upper body features (upper region)
        face_feat = self.face_branch(feat_map_att).flatten(1)
        
        # Concatenate all features
        combined_feat = torch.cat([global_feat, part_feat, clothing_feat, face_feat], dim=1)
        
        # Final feature fusion
        final_feat = self.fusion(combined_feat)
        final_feat = F.normalize(final_feat, p=2, dim=1)
        
        return final_feat

class CameraAdaptiveReID(nn.Module):
    def __init__(self, num_cameras=2, feat_dim=1024):
        super().__init__()
        self.feature_extractor = EnhancedReIDNet(feat_dim=feat_dim)
        
        # Camera-specific adaptation layers
        self.camera_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feat_dim, feat_dim//2),
                nn.BatchNorm1d(feat_dim//2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(feat_dim//2, feat_dim)
            ) for _ in range(num_cameras)
        ])
        
        # Camera classifier for adversarial training
        self.camera_classifier = nn.Sequential(
            nn.Linear(feat_dim, feat_dim//2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(feat_dim//2, num_cameras)
        )
        
    def forward(self, x, keypoints=None, camera_id=None, training=False):
        # Extract base features
        base_feat = self.feature_extractor(x, keypoints)
        
        if camera_id is not None and 0 <= camera_id < len(self.camera_adapters):
            # Apply camera-specific adaptation
            adapted_feat = self.camera_adapters[camera_id](base_feat)
            adapted_feat = F.normalize(adapted_feat, p=2, dim=1)
        else:
            adapted_feat = base_feat
            
        if training:
            # Domain classification for adversarial training
            cam_pred = self.camera_classifier(base_feat)
            return adapted_feat, cam_pred
        
        return adapted_feat

class ReIDBackbone:
    """
    Unified ReID backbone wrapper - tương thích với code cũ
    """
    
    def __init__(self, model_type='osnet', device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        
        # Load model based on type
        if model_type == 'osnet' or model_type == 'auto':
            self._load_osnet_model()
        elif model_type == 'enhanced':
            self._load_enhanced_model()
        else:
            self._load_osnet_model()  # Default fallback
            
        print(f"ReID backbone loaded: {self.model_type} on {self.device}")
    
    def _load_osnet_model(self):
        """Load OSNet model using torchreid"""
        try:
            import torchreid
            self.model = torchreid.models.build_model(
                name='osnet_x0_75',
                num_classes=1000,
                loss='softmax',
                pretrained=True
            )
            self.model.eval()
            self.model.to(self.device)
            
            # Preprocessing transform
            self.transform = T.Compose([
                T.Resize((256, 128)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
        except ImportError:
            print("⚠️ torchreid not available, using dummy model")
            self.model = None
            self.transform = T.Compose([
                T.Resize((256, 128)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def _load_enhanced_model(self):
        """Load enhanced ReID model"""
        self.model = EnhancedReIDNet(num_classes=1000)
        self.model.eval()
        self.model.to(self.device)
        
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, crops, **kwargs):
        """
        Extract ReID features từ crops
        
        Args:
            crops: List of crop images (numpy arrays)
            
        Returns:
            Tuple[global_features, stripe_features]
        """
        if not crops:
            return None, None
            
        try:
            # Preprocess crops
            tensors = []
            for crop in crops:
                if crop.size == 0:
                    continue
                    
                # Convert to PIL
                if isinstance(crop, np.ndarray):
                    crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                else:
                    crop_pil = crop
                    
                # Transform
                tensor = self.transform(crop_pil)
                tensors.append(tensor)
            
            if not tensors:
                return None, None
                
            # Batch process
            batch = torch.stack(tensors).to(self.device)
            
            with torch.no_grad():
                if self.model is None:
                    # Dummy features for testing
                    global_features = np.random.randn(len(crops), 512).astype(np.float32)
                    stripe_features = np.random.randn(len(crops), 8, 256).astype(np.float32)
                    
                    # Normalize
                    global_features = global_features / (np.linalg.norm(global_features, axis=1, keepdims=True) + 1e-6)
                    
                else:
                    # Real model inference
                    if hasattr(self.model, 'featuremaps'):
                        # OSNet model
                        # 1) Global embedding from the model head (512-d)
                        features = self.model(batch)
                        global_features = features.cpu().numpy()

                        # 2) Part-aware stripe features from feature maps (spatial pooling)
                        try:
                            fmap = self.model.featuremaps(batch)  # [B, C, H, W]
                            B, C, H, W = fmap.shape
                            H_stripes = 8
                            stripe_list = []
                            for s in range(H_stripes):
                                h0 = s * H // H_stripes
                                h1 = (s + 1) * H // H_stripes
                                region = fmap[:, :, h0:h1, :]
                                pooled = F.adaptive_avg_pool2d(region, (1, 1)).flatten(1)  # [B, C]
                                # L2 normalize each stripe vector
                                pooled = F.normalize(pooled, p=2, dim=1)
                                stripe_list.append(pooled)
                            stripes_tensor = torch.stack(stripe_list, dim=1)  # [B, H_stripes, C]
                            stripe_features = stripes_tensor.cpu().numpy()
                        except Exception:
                            # Fallback to reshape if featuremaps not available
                            stripe_features = global_features.reshape(len(crops), 8, -1)

                    else:
                        # Enhanced model
                        features = self.model(batch)  # returns final_feat already normalized
                        global_features = features.cpu().numpy()
                        # No reliable spatial map available here → fall back to chunking
                        stripe_features = global_features.reshape(len(crops), 8, -1)
                    
                    # Normalize global features (safety; Enhanced model already normalized)
                    global_features = global_features / (np.linalg.norm(global_features, axis=1, keepdims=True) + 1e-6)
            
            return global_features, stripe_features
            
        except Exception as e:
            print(f"ReID extraction error: {e}")
            return None, None
    
    def __call__(self, crops, **kwargs):
        """Callable interface for backward compatibility"""
        return self.extract_features(crops, **kwargs)

# Backward compatibility aliases
ReIDExtractor = ReIDBackbone

# Export classes
__all__ = [
    'SpatialAttention', 'ChannelAttention', 'PartPooling', 
    'EnhancedReIDNet', 'CameraAdaptiveReID', 
    'ReIDBackbone', 'ReIDExtractor'
]