# tests/test_models.py
import unittest
import numpy as np
import torch
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

class TestPoseDetector(unittest.TestCase):
    """
    Test cases cho Pose Detector
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.models.pose_detector import PoseDetector
            self.pose_detector = PoseDetector()
        except ImportError:
            self.skipTest("Pose detector not available")
            
    def test_detection(self):
        """
        Test pose detection trên dummy frame
        """
        # Create dummy frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Run detection
        results = self.pose_detector.detect_and_track(frame)
        
        # Should return results object
        self.assertIsNotNone(results)
        
    def test_batch_detection(self):
        """
        Test batch detection
        """
        # Create multiple dummy frames
        frames = []
        for i in range(3):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            frames.append(frame)
            
        # Run batch detection
        for frame in frames:
            results = self.pose_detector.detect_and_track(frame)
            self.assertIsNotNone(results)

class TestModelManager(unittest.TestCase):
    """
    Test cases cho Model Manager
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.models.model_manager import ModelManager
            self.model_manager = ModelManager()
        except ImportError:
            self.skipTest("Model manager not available")
            
    def test_pose_detector_loading(self):
        """
        Test pose detector loading
        """
        pose_detector = self.model_manager.get_pose_detector()
        self.assertIsNotNone(pose_detector)
        
    def test_reid_backbone_loading(self):
        """
        Test ReID backbone loading
        """
        reid_backbone = self.model_manager.get_reid_backbone()
        self.assertIsNotNone(reid_backbone)
        
    def test_model_caching(self):
        """
        Test model caching behavior
        """
        # First call
        pose_detector_1 = self.model_manager.get_pose_detector()
        
        # Second call (should return cached)
        pose_detector_2 = self.model_manager.get_pose_detector()
        
        # Should be same instance
        self.assertIs(pose_detector_1, pose_detector_2)

class TestReIDBackboneIntegration(unittest.TestCase):
    """
    Integration tests cho ReID Backbone
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.models.reid_backbone import ReIDBackbone
            self.reid_backbone = ReIDBackbone()
        except ImportError:
            self.skipTest("ReID backbone not available")
            
    def test_model_switching(self):
        """
        Test automatic model switching
        """
        # Test với OSNet (default)
        crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
        global_feat, stripe_feat = self.reid_backbone.extract_features([crop])
        
        self.assertIsNotNone(global_feat)
        self.assertIsNotNone(stripe_feat)
        
    def test_feature_normalization(self):
        """
        Test feature normalization
        """
        crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
        global_feat, stripe_feat = self.reid_backbone.extract_features([crop])
        
        if global_feat is not None and len(global_feat) > 0:
            # Check if features are normalized
            norm = np.linalg.norm(global_feat[0])
            self.assertAlmostEqual(norm, 1.0, places=5)
            
    def test_consistency(self):
        """
        Test feature extraction consistency
        """
        crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
        
        # Extract features multiple times
        feat1, _ = self.reid_backbone.extract_features([crop])
        feat2, _ = self.reid_backbone.extract_features([crop])
        
        if feat1 is not None and feat2 is not None:
            # Should be identical for same input
            np.testing.assert_array_almost_equal(feat1[0], feat2[0], decimal=5)

class TestEnhancedFeatures(unittest.TestCase):
    """
    Test cases cho Enhanced ReID features (nếu có)
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.models.reid_backbone import EnhancedReIDNet
            self.enhanced_model = EnhancedReIDNet(num_classes=100)
        except ImportError:
            self.skipTest("Enhanced ReID model not available")
            
    def test_enhanced_architecture(self):
        """
        Test enhanced model architecture
        """
        # Create dummy input
        x = torch.randn(1, 3, 256, 128)
        
        # Forward pass
        with torch.no_grad():
            outputs = self.enhanced_model(x)
            
        # Should return tuple of outputs
        self.assertIsInstance(outputs, tuple)
        self.assertEqual(len(outputs), 2)  # predictions, features
        
    def test_attention_mechanisms(self):
        """
        Test attention mechanisms trong enhanced model
        """
        # Test spatial attention
        if hasattr(self.enhanced_model, 'spatial_attention'):
            x = torch.randn(1, 256, 16, 8)  # Feature map
            attn_out = self.enhanced_model.spatial_attention(x)
            self.assertEqual(attn_out.shape, x.shape)
            
        # Test channel attention
        if hasattr(self.enhanced_model, 'channel_attention'):
            x = torch.randn(1, 256, 16, 8)  # Feature map
            attn_out = self.enhanced_model.channel_attention(x)
            self.assertEqual(attn_out.shape, x.shape)

if __name__ == '__main__':
    unittest.main()
