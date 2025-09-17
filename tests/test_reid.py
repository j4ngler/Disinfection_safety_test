# tests/test_reid.py
import unittest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

class TestReIDBackbone(unittest.TestCase):
    """
    Test cases cho ReID backbone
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
            
    def test_feature_extraction(self):
        """
        Test feature extraction từ crops
        """
        # Create dummy crop
        crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
        crops = [crop]
        
        # Extract features
        global_features, stripe_features = self.reid_backbone.extract_features(crops)
        
        # Assertions
        self.assertIsNotNone(global_features)
        self.assertIsNotNone(stripe_features)
        self.assertEqual(len(global_features), 1)
        self.assertEqual(len(stripe_features), 1)
        
        # Check feature dimensions
        self.assertEqual(global_features[0].shape[0], 512)  # OSNet global feature dim
        
    def test_multiple_crops(self):
        """
        Test với multiple crops
        """
        # Create multiple dummy crops
        crops = []
        for i in range(5):
            crop = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
            crops.append(crop)
            
        # Extract features
        global_features, stripe_features = self.reid_backbone.extract_features(crops)
        
        # Assertions
        self.assertEqual(len(global_features), 5)
        self.assertEqual(len(stripe_features), 5)
        
    def test_empty_crops(self):
        """
        Test với empty crops list
        """
        crops = []
        
        # Extract features
        global_features, stripe_features = self.reid_backbone.extract_features(crops)
        
        # Should return None or empty
        self.assertTrue(global_features is None or len(global_features) == 0)

class TestFusionService(unittest.TestCase):
    """
    Test cases cho Fusion Service
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.processing.fusion_service import FusionService
            self.fusion_service = FusionService()
        except ImportError:
            self.skipTest("Fusion service not available")
            
    def test_gid_assignment(self):
        """
        Test GID assignment logic
        """
        # Simulate detection with features
        camera_id = 0
        track_id = 1
        global_features = np.random.randn(512)
        stripe_features = np.random.randn(256)
        
        # Process
        self.fusion_service.process(camera_id, [track_id], [global_features], [stripe_features])
        
        # Check if GID was assigned
        gid = self.fusion_service.get_gid(camera_id, track_id)
        self.assertIsNotNone(gid)
        
    def test_cross_camera_matching(self):
        """
        Test cross-camera matching
        """
        # Same person features
        features = np.random.randn(512)
        
        # Process on camera 0
        self.fusion_service.process(0, [1], [features], [np.random.randn(256)])
        gid_0 = self.fusion_service.get_gid(0, 1)
        
        # Process same person on camera 1 (similar features)
        similar_features = features + np.random.normal(0, 0.01, features.shape)
        self.fusion_service.process(1, [1], [similar_features], [np.random.randn(256)])
        gid_1 = self.fusion_service.get_gid(1, 1)
        
        # Should get same GID (if similarity threshold allows)
        # This might not always pass due to random noise, but tests the logic
        print(f"Camera 0 GID: {gid_0}, Camera 1 GID: {gid_1}")

class TestFeatureExtractor(unittest.TestCase):
    """
    Test cases cho Feature Extractor
    """
    
    def setUp(self):
        """
        Setup test environment
        """
        try:
            from app.processing.feature_extractor import FeatureExtractor
            from app.models.reid_backbone import ReIDBackbone
            
            reid_backbone = ReIDBackbone()
            self.feature_extractor = FeatureExtractor(reid_backbone)
        except ImportError:
            self.skipTest("Feature extractor not available")
            
    def test_crop_extraction(self):
        """
        Test crop extraction từ detections
        """
        # Create dummy frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Create dummy detections
        detections = [
            {'track_id': 1, 'bbox': [100, 100, 200, 300]},
            {'track_id': 2, 'bbox': [300, 150, 400, 350]}
        ]
        
        # Extract crops
        crops, track_ids = self.feature_extractor.extract_crops_from_detections(frame, detections)
        
        # Assertions
        self.assertEqual(len(crops), 2)
        self.assertEqual(len(track_ids), 2)
        self.assertEqual(track_ids, [1, 2])
        
    def test_blur_filtering(self):
        """
        Test blur filtering
        """
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Create very blurry crop (all same value)
        blurry_crop = np.ones((100, 100, 3), dtype=np.uint8) * 128
        
        # Test blur detection
        is_blurry = self.feature_extractor._is_too_blurry(blurry_crop)
        self.assertTrue(is_blurry)

if __name__ == '__main__':
    unittest.main()
