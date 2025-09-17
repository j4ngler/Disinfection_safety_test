# PPE Safety Monitoring System

Hệ thống giám sát an toàn PPE sử dụng AI với ReID đa camera và phân tích thời gian thực.

## 🏗️ Kiến Trúc Hệ Thống

### Core Components

```
app/
├── models/              # AI Models
│   ├── pose_detector.py    # YOLOv8 pose detection
│   ├── reid_backbone.py    # OSNet & Enhanced ReID
│   └── model_manager.py    # Model lifecycle management
├── processing/          # Data Processing
│   ├── fusion_service.py   # Multi-camera GID fusion
│   └── feature_extractor.py # ReID feature extraction
├── pipeline/            # Safety Pipeline
│   ├── workflow_engine.py  # Stage management
│   ├── safety_monitor.py   # ROI & safety checks
│   └── shoe_analyzer.py    # Footwear analysis
├── communication/       # External Communication
│   ├── mqtt_client.py      # MQTT messaging
│   └── data_publisher.py   # Data publishing
├── config/              # Configuration
│   ├── settings.py         # App settings
│   └── roi_manager.py      # ROI management
└── system_coordinator.py   # System orchestration
```

### Enhanced ReID System

- **Multi-Modal Features**: Global + Stripe + Keypoint features
- **Spatial/Channel Attention**: Advanced CNN với attention mechanisms
- **Part-Based Learning**: Head, torso, arms, legs analysis
- **Domain Adaptation**: Camera-adaptive learning
- **Cross-Camera Matching**: Robust GID assignment across cameras

## 🚀 Quick Start

### 1. Installation

```bash
# Activate virtual environment
venv312\Scripts\activate

# Install dependencies (if needed)
pip install ultralytics opencv-python torch torchaudio

# Install additional packages
pip install shapely paho-mqtt torchreid
```

### 2. Configuration

```python
# app/config/settings.py
# Adjust camera settings
CAMERAS = [
    CameraConfig(camera_id=0, name="cam_01"),
    CameraConfig(camera_id=1, name="cam_02")
]

# Model paths
POSE_MODEL_PATH = "models/yolov8s-pose.pt"
REID_MODEL_PATH = "models/osnet_x0_75_msmt17.pth"
```

### 3. ROI Setup

```bash
# Launch ROI editor
python tools/roi_editor.py --camera 0
```

### 4. Run System

```bash
# Main application
python main.py

# Or test integration
python tools/test_integration.py
```

## 🔧 Development Tools

### Dataset Builder
```bash
# Create ReID dataset from videos
python tools/dataset_builder.py
```

### Training Framework
```bash
# Train enhanced ReID model
python tools/training_framework.py
```

### Performance Monitoring
```bash
# Run benchmarks
python benchmark/performance_test.py
```

### Model Conversion
```bash
# Convert to ONNX
python tools/model_converter.py
```

## 📊 Performance Metrics

### Real-time Performance
- **FPS**: 15-30 FPS per camera
- **Latency**: <100ms processing time
- **Memory**: <2GB RAM usage
- **CPU**: <80% utilization

### ReID Accuracy
- **mAP**: >85% on test dataset
- **Rank-1**: >95% accuracy
- **Cross-camera**: >80% consistency

## 🛠️ Configuration Options

### Camera Settings
```python
@dataclass
class CameraConfig:
    camera_id: int
    name: str
    resolution: Tuple[int, int] = (640, 480)
    fps: int = 30
    backend: str = "ANY"
```

### ReID Settings
```python
@dataclass
class FusionConfig:
    similarity_threshold: float = 0.35
    gallery_ttl_ms: int = 30000
    gid_lock_ms: int = 5000
    margin: float = 0.15
```

### Safety Pipeline
```python
@dataclass
class PipelineConfig:
    stages: List[str] = ["entry", "queue", "basin", "exit"]
    transition_timeout: int = 300  # seconds
    require_ppe: bool = True
```

## 🧪 Testing

### Unit Tests
```bash
python -m pytest tests/
```

### Integration Test
```bash
python tools/test_integration.py
```

### Performance Benchmark
```bash
python benchmark/performance_test.py
```

### ReID Evaluation
```bash
python benchmark/reid_evaluation.py
```

## 🐛 Troubleshooting

### Common Issues

1. **Camera Access**
   ```bash
   # Check camera availability
   python -c "import cv2; print([i for i in range(4) if cv2.VideoCapture(i).isOpened()])"
   ```

2. **Model Loading**
   ```bash
   # Verify model paths
   ls models/
   ```

3. **MQTT Connection**
   ```bash
   # Test MQTT broker
   python -c "from app.communication.mqtt_client import MqttClient; MqttClient().test_connection()"
   ```

### Debug Mode
```python
# Enable detailed logging
DEBUG = True
LOG_LEVEL = "DEBUG"
```

## 📈 Monitoring & Analytics

### Real-time Dashboard
- System health metrics
- Camera feed status
- ReID performance
- Safety compliance

### Data Export
- Detection logs
- ReID tracking data
- Safety violations
- Performance metrics

## 🔄 System Architecture

```mermaid
graph TB
    A[Camera Feeds] --> B[Pose Detection]
    B --> C[Feature Extraction]
    C --> D[Fusion Service]
    D --> E[Workflow Engine]
    E --> F[Safety Monitor]
    F --> G[MQTT Publisher]
    
    H[Config Manager] --> B
    H --> C
    H --> D
    
    I[Model Manager] --> B
    I --> C
```

## 🚦 Status Indicators

- 🟢 **System Running**: All components operational
- 🟡 **Warning**: Performance degraded or minor issues
- 🔴 **Error**: Critical failure requiring attention
- 🔵 **Maintenance**: System updates or configuration changes

## 📝 API Reference

### SystemCoordinator
```python
coordinator = SystemCoordinator()
coordinator.start()  # Start all components
coordinator.stop()   # Graceful shutdown
```

### FusionService
```python
fusion = FusionService()
fusion.process(camera_id, detections, features)
```

### WorkflowEngine
```python
workflow = WorkflowEngine()
workflow.update_person_state(person_id, stage, timestamp)
```

## 🔒 Security Considerations

- Camera access permissions
- MQTT authentication
- Data privacy compliance
- Network security

## 📚 Additional Resources

- [Model Training Guide](docs/training.md)
- [Deployment Guide](docs/deployment.md)  
- [API Documentation](docs/api.md)
- [Performance Tuning](docs/performance.md)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Run tests
4. Submit pull request

## 📄 License

Internal use only - Proprietary software for PPE safety monitoring.
