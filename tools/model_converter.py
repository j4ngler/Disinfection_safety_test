# tools/model_converter.py
import torch
import torch.onnx
import numpy as np
from pathlib import Path
import onnxruntime as ort
from typing import Tuple, List, Optional

class ModelConverter:
    """
    Công cụ convert models giữa các format khác nhau
    """
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def pytorch_to_onnx(self, 
                       model: torch.nn.Module,
                       input_shape: Tuple[int, ...],
                       output_path: str,
                       input_names: List[str] = ['input'],
                       output_names: List[str] = ['output'],
                       dynamic_axes: Optional[dict] = None):
        """
        Convert PyTorch model sang ONNX
        
        Args:
            model: PyTorch model
            input_shape: Shape của input (C, H, W)
            output_path: Đường dẫn lưu file ONNX
            input_names: Tên các input nodes
            output_names: Tên các output nodes
            dynamic_axes: Dynamic dimensions
        """
        model.eval()
        
        # Tạo dummy input
        dummy_input = torch.randn(1, *input_shape).to(self.device)
        
        # Dynamic axes mặc định
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        
        try:
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                verbose=False
            )
            
            print(f"Model converted successfully to: {output_path}")
            
            # Verify conversion
            self._verify_onnx_model(output_path, dummy_input)
            
        except Exception as e:
            print(f"Conversion failed: {e}")
            raise
            
    def _verify_onnx_model(self, onnx_path: str, test_input: torch.Tensor):
        """
        Verify ONNX model hoạt động đúng
        """
        try:
            # Load ONNX model
            ort_session = ort.InferenceSession(onnx_path)
            
            # Prepare input
            input_name = ort_session.get_inputs()[0].name
            test_input_np = test_input.cpu().numpy()
            
            # Run inference
            ort_outputs = ort_session.run(None, {input_name: test_input_np})
            
            print(f"ONNX model verification passed")
            print(f"Input shape: {test_input_np.shape}")
            print(f"Output shape: {ort_outputs[0].shape}")
            
        except Exception as e:
            print(f"ONNX verification failed: {e}")
            
    def optimize_onnx(self, onnx_path: str, optimized_path: str):
        """
        Optimize ONNX model để tăng tốc inference
        """
        try:
            import onnxruntime.tools.optimization as opt
            
            # Create optimization config
            optimization_config = opt.OptimizationConfig(
                graph_optimization_level=opt.GraphOptimizationLevel.ORT_ENABLE_ALL,
                intra_op_num_threads=4
            )
            
            # Optimize
            opt.optimize_model(onnx_path, optimized_path, optimization_config)
            print(f"Optimized model saved to: {optimized_path}")
            
        except ImportError:
            print("ONNX optimization tools not available")
        except Exception as e:
            print(f"Optimization failed: {e}")
            
    def convert_reid_model(self, model_path: str, output_dir: str = "models/converted"):
        """
        Convert ReID model sang ONNX với config phù hợp
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Load model
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Giả sử có enhanced model
            from app.models.reid_backbone import EnhancedReIDNet
            model = EnhancedReIDNet(num_classes=checkpoint.get('num_classes', 100))
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            
            # Convert với input shape cho ReID (3, 256, 128)
            onnx_path = output_path / "reid_model.onnx"
            self.pytorch_to_onnx(
                model=model,
                input_shape=(3, 256, 128),
                output_path=str(onnx_path),
                input_names=['images'],
                output_names=['global_features', 'predictions'],
                dynamic_axes={
                    'images': {0: 'batch_size'},
                    'global_features': {0: 'batch_size'},
                    'predictions': {0: 'batch_size'}
                }
            )
            
            # Optimize
            optimized_path = output_path / "reid_model_optimized.onnx"
            self.optimize_onnx(str(onnx_path), str(optimized_path))
            
            return str(optimized_path)
            
        except Exception as e:
            print(f"ReID model conversion failed: {e}")
            return None
            
    def benchmark_model(self, onnx_path: str, input_shape: Tuple[int, ...], num_runs: int = 100):
        """
        Benchmark ONNX model performance
        """
        try:
            import time
            
            # Load model
            ort_session = ort.InferenceSession(onnx_path)
            input_name = ort_session.get_inputs()[0].name
            
            # Prepare test input
            test_input = np.random.randn(1, *input_shape).astype(np.float32)
            
            # Warmup
            for _ in range(10):
                ort_session.run(None, {input_name: test_input})
                
            # Benchmark
            start_time = time.time()
            for _ in range(num_runs):
                ort_session.run(None, {input_name: test_input})
            end_time = time.time()
            
            avg_time = (end_time - start_time) / num_runs * 1000  # ms
            fps = 1000 / avg_time
            
            print(f"Average inference time: {avg_time:.2f} ms")
            print(f"FPS: {fps:.1f}")
            
            return avg_time, fps
            
        except Exception as e:
            print(f"Benchmarking failed: {e}")
            return None, None

def main():
    """
    Example usage
    """
    converter = ModelConverter()
    
    # Convert pretrained ReID model
    model_path = "checkpoints/best_model.pth"
    if Path(model_path).exists():
        converted_path = converter.convert_reid_model(model_path)
        
        if converted_path:
            # Benchmark
            converter.benchmark_model(converted_path, (3, 256, 128))
    else:
        print(f"Model not found: {model_path}")

if __name__ == "__main__":
    main()
