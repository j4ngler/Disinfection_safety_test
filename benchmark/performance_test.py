# benchmark/performance_test.py
import time
import psutil
import threading
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path
import json

@dataclass
class PerformanceMetrics:
    """
    Metrics cho performance evaluation
    """
    fps: float
    cpu_usage: float
    memory_usage: float
    gpu_usage: Optional[float]
    inference_time: float
    processing_time: float
    total_detections: int
    reid_matches: int
    timestamp: float

class PerformanceMonitor:
    """
    Monitor system performance trong real-time
    """
    
    def __init__(self, sample_interval: float = 1.0):
        self.sample_interval = sample_interval
        self.metrics_history: List[PerformanceMetrics] = []
        self.monitoring = False
        self.monitor_thread = None
        
        # Stats counters
        self.frame_count = 0
        self.detection_count = 0
        self.reid_match_count = 0
        self.start_time = time.time()
        
        # GPU monitoring (if available)
        self.gpu_available = False
        try:
            import GPUtil
            self.gpu_available = True
        except ImportError:
            pass
            
    def start_monitoring(self):
        """
        Bắt đầu monitoring
        """
        if self.monitoring:
            return
            
        self.monitoring = True
        self.start_time = time.time()
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """
        Dừng monitoring
        """
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
            
    def _monitor_loop(self):
        """
        Loop chính của monitoring
        """
        while self.monitoring:
            try:
                # CPU và Memory
                cpu_usage = psutil.cpu_percent(interval=None)
                memory = psutil.virtual_memory()
                memory_usage = memory.percent
                
                # GPU (nếu có)
                gpu_usage = None
                if self.gpu_available:
                    try:
                        import GPUtil
                        gpus = GPUtil.getGPUs()
                        if gpus:
                            gpu_usage = gpus[0].load * 100
                    except:
                        pass
                
                # FPS calculation
                current_time = time.time()
                elapsed = current_time - self.start_time
                fps = self.frame_count / elapsed if elapsed > 0 else 0
                
                # Create metrics
                metrics = PerformanceMetrics(
                    fps=fps,
                    cpu_usage=cpu_usage,
                    memory_usage=memory_usage,
                    gpu_usage=gpu_usage,
                    inference_time=0,  # Will be updated by specific components
                    processing_time=0,  # Will be updated by specific components
                    total_detections=self.detection_count,
                    reid_matches=self.reid_match_count,
                    timestamp=current_time
                )
                
                self.metrics_history.append(metrics)
                
                # Keep only last 1000 samples
                if len(self.metrics_history) > 1000:
                    self.metrics_history = self.metrics_history[-1000:]
                    
            except Exception as e:
                print(f"Monitoring error: {e}")
                
            time.sleep(self.sample_interval)
            
    def log_frame(self):
        """
        Log một frame đã được xử lý
        """
        self.frame_count += 1
        
    def log_detection(self, count: int = 1):
        """
        Log detections
        """
        self.detection_count += count
        
    def log_reid_match(self, count: int = 1):
        """
        Log ReID matches
        """
        self.reid_match_count += count
        
    def get_current_stats(self) -> Dict:
        """
        Lấy stats hiện tại
        """
        if not self.metrics_history:
            return {}
            
        latest = self.metrics_history[-1]
        
        # Calculate averages over last 10 samples
        recent_metrics = self.metrics_history[-10:]
        
        avg_fps = np.mean([m.fps for m in recent_metrics])
        avg_cpu = np.mean([m.cpu_usage for m in recent_metrics])
        avg_memory = np.mean([m.memory_usage for m in recent_metrics])
        avg_gpu = np.mean([m.gpu_usage for m in recent_metrics if m.gpu_usage is not None])
        
        return {
            'current_fps': latest.fps,
            'avg_fps': avg_fps,
            'current_cpu': latest.cpu_usage,
            'avg_cpu': avg_cpu,
            'current_memory': latest.memory_usage,
            'avg_memory': avg_memory,
            'current_gpu': latest.gpu_usage,
            'avg_gpu': avg_gpu if not np.isnan(avg_gpu) else None,
            'total_detections': latest.total_detections,
            'reid_matches': latest.reid_matches,
            'uptime': time.time() - self.start_time
        }
        
    def save_report(self, filepath: str):
        """
        Lưu performance report
        """
        report = {
            'summary': self.get_current_stats(),
            'metrics_history': [
                {
                    'timestamp': m.timestamp,
                    'fps': m.fps,
                    'cpu_usage': m.cpu_usage,
                    'memory_usage': m.memory_usage,
                    'gpu_usage': m.gpu_usage,
                    'total_detections': m.total_detections,
                    'reid_matches': m.reid_matches
                }
                for m in self.metrics_history
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
            
        print(f"Performance report saved to: {filepath}")

class BenchmarkRunner:
    """
    Chạy benchmark tests cho các components
    """
    
    def __init__(self):
        self.results = {}
        
    def benchmark_model_inference(self, model, test_data, num_iterations: int = 100):
        """
        Benchmark model inference speed
        """
        print(f"Benchmarking model inference ({num_iterations} iterations)...")
        
        # Warmup
        for _ in range(10):
            model(test_data)
            
        # Actual benchmark
        times = []
        for _ in range(num_iterations):
            start_time = time.time()
            output = model(test_data)
            end_time = time.time()
            times.append((end_time - start_time) * 1000)  # Convert to ms
            
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        fps = 1000 / avg_time
        
        result = {
            'avg_inference_time_ms': avg_time,
            'std_inference_time_ms': std_time,
            'min_inference_time_ms': min_time,
            'max_inference_time_ms': max_time,
            'fps': fps
        }
        
        print(f"Average inference time: {avg_time:.2f}ms ± {std_time:.2f}ms")
        print(f"FPS: {fps:.1f}")
        
        return result
        
    def benchmark_reid_similarity(self, reid_extractor, test_crops, num_iterations: int = 100):
        """
        Benchmark ReID feature extraction và similarity computation
        """
        print(f"Benchmarking ReID similarity ({num_iterations} iterations)...")
        
        # Extract features once for comparison
        base_features = reid_extractor.extract_features([test_crops[0]])
        
        extraction_times = []
        similarity_times = []
        
        for _ in range(num_iterations):
            # Benchmark feature extraction
            start_time = time.time()
            features = reid_extractor.extract_features([test_crops[0]])
            extraction_time = (time.time() - start_time) * 1000
            extraction_times.append(extraction_time)
            
            # Benchmark similarity computation
            start_time = time.time()
            # Giả sử có cosine similarity function
            import torch
            similarity = torch.cosine_similarity(
                torch.tensor(features[0]), 
                torch.tensor(base_features[0])
            )
            similarity_time = (time.time() - start_time) * 1000
            similarity_times.append(similarity_time)
            
        result = {
            'avg_extraction_time_ms': np.mean(extraction_times),
            'avg_similarity_time_ms': np.mean(similarity_times),
            'extraction_fps': 1000 / np.mean(extraction_times),
            'similarity_fps': 1000 / np.mean(similarity_times)
        }
        
        print(f"Feature extraction: {result['avg_extraction_time_ms']:.2f}ms")
        print(f"Similarity computation: {result['avg_similarity_time_ms']:.2f}ms")
        
        return result
        
    def run_full_benchmark(self, system_coordinator, duration: int = 300):
        """
        Chạy full system benchmark
        """
        print(f"Running full system benchmark for {duration} seconds...")
        
        monitor = PerformanceMonitor(sample_interval=0.5)
        monitor.start_monitoring()
        
        try:
            # Start system
            system_coordinator.start()
            
            # Let it run
            time.sleep(duration)
            
            # Stop system
            system_coordinator.stop()
            
        finally:
            monitor.stop_monitoring()
            
        # Generate report
        stats = monitor.get_current_stats()
        report_path = f"benchmark/report_{int(time.time())}.json"
        monitor.save_report(report_path)
        
        return stats

def main():
    """
    Example usage
    """
    # Create benchmark runner
    runner = BenchmarkRunner()
    
    print("🚀 Starting Performance Benchmark...")
    
    # Performance monitor example
    monitor = PerformanceMonitor()
    monitor.start_monitoring()
    
    # Simulate some activity
    for i in range(60):
        time.sleep(0.5)
        monitor.log_frame()
        
        if i % 10 == 0:
            monitor.log_detection(2)
            monitor.log_reid_match(1)
            
    monitor.stop_monitoring()
    
    # Print results
    stats = monitor.get_current_stats()
    print(f"Final FPS: {stats.get('current_fps', 0):.1f}")
    print(f"Average CPU: {stats.get('avg_cpu', 0):.1f}%")
    print(f"Average Memory: {stats.get('avg_memory', 0):.1f}%")
    
    # Save report
    monitor.save_report("benchmark/example_report.json")

if __name__ == "__main__":
    main()
