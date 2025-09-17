# app/pipeline/workflow_engine.py
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class StageConfig:
    """Configuration cho một stage trong pipeline"""
    name: str
    signal_key: str
    required_time: float
    continuous: bool = False

@dataclass
class PipelineState:
    """Trạng thái của pipeline"""
    stages: List[StageConfig]
    times: List[float] = None
    done: List[bool] = None
    tick: float = 0.0
    
    def __post_init__(self):
        if self.times is None: 
            self.times = [0.0] * len(self.stages)
        if self.done is None: 
            self.done = [False] * len(self.stages)

def init_pipeline(stages_cfg: List[StageConfig]) -> PipelineState:
    """Khởi tạo pipeline"""
    return PipelineState(stages=stages_cfg)

def update_pipeline(pipeline: PipelineState, now: float, signals: Dict[str, Any]):
    """Cập nhật trạng thái pipeline"""
    if pipeline.tick == 0.0:
        pipeline.tick = now
        return
        
    dt = max(0.0, now - pipeline.tick)
    pipeline.tick = now
    
    for i, (cfg, t, d) in enumerate(zip(pipeline.stages, pipeline.times, pipeline.done)):
        if d:  # Stage đã hoàn thành
            continue
            
        active = bool(signals.get(cfg.signal_key, False))
        
        if active:
            pipeline.times[i] += dt
            if pipeline.times[i] >= cfg.required_time:
                pipeline.done[i] = True
        elif cfg.continuous:
            # Reset nếu stage yêu cầu continuous và không active
            pipeline.times[i] = 0.0
            
        # Chỉ xử lý stage hiện tại (sequential)
        break

def pipeline_status(pipeline: PipelineState) -> Dict[str, Any]:
    """Lấy trạng thái pipeline"""
    return {
        "stages": [
            {
                "name": cfg.name, 
                "t": t, 
                "req": cfg.required_time, 
                "done": d
            }
            for cfg, t, d in zip(pipeline.stages, pipeline.times, pipeline.done)
        ],
        "done_all": all(pipeline.done)
    }

class WorkflowEngine:
    """
    Engine quản lý workflow cho multiple people
    """
    
    def __init__(self, stages_config: List[StageConfig]):
        self.stages_config = stages_config
        self.pipelines = {}  # person_id -> PipelineState
        
    def update_person(self, person_id: str, signals: Dict[str, Any], timestamp: float):
        """Cập nhật workflow cho một person"""
        if person_id not in self.pipelines:
            self.pipelines[person_id] = init_pipeline(self.stages_config)
            
        update_pipeline(self.pipelines[person_id], timestamp, signals)
        
    def get_status(self, person_id: str) -> Dict[str, Any]:
        """Lấy trạng thái workflow của person"""
        if person_id not in self.pipelines:
            return {"stages": [], "done_all": False}
            
        return pipeline_status(self.pipelines[person_id])
        
    def cleanup_expired(self, current_time: float, timeout: float = 300):
        """Dọn dẹp pipeline của người đã không xuất hiện lâu"""
        # TODO: Implement cleanup logic based on last_seen time
        pass
        
    def get_all_status(self) -> Dict[str, Dict[str, Any]]:
        """Lấy trạng thái tất cả workflows"""
        return {
            person_id: pipeline_status(pipeline)
            for person_id, pipeline in self.pipelines.items()
        }
