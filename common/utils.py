import logging
import sys
import os
import torch
import numpy as np
import json
from datetime import datetime
from typing import Dict, Any, Optional, List
import threading
import psutil


class ThreadSafeSingleton:
    _instances = {}
    _lock = threading.Lock()
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            with cls._lock:
                if cls not in cls._instances:
                    cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


def setup_logger(name: str, log_dir: str = "./logs", log_level: int = logging.INFO) -> logging.Logger:
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(process)d - %(threadName)s - %(message)s'
    )
    
    timestamp = datetime.now().strftime("%Y%m%d")
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"{name}_{timestamp}.log"),
        encoding='utf-8'
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


class ResourceMonitor:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        
    def get_cpu_usage(self, interval: float = 0.1) -> float:
        try:
            return self.process.cpu_percent(interval=interval)
        except:
            return 0.0
    
    def get_memory_usage(self) -> Dict[str, float]:
        try:
            memory_info = self.process.memory_info()
            return {
                'rss_mb': memory_info.rss / (1024 * 1024),
                'vms_mb': memory_info.vms / (1024 * 1024),
                'percent': self.process.memory_percent()
            }
        except:
            return {'rss_mb': 0, 'vms_mb': 0, 'percent': 0}
    
    def get_gpu_usage(self) -> Optional[Dict[str, float]]:
        try:
            if torch.cuda.is_available():
                gpu_memory_allocated = torch.cuda.memory_allocated() / (1024 * 1024)
                gpu_memory_reserved = torch.cuda.memory_reserved() / (1024 * 1024)
                return {
                    'memory_allocated_mb': gpu_memory_allocated,
                    'memory_reserved_mb': gpu_memory_reserved,
                    'available': True
                }
        except:
            pass
        return {'available': False}
    
    def get_full_stats(self) -> Dict[str, Any]:
        return {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': self.get_cpu_usage(interval=0.01),
            'memory': self.get_memory_usage(),
            'gpu': self.get_gpu_usage()
        }


class CheckpointManager:
    def __init__(self, checkpoint_dir: str = "./checkpoints", client_id: str = "default"):
        self.checkpoint_dir = os.path.join(checkpoint_dir, client_id)
        self.client_id = client_id
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.logger = setup_logger(f"checkpoint_{client_id}")
    
    def save_checkpoint(self, 
                        round_num: int,
                        model_state: Dict[str, torch.Tensor],
                        optimizer_state: Optional[Dict] = None,
                        metrics: Optional[Dict] = None,
                        privacy_state: Optional[Dict] = None) -> str:
        try:
            checkpoint = {
                'round': round_num,
                'model_state': model_state,
                'optimizer_state': optimizer_state,
                'metrics': metrics,
                'privacy_state': privacy_state,
                'timestamp': datetime.now().isoformat(),
                'client_id': self.client_id
            }
            
            filename = f"checkpoint_round_{round_num}.pt"
            filepath = os.path.join(self.checkpoint_dir, filename)
            
            torch.save(checkpoint, filepath)
            
            latest_path = os.path.join(self.checkpoint_dir, "checkpoint_latest.pt")
            torch.save(checkpoint, latest_path)
            
            self.logger.info(f"Checkpoint saved: round {round_num} -> {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")
            raise
    
    def load_checkpoint(self, round_num: Optional[int] = None) -> Optional[Dict]:
        try:
            if round_num is None:
                filepath = os.path.join(self.checkpoint_dir, "checkpoint_latest.pt")
            else:
                filepath = os.path.join(self.checkpoint_dir, f"checkpoint_round_{round_num}.pt")
            
            if not os.path.exists(filepath):
                self.logger.warning(f"Checkpoint not found: {filepath}")
                return None
            
            checkpoint = torch.load(filepath, map_location='cpu')
            self.logger.info(f"Checkpoint loaded: round {checkpoint.get('round', 'unknown')}")
            return checkpoint
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}")
            return None
    
    def list_checkpoints(self) -> List[str]:
        try:
            checkpoints = [f for f in os.listdir(self.checkpoint_dir) 
                          if f.startswith("checkpoint_round_") and f.endswith(".pt")]
            checkpoints.sort(key=lambda x: int(x.split("_")[2].split(".")[0]))
            return checkpoints
        except:
            return []
    
    def cleanup_old_checkpoints(self, keep_last: int = 5):
        try:
            checkpoints = self.list_checkpoints()
            if len(checkpoints) > keep_last:
                to_delete = checkpoints[:-keep_last]
                for f in to_delete:
                    filepath = os.path.join(self.checkpoint_dir, f)
                    os.remove(filepath)
                    self.logger.info(f"Old checkpoint deleted: {f}")
        except Exception as e:
            self.logger.error(f"Failed to cleanup checkpoints: {e}")


class ExceptionHandler:
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or setup_logger("exception_handler")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            error_msg = f"Exception: {exc_type.__name__}: {exc_val}"
            self.logger.error(error_msg, exc_info=(exc_type, exc_val, exc_tb))
            return False
        return True
    
    def wrap_function(self, func, default_return=None, reraise: bool = False):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                self.logger.error(f"Error in {func.__name__}: {e}", exc_info=True)
                if reraise:
                    raise
                return default_return
        return wrapper


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        return super().default(obj)


def safe_json_serialize(obj: Any) -> str:
    return json.dumps(obj, cls=NumpyEncoder, indent=2)


def calculate_model_stats(model: torch.nn.Module) -> Dict[str, Any]:
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)
    }


def validate_model_state(model_state: Dict[str, torch.Tensor], 
                         expected_keys: Optional[List[str]] = None) -> bool:
    if not isinstance(model_state, dict):
        return False
    
    for key, value in model_state.items():
        if not isinstance(key, str):
            return False
        if not isinstance(value, torch.Tensor):
            return False
    
    if expected_keys:
        for key in expected_keys:
            if key not in model_state:
                return False
    
    return True


def clone_and_detach(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone().detach().cpu()
