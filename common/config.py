import yaml
import os
from typing import Dict, Any


def load_config(config_path: str = None) -> Dict[str, Any]:
    if config_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, '..', 'config', 'config.yaml')
    
    config_path = os.path.abspath(config_path)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def get_server_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('server', {})


def get_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('model', {})


def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('training', {})


def get_dp_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('differential_privacy', {})


def get_kd_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('knowledge_distillation', {})


def get_client_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('client', {})


def get_visualization_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return config.get('visualization', {})


if __name__ == "__main__":
    config = load_config()
    print("Server config:", get_server_config(config))
    print("Model config:", get_model_config(config))
    print("Training config:", get_training_config(config))
    print("DP config:", get_dp_config(config))
    print("KD config:", get_kd_config(config))
    print("Client config:", get_client_config(config))
    print("Visualization config:", get_visualization_config(config))
