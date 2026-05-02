import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from scipy.stats import laplace, norm
import math


class AdaptiveNoiseMechanism:
    def __init__(self, 
                 epsilon: float = 1.0, 
                 delta: float = 1e-5,
                 max_grad_norm: float = 1.0,
                 noise_multiplier: float = 1.1,
                 min_noise_scale: float = 0.1,
                 max_noise_scale: float = 2.0,
                 adaptive: bool = True):
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self.base_noise_multiplier = noise_multiplier
        self.min_noise_scale = min_noise_scale
        self.max_noise_scale = max_noise_scale
        self.adaptive = adaptive
        
        self.gradient_norms_history = []
        self.noise_scales_history = []
        self.privacy_consumption = []

    def compute_adaptive_noise_scale(self, gradient_norms: List[float]) -> float:
        if not self.adaptive or not gradient_norms:
            return self.base_noise_multiplier
        
        avg_norm = np.mean(gradient_norms)
        std_norm = np.std(gradient_norms) if len(gradient_norms) > 1 else 0.0
        
        norm_ratio = avg_norm / self.max_grad_norm
        
        if norm_ratio < 0.3:
            adaptive_scale = self.base_noise_multiplier * 0.5
        elif norm_ratio < 0.7:
            adaptive_scale = self.base_noise_multiplier
        else:
            adaptive_scale = self.base_noise_multiplier * 1.5
        
        if std_norm > avg_norm * 0.5:
            adaptive_scale *= 1.2
        
        adaptive_scale = max(self.min_noise_scale, min(self.max_noise_scale, adaptive_scale))
        
        self.gradient_norms_history.append(avg_norm)
        self.noise_scales_history.append(adaptive_scale)
        
        return adaptive_scale

    def add_noise_to_gradients(self, 
                                 model: nn.Module, 
                                 gradient_norms: List[float],
                                 batch_size: int) -> float:
        noise_scale = self.compute_adaptive_noise_scale(gradient_norms)
        
        sensitivity = self.max_grad_norm
        
        sigma = noise_scale * sensitivity / math.sqrt(batch_size)
        
        total_noise_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.normal(
                    mean=0.0, 
                    std=sigma, 
                    size=param.grad.shape,
                    device=param.grad.device
                )
                param.grad.add_(noise)
                total_noise_norm += torch.norm(noise).item()
        
        epsilon_consumed = self._compute_privacy_cost(noise_scale, batch_size)
        self.privacy_consumption.append(epsilon_consumed)
        
        return epsilon_consumed

    def add_noise_to_parameters(self, 
                                  model_state: Dict[str, torch.Tensor],
                                  noise_scale: Optional[float] = None) -> Tuple[Dict[str, torch.Tensor], float]:
        if noise_scale is None:
            noise_scale = self.base_noise_multiplier
        
        noisy_state = {}
        total_noise = 0.0
        
        for key, param in model_state.items():
            sigma = noise_scale * self.max_grad_norm
            noise = torch.normal(
                mean=0.0,
                std=sigma,
                size=param.shape,
                device=param.device
            )
            noisy_state[key] = param + noise
            total_noise += torch.norm(noise).item()
        
        epsilon_consumed = self._compute_privacy_cost(noise_scale, 1)
        
        return noisy_state, epsilon_consumed

    def _compute_privacy_cost(self, noise_scale: float, batch_size: int) -> float:
        if self.delta == 0:
            return 2.0 * noise_scale
        
        epsilon = (noise_scale * math.sqrt(2 * math.log(1.25 / self.delta)))
        return epsilon

    def clip_gradients(self, model: nn.Module) -> float:
        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        
        total_norm = total_norm ** (0.5)
        
        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)
        
        return total_norm

    def get_privacy_summary(self) -> Dict[str, Any]:
        total_epsilon_used = sum(self.privacy_consumption)
        
        return {
            'initial_epsilon': self.epsilon,
            'initial_delta': self.delta,
            'total_epsilon_used': total_epsilon_used,
            'remaining_epsilon': self.epsilon - total_epsilon_used,
            'num_updates': len(self.privacy_consumption),
            'average_noise_scale': np.mean(self.noise_scales_history) if self.noise_scales_history else 0.0,
            'is_adaptive': self.adaptive
        }

    def reset(self):
        self.gradient_norms_history = []
        self.noise_scales_history = []
        self.privacy_consumption = []


class DifferentialPrivacyEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        dp_config = config.get('differential_privacy', {})
        
        self.enabled = dp_config.get('enabled', True)
        self.epsilon = dp_config.get('epsilon', 1.0)
        self.delta = dp_config.get('delta', 1e-5)
        self.max_grad_norm = dp_config.get('max_grad_norm', 1.0)
        self.noise_multiplier = dp_config.get('noise_multiplier', 1.1)
        self.adaptive_noise = dp_config.get('adaptive_noise', True)
        self.min_noise_scale = dp_config.get('min_noise_scale', 0.1)
        self.max_noise_scale = dp_config.get('max_noise_scale', 2.0)
        
        self.noise_mechanism = AdaptiveNoiseMechanism(
            epsilon=self.epsilon,
            delta=self.delta,
            max_grad_norm=self.max_grad_norm,
            noise_multiplier=self.noise_multiplier,
            min_noise_scale=self.min_noise_scale,
            max_noise_scale=self.max_noise_scale,
            adaptive=self.adaptive_noise
        )
        
        self.gradient_norms = []
        self.batch_count = 0

    def before_backward(self, model: nn.Module, batch_size: int):
        if not self.enabled:
            return
        
        self.batch_count = batch_size

    def after_backward(self, model: nn.Module) -> float:
        if not self.enabled:
            return 0.0
        
        grad_norm = self.noise_mechanism.clip_gradients(model)
        self.gradient_norms.append(grad_norm)
        
        epsilon_consumed = self.noise_mechanism.add_noise_to_gradients(
            model, 
            self.gradient_norms[-5:],
            self.batch_count
        )
        
        return epsilon_consumed

    def privatize_model_update(self, model_state: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], float]:
        if not self.enabled:
            return model_state, 0.0
        
        noisy_state, epsilon_consumed = self.noise_mechanism.add_noise_to_parameters(model_state)
        return noisy_state, epsilon_consumed

    def get_privacy_status(self) -> Dict[str, Any]:
        if not self.enabled:
            return {'enabled': False, 'status': 'differential_privacy_disabled'}
        
        summary = self.noise_mechanism.get_privacy_summary()
        summary['enabled'] = True
        
        if self.gradient_norms:
            summary['recent_gradient_norms'] = {
                'mean': float(np.mean(self.gradient_norms)),
                'std': float(np.std(self.gradient_norms)) if len(self.gradient_norms) > 1 else 0.0,
                'min': float(np.min(self.gradient_norms)),
                'max': float(np.max(self.gradient_norms))
            }
        
        return summary

    def can_continue_training(self) -> bool:
        if not self.enabled:
            return True
        
        summary = self.noise_mechanism.get_privacy_summary()
        return summary['remaining_epsilon'] > 0.1

    def reset(self):
        self.noise_mechanism.reset()
        self.gradient_norms = []
        self.batch_count = 0
