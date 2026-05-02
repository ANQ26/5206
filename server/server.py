import torch
import copy
import json
import threading
from typing import Dict, List, Any, Optional
from datetime import datetime
from collections import OrderedDict
import numpy as np

from .aggregator import FederatedAggregator
from common.models import TeacherModel, StudentModel


class FederatedServer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.server_config = config.get('server', {})
        self.model_config = config.get('model', {})
        
        self.host = self.server_config.get('host', '127.0.0.1')
        self.port = self.server_config.get('port', 5000)
        self.max_rounds = self.server_config.get('max_rounds', 10)
        self.min_clients = self.server_config.get('min_clients', 2)
        self.aggregation_strategy = self.server_config.get('aggregation_strategy', 'fedavg')
        
        self.aggregator = FederatedAggregator(strategy=self.aggregation_strategy)
        
        self.global_model = self._init_global_model()
        self.global_model_state = copy.deepcopy(self.global_model.state_dict())
        
        self.clients = {}
        self.client_privacy_budgets = {}
        self.client_updates = {}
        self.client_metrics = {}
        
        self.current_round = 0
        self.is_running = False
        self._lock = threading.Lock()
        
        self.round_metrics = []
        self.aggregation_history = []

    def _init_global_model(self) -> torch.nn.Module:
        teacher_config = self.model_config.get('teacher', {})
        use_student = self.config.get('knowledge_distillation', {}).get('enabled', False)
        
        if use_student:
            student_config = self.model_config.get('student', {})
            model = StudentModel(
                vocab_size=student_config.get('vocab_size', 10000),
                embedding_dim=student_config.get('embedding_dim', 64),
                hidden_size=student_config.get('hidden_size', 64),
                num_layers=student_config.get('num_layers', 1),
                num_classes=student_config.get('num_classes', 3),
                dropout=student_config.get('dropout', 0.1)
            )
        else:
            model = TeacherModel(
                vocab_size=teacher_config.get('vocab_size', 10000),
                embedding_dim=teacher_config.get('embedding_dim', 128),
                hidden_size=teacher_config.get('hidden_size', 256),
                num_layers=teacher_config.get('num_layers', 2),
                num_classes=teacher_config.get('num_classes', 3),
                dropout=teacher_config.get('dropout', 0.2)
            )
        
        return model

    def register_client(self, client_id: str, client_info: Dict[str, Any]) -> bool:
        with self._lock:
            if client_id in self.clients:
                return False
            
            self.clients[client_id] = {
                'info': client_info,
                'registered_at': datetime.now().isoformat(),
                'last_update': None
            }
            
            initial_epsilon = self.config.get('differential_privacy', {}).get('epsilon', 1.0)
            self.client_privacy_budgets[client_id] = {
                'epsilon': initial_epsilon,
                'delta': 1e-5,
                'used_epsilon': 0.0,
                'history': []
            }
            
            print(f"Client {client_id} registered successfully")
            return True

    def unregister_client(self, client_id: str) -> bool:
        with self._lock:
            if client_id in self.clients:
                del self.clients[client_id]
                if client_id in self.client_privacy_budgets:
                    del self.client_privacy_budgets[client_id]
                if client_id in self.client_updates:
                    del self.client_updates[client_id]
                if client_id in self.client_metrics:
                    del self.client_metrics[client_id]
                print(f"Client {client_id} unregistered successfully")
                return True
            return False

    def get_global_model_state(self) -> Dict[str, torch.Tensor]:
        with self._lock:
            return copy.deepcopy(self.global_model_state)

    def get_current_round(self) -> int:
        return self.current_round

    def can_start_round(self) -> bool:
        return len(self.clients) >= self.min_clients

    def get_ready_clients(self) -> List[str]:
        return list(self.clients.keys())

    def receive_client_update(self, client_id: str, 
                               model_update: Dict[str, torch.Tensor],
                               metrics: Dict[str, Any],
                               privacy_consumption: Optional[Dict[str, float]] = None) -> bool:
        with self._lock:
            if client_id not in self.clients:
                print(f"Warning: Received update from unregistered client {client_id}")
                return False
            
            self.client_updates[client_id] = model_update
            self.client_metrics[client_id] = metrics
            self.clients[client_id]['last_update'] = datetime.now().isoformat()
            
            if privacy_consumption and client_id in self.client_privacy_budgets:
                used_epsilon = privacy_consumption.get('epsilon', 0.0)
                self.client_privacy_budgets[client_id]['used_epsilon'] += used_epsilon
                self.client_privacy_budgets[client_id]['history'].append({
                    'round': self.current_round,
                    'epsilon_used': used_epsilon,
                    'timestamp': datetime.now().isoformat()
                })
            
            print(f"Received update from client {client_id}")
            return True

    def aggregate_updates(self) -> bool:
        with self._lock:
            ready_clients = [cid for cid in self.clients if cid in self.client_updates]
            
            if len(ready_clients) < self.min_clients:
                print(f"Not enough clients for aggregation: {len(ready_clients)}/{self.min_clients}")
                return False
            
            client_updates_list = []
            client_weights = []
            
            for client_id in ready_clients:
                client_updates_list.append(self.client_updates[client_id])
                
                client_info = self.clients[client_id].get('info', {})
                weight = client_info.get('data_size', 1.0)
                client_weights.append(float(weight))
            
            aggregated_params = self.aggregator.aggregate(
                client_updates_list, 
                client_weights
            )
            
            self.global_model_state = aggregated_params
            self.global_model.load_state_dict(self.global_model_state)
            
            self._record_round_metrics()
            
            self.client_updates = {}
            
            print(f"Round {self.current_round} aggregation completed")
            return True

    def _record_round_metrics(self):
        round_metric = {
            'round': self.current_round,
            'timestamp': datetime.now().isoformat(),
            'num_clients': len(self.clients),
            'num_aggregated': len([cid for cid in self.clients if cid in self.client_metrics]),
            'client_metrics': copy.deepcopy(self.client_metrics),
            'privacy_budgets': copy.deepcopy(self.client_privacy_budgets),
            'aggregation_quality': self.aggregator.get_aggregation_quality()
        }
        
        self.round_metrics.append(round_metric)
        self.current_round += 1

    def get_server_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'current_round': self.current_round,
                'max_rounds': self.max_rounds,
                'is_running': self.is_running,
                'num_clients': len(self.clients),
                'min_clients_required': self.min_clients,
                'aggregation_strategy': self.aggregation_strategy,
                'clients': {cid: info for cid, info in self.clients.items()}
            }

    def get_latest_metrics(self) -> Dict[str, Any]:
        if not self.round_metrics:
            return {'status': 'no_metrics'}
        
        return self.round_metrics[-1]

    def get_all_metrics(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self.round_metrics)

    def get_privacy_budget_summary(self) -> Dict[str, Any]:
        with self._lock:
            summary = {
                'total_clients': len(self.client_privacy_budgets),
                'client_budgets': {},
                'average_used_epsilon': 0.0
            }
            
            total_used = 0.0
            for client_id, budget in self.client_privacy_budgets.items():
                summary['client_budgets'][client_id] = {
                    'initial_epsilon': budget['epsilon'],
                    'used_epsilon': budget['used_epsilon'],
                    'remaining_epsilon': budget['epsilon'] - budget['used_epsilon'],
                    'num_updates': len(budget['history'])
                }
                total_used += budget['used_epsilon']
            
            if self.client_privacy_budgets:
                summary['average_used_epsilon'] = total_used / len(self.client_privacy_budgets)
            
            return summary

    def reset(self):
        with self._lock:
            self.global_model = self._init_global_model()
            self.global_model_state = copy.deepcopy(self.global_model.state_dict())
            self.clients = {}
            self.client_privacy_budgets = {}
            self.client_updates = {}
            self.client_metrics = {}
            self.current_round = 0
            self.round_metrics = []
            self.aggregator.reset()

    def start(self):
        self.is_running = True
        print(f"Federated Server started on {self.host}:{self.port}")

    def stop(self):
        self.is_running = False
        print("Federated Server stopped")
