import torch
import copy
import threading
from typing import Dict, List, Any, Optional
from datetime import datetime
import numpy as np
import logging

from .aggregator import FederatedAggregator
from common.models import TeacherModel, StudentModel
from common.utils import setup_logger, validate_model_state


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
        
        self.logger = setup_logger("federated_server")
        self.aggregator = FederatedAggregator(strategy=self.aggregation_strategy, logger=self.logger)
        
        self.global_model = self._init_global_model()
        self.global_model_state = copy.deepcopy(self.global_model.state_dict())
        
        self.clients: Dict[str, Dict] = {}
        self.client_privacy_budgets: Dict[str, Dict] = {}
        self.client_updates: Dict[str, Dict] = {}
        self.client_metrics: Dict[str, Dict] = {}
        self.client_resource_stats: Dict[str, Dict] = {}
        
        self.current_round = 0
        self.is_running = False
        self._lock = threading.RLock()
        
        self.round_metrics: List[Dict] = []
        self.aggregation_history: List[Dict] = []
        
        self.student_models: Dict[str, Dict] = {}
        
        self.logger.info("=" * 60)
        self.logger.info("Federated Server Initialized")
        self.logger.info(f"  - Host: {self.host}")
        self.logger.info(f"  - Port: {self.port}")
        self.logger.info(f"  - Min Clients: {self.min_clients}")
        self.logger.info(f"  - Aggregation Strategy: {self.aggregation_strategy}")
        self.logger.info("=" * 60)

    def _init_global_model(self) -> torch.nn.Module:
        teacher_config = self.model_config.get('teacher', {})
        
        self.logger.info("Initializing global model (TeacherModel)...")
        
        model = TeacherModel(
            vocab_size=teacher_config.get('vocab_size', 10000),
            embedding_dim=teacher_config.get('embedding_dim', 128),
            hidden_size=teacher_config.get('hidden_size', 256),
            num_layers=teacher_config.get('num_layers', 2),
            num_classes=teacher_config.get('num_classes', 3),
            dropout=teacher_config.get('dropout', 0.2)
        )
        
        self.logger.info(f"Global model initialized: {type(model).__name__}")
        return model

    def register_client(self, client_id: str, client_info: Dict[str, Any]) -> bool:
        with self._lock:
            if client_id in self.clients:
                self.logger.warning(f"Client {client_id} is already registered")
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
            
            self.logger.info(f"Client registered: {client_id}")
            self.logger.debug(f"Client info: {client_info}")
            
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
                if client_id in self.client_resource_stats:
                    del self.client_resource_stats[client_id]
                if client_id in self.student_models:
                    del self.student_models[client_id]
                
                self.logger.info(f"Client unregistered: {client_id}")
                return True
            
            self.logger.warning(f"Attempt to unregister unknown client: {client_id}")
            return False

    def get_global_model_state(self) -> Dict[str, torch.Tensor]:
        with self._lock:
            state = copy.deepcopy(self.global_model_state)
            self.logger.debug(f"Global model state requested: {len(state)} parameters")
            return state

    def get_current_round(self) -> int:
        return self.current_round

    def can_start_round(self) -> bool:
        return len(self.clients) >= self.min_clients

    def get_ready_clients(self) -> List[str]:
        return list(self.clients.keys())

    def _extract_teacher_update(self, model_updates: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
        if 'teacher_update' in model_updates:
            teacher_update = model_updates['teacher_update']
            if validate_model_state(teacher_update):
                return teacher_update
            else:
                self.logger.warning("Invalid teacher_update format")
        
        if 'model_update' in model_updates:
            model_update = model_updates['model_update']
            if isinstance(model_update, dict) and validate_model_state(model_update):
                return model_update
        
        self.logger.error("Could not extract valid teacher model update from client data")
        return None

    def receive_client_update(self, 
                               client_id: str,
                               model_updates: Dict[str, Any],
                               metrics: Dict[str, Any],
                               privacy_consumption: Optional[Dict[str, float]] = None,
                               resource_stats: Optional[Dict[str, Any]] = None) -> bool:
        with self._lock:
            if client_id not in self.clients:
                self.logger.warning(f"Received update from unregistered client: {client_id}")
                return False
            
            teacher_update = self._extract_teacher_update(model_updates)
            if teacher_update is None:
                self.logger.error(f"Failed to extract valid model update from client {client_id}")
                return False
            
            self.client_updates[client_id] = teacher_update
            
            if 'student_update' in model_updates:
                self.student_models[client_id] = {
                    'update': model_updates['student_update'],
                    'update_type': model_updates.get('update_type', 'unknown'),
                    'round': self.current_round,
                    'timestamp': datetime.now().isoformat()
                }
                self.logger.info(f"Student model update received from {client_id}")
            
            self.client_metrics[client_id] = metrics
            self.clients[client_id]['last_update'] = datetime.now().isoformat()
            
            if resource_stats:
                self.client_resource_stats[client_id] = resource_stats
                self.logger.debug(f"Resource stats from {client_id}: {resource_stats}")
            
            if privacy_consumption and client_id in self.client_privacy_budgets:
                used_epsilon = privacy_consumption.get('epsilon', 0.0)
                self.client_privacy_budgets[client_id]['used_epsilon'] += used_epsilon
                self.client_privacy_budgets[client_id]['history'].append({
                    'round': self.current_round,
                    'epsilon_used': used_epsilon,
                    'timestamp': datetime.now().isoformat()
                })
                
                remaining = (self.client_privacy_budgets[client_id]['epsilon'] - 
                           self.client_privacy_budgets[client_id]['used_epsilon'])
                self.logger.info(f"Privacy budget for {client_id}: used={used_epsilon:.6f}, remaining={remaining:.6f}")
            
            self.logger.info(f"Update received from client {client_id}")
            self.logger.debug(f"Metrics from {client_id}: accuracy={metrics.get('final_accuracy'):.4f}, "
                            f"loss={metrics.get('final_loss'):.4f}")
            
            return True

    def aggregate_updates(self) -> bool:
        with self._lock:
            ready_clients = [cid for cid in self.clients if cid in self.client_updates]
            
            self.logger.info(f"Starting aggregation: {len(ready_clients)} clients ready, "
                           f"need {self.min_clients}")
            
            if len(ready_clients) < self.min_clients:
                self.logger.warning(f"Not enough clients for aggregation: {len(ready_clients)}/{self.min_clients}")
                return False
            
            client_updates_list = []
            client_weights = []
            
            for client_id in ready_clients:
                client_updates_list.append(self.client_updates[client_id])
                
                client_info = self.clients[client_id].get('info', {})
                weight = client_info.get('data_size', 1.0)
                client_weights.append(float(weight))
                
                self.logger.debug(f"Client {client_id}: weight={weight}")
            
            self.logger.info(f"Aggregating {len(client_updates_list)} updates with strategy: {self.aggregation_strategy}")
            
            try:
                aggregated_params = self.aggregator.aggregate(
                    client_updates_list, 
                    client_weights
                )
                
                self.global_model_state = aggregated_params
                self.global_model.load_state_dict(self.global_model_state)
                
                self._record_round_metrics()
                
                self.client_updates = {}
                
                self.logger.info(f"Round {self.current_round} aggregation completed successfully")
                
                return True
                
            except Exception as e:
                self.logger.error(f"Aggregation failed: {e}", exc_info=True)
                return False

    def _record_round_metrics(self):
        round_metric = {
            'round': self.current_round,
            'timestamp': datetime.now().isoformat(),
            'num_clients': len(self.clients),
            'num_aggregated': len([cid for cid in self.clients if cid in self.client_metrics]),
            'client_metrics': copy.deepcopy(self.client_metrics),
            'client_resource_stats': copy.deepcopy(self.client_resource_stats),
            'privacy_budgets': copy.deepcopy(self.client_privacy_budgets),
            'aggregation_quality': self.aggregator.get_aggregation_quality(),
            'student_models_available': len(self.student_models)
        }
        
        self.round_metrics.append(round_metric)
        self.current_round += 1
        
        self.logger.info(f"Round metrics recorded: round={round_metric['round']}, "
                        f"clients={round_metric['num_clients']}, "
                        f"aggregated={round_metric['num_aggregated']}")

    def get_server_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'current_round': self.current_round,
                'max_rounds': self.max_rounds,
                'is_running': self.is_running,
                'num_clients': len(self.clients),
                'min_clients_required': self.min_clients,
                'aggregation_strategy': self.aggregation_strategy,
                'clients': {cid: info for cid, info in self.clients.items()},
                'num_student_models': len(self.student_models)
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
                remaining = budget['epsilon'] - budget['used_epsilon']
                summary['client_budgets'][client_id] = {
                    'initial_epsilon': budget['epsilon'],
                    'used_epsilon': budget['used_epsilon'],
                    'remaining_epsilon': remaining,
                    'num_updates': len(budget['history']),
                    'budget_exhausted': remaining <= 0.1
                }
                total_used += budget['used_epsilon']
            
            if self.client_privacy_budgets:
                summary['average_used_epsilon'] = total_used / len(self.client_privacy_budgets)
            
            return summary

    def get_student_models(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.student_models)

    def reset(self):
        with self._lock:
            self.logger.info("Resetting server state...")
            
            self.global_model = self._init_global_model()
            self.global_model_state = copy.deepcopy(self.global_model.state_dict())
            
            self.clients = {}
            self.client_privacy_budgets = {}
            self.client_updates = {}
            self.client_metrics = {}
            self.client_resource_stats = {}
            self.student_models = {}
            
            self.current_round = 0
            self.round_metrics = []
            self.aggregator.reset()
            
            self.logger.info("Server reset complete")

    def start(self):
        self.is_running = True
        self.logger.info(f"Federated Server started on {self.host}:{self.port}")

    def stop(self):
        self.is_running = False
        self.logger.info("Federated Server stopped")
