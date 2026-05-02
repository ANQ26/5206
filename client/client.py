import torch
import requests
import json
import copy
import time
from typing import Dict, List, Any, Optional
from torch.utils.data import DataLoader
import uuid
import threading

from .trainer import FederatedClientTrainer
from common.models import TeacherModel, StudentModel
from common.utils import setup_logger, ResourceMonitor, ExceptionHandler


class FederatedClient:
    def __init__(self, 
                 client_id: Optional[str] = None,
                 config: Dict[str, Any] = None,
                 server_url: str = "http://127.0.0.1:5000",
                 enable_checkpoint: bool = True):
        self.client_id = client_id if client_id else str(uuid.uuid4())
        self.config = config
        self.server_url = server_url
        
        self.logger = setup_logger(f"client_{self.client_id}")
        self.exception_handler = ExceptionHandler(self.logger)
        self.resource_monitor = ResourceMonitor()
        
        self.trainer = FederatedClientTrainer(
            self.client_id, 
            config, 
            enable_checkpoint=enable_checkpoint
        )
        
        self.is_registered = False
        self.current_round = 0
        self._lock = threading.RLock()
        
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        
        self.logger.info(f"FederatedClient initialized: {self.client_id}")
        self.logger.info(f"Server URL: {self.server_url}")

    def register(self, client_info: Optional[Dict[str, Any]] = None) -> bool:
        with self._lock:
            if self.is_registered:
                self.logger.warning(f"Client {self.client_id} is already registered")
                return True
            
            info = client_info if client_info else {}
            info.update(self.trainer.get_client_info())
            info['client_id'] = self.client_id
            info['resource_stats'] = self.resource_monitor.get_full_stats()
            
            try:
                self.logger.info(f"Registering client {self.client_id} to {self.server_url}")
                
                response = self.session.post(
                    f"{self.server_url}/api/register",
                    json=info,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if result.get('success'):
                        self.is_registered = True
                        self.logger.info(f"Client {self.client_id} registered successfully")
                        return True
                    else:
                        self.logger.warning(f"Registration failed: {result.get('message')}")
                else:
                    self.logger.error(f"Registration request failed with status: {response.status_code}")
                    
            except requests.exceptions.ConnectionError as e:
                self.logger.error(f"Connection error during registration: {e}")
            except requests.exceptions.Timeout as e:
                self.logger.error(f"Timeout during registration: {e}")
            except Exception as e:
                self.logger.error(f"Registration error: {e}", exc_info=True)
            
            return False

    def unregister(self) -> bool:
        with self._lock:
            if not self.is_registered:
                return True
            
            try:
                self.logger.info(f"Unregistering client {self.client_id}")
                
                response = self.session.post(
                    f"{self.server_url}/api/unregister",
                    json={'client_id': self.client_id},
                    timeout=10
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if result.get('success'):
                        self.is_registered = False
                        self.logger.info(f"Client {self.client_id} unregistered successfully")
                        return True
                    
            except Exception as e:
                self.logger.error(f"Unregistration error: {e}")
            
            self.is_registered = False
            return False

    def get_global_model(self) -> Optional[Dict[str, torch.Tensor]]:
        with self._lock:
            if not self.is_registered:
                self.logger.error("Client not registered. Please register first.")
                return None
            
            try:
                self.logger.info("Requesting global model from server...")
                
                response = self.session.get(
                    f"{self.server_url}/api/global_model",
                    params={'client_id': self.client_id},
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    if result.get('success') and 'model_state' in result:
                        model_state = {}
                        for key, value in result['model_state'].items():
                            model_state[key] = torch.tensor(value)
                        
                        self.logger.info(f"Received global model: {len(model_state)} parameters")
                        return model_state
                    else:
                        self.logger.warning(f"Failed to get global model: {result.get('message')}")
                else:
                    self.logger.error(f"Get global model request failed with status: {response.status_code}")
                    
            except requests.exceptions.ConnectionError as e:
                self.logger.error(f"Connection error getting global model: {e}")
            except requests.exceptions.Timeout as e:
                self.logger.error(f"Timeout getting global model: {e}")
            except Exception as e:
                self.logger.error(f"Get global model error: {e}", exc_info=True)
            
            return None

    def get_server_status(self) -> Optional[Dict[str, Any]]:
        try:
            response = self.session.get(
                f"{self.server_url}/api/status",
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            self.logger.debug(f"Get server status error: {e}")
        
        return None

    def wait_for_round(self, poll_interval: int = 2, timeout: int = 60) -> Optional[int]:
        self.logger.info(f"Waiting for new round (timeout={timeout}s, interval={poll_interval}s)")
        
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                status = self.get_server_status()
                
                if status:
                    server_round = status.get('current_round', 0)
                    
                    if server_round > self.current_round:
                        self.logger.info(f"New round detected: {server_round} (current: {self.current_round})")
                        return server_round
                    
                    if not status.get('is_running', True):
                        self.logger.warning("Server is not running")
                        return None
                        
            except Exception as e:
                self.logger.warning(f"Error while waiting for round: {e}")
            
            time.sleep(poll_interval)
        
        self.logger.warning(f"Timeout waiting for new round after {timeout} seconds")
        return None

    def _serialize_model_update(self, model_updates: Dict[str, Any]) -> Dict[str, Any]:
        serializable = {}
        
        for key, value in model_updates.items():
            if isinstance(value, dict):
                serializable[key] = self._serialize_tensor_dict(value)
            else:
                serializable[key] = value
        
        return serializable

    def _serialize_tensor_dict(self, tensor_dict: Dict[str, torch.Tensor]) -> Dict[str, List]:
        serializable = {}
        for key, value in tensor_dict.items():
            if isinstance(value, torch.Tensor):
                serializable[key] = value.cpu().numpy().tolist()
            else:
                serializable[key] = value
        return serializable

    def participate_in_round(self, 
                              dataloader: DataLoader,
                              vocab: Optional[Dict] = None,
                              load_checkpoint: bool = False) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self.is_registered:
                self.logger.error("Client not registered. Please register first.")
                return None
            
            try:
                self.logger.info(f"=== Round {self.current_round + 1} Started ===")
                
                resource_before = self.resource_monitor.get_full_stats()
                self.logger.info(f"Resource stats before round: {resource_before}")
                
                if load_checkpoint:
                    loaded = self.trainer.load_from_checkpoint()
                    if loaded:
                        self.logger.info("Loaded state from checkpoint")
                
                global_model_state = self.get_global_model()
                if global_model_state is None:
                    self.logger.error("Failed to get global model, cannot participate in round")
                    return None
                
                self.trainer.load_global_model(global_model_state)
                self.trainer.set_local_data(dataloader, vocab)
                
                self.logger.info(f"Starting local training...")
                model_updates, metrics, privacy_consumption = self.trainer.train_local()
                
                self.logger.info(f"Local training completed. Uploading update...")
                
                result = self.upload_update(model_updates, metrics, privacy_consumption)
                
                resource_after = self.resource_monitor.get_full_stats()
                self.logger.info(f"Resource stats after round: {resource_after}")
                
                if result and result.get('success'):
                    self.current_round += 1
                    self.logger.info(f"=== Round {self.current_round} Completed Successfully ===")
                    self.logger.info(f"  - Final Accuracy: {metrics.get('final_accuracy', 0):.4f}")
                    self.logger.info(f"  - Final Loss: {metrics.get('final_loss', 0):.4f}")
                    self.logger.info(f"  - Privacy ε Used: {privacy_consumption.get('epsilon', 0):.6f}")
                else:
                    self.logger.warning(f"Round completed but upload may have failed")
                
                return result
                
            except Exception as e:
                self.logger.error(f"Error during round participation: {e}", exc_info=True)
                return None

    def upload_update(self, 
                      model_updates: Dict[str, Any],
                      metrics: Dict[str, Any],
                      privacy_consumption: Dict[str, float]) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self.is_registered:
                self.logger.error("Client not registered. Please register first.")
                return None
            
            try:
                serializable_updates = self._serialize_model_update(model_updates)
                
                payload = {
                    'client_id': self.client_id,
                    'model_updates': serializable_updates,
                    'metrics': metrics,
                    'privacy_consumption': privacy_consumption,
                    'round': self.current_round,
                    'resource_stats': self.resource_monitor.get_full_stats()
                }
                
                self.logger.debug(f"Uploading update: update_type={model_updates.get('update_type', 'unknown')}")
                
                response = self.session.post(
                    f"{self.server_url}/api/upload_update",
                    json=payload,
                    timeout=120
                )
                
                if response.status_code == 200:
                    result = response.json()
                    self.logger.info(f"Update uploaded successfully: {result.get('message', 'OK')}")
                    return result
                else:
                    self.logger.error(f"Upload update failed with status: {response.status_code}")
                    try:
                        error_detail = response.json()
                        self.logger.error(f"Error detail: {error_detail}")
                    except:
                        pass
                    
            except requests.exceptions.ConnectionError as e:
                self.logger.error(f"Connection error during upload: {e}")
            except requests.exceptions.Timeout as e:
                self.logger.error(f"Timeout during upload: {e}")
            except Exception as e:
                self.logger.error(f"Upload update error: {e}", exc_info=True)
            
            return None

    def get_training_summary(self) -> Dict[str, Any]:
        with self._lock:
            return self.trainer.get_training_summary()

    def get_client_info(self) -> Dict[str, Any]:
        with self._lock:
            info = self.trainer.get_client_info()
            info['client_id'] = self.client_id
            info['is_registered'] = self.is_registered
            info['current_round'] = self.current_round
            info['server_url'] = self.server_url
            info['resource_stats'] = self.resource_monitor.get_full_stats()
            return info

    def run_continuous(self, 
                        dataloader: DataLoader,
                        vocab: Optional[Dict] = None,
                        max_rounds: int = 10,
                        poll_interval: int = 5,
                        wait_for_server: bool = True):
        with self._lock:
            if not self.is_registered:
                self.logger.error("Client not registered. Please register first.")
                return
            
            self.logger.info(f"Starting continuous participation for {max_rounds} rounds")
            
            completed_rounds = 0
            
            for round_num in range(max_rounds):
                try:
                    self.logger.info(f"\n{'='*60}")
                    self.logger.info(f"Preparing for round {round_num + 1}/{max_rounds}")
                    self.logger.info(f"{'='*60}")
                    
                    if wait_for_server:
                        server_round = self.wait_for_round(
                            poll_interval=poll_interval, 
                            timeout=300
                        )
                        
                        if server_round is None:
                            self.logger.warning("No new round available, stopping")
                            break
                    
                    result = self.participate_in_round(dataloader, vocab)
                    
                    if result is None:
                        self.logger.error(f"Round {round_num + 1} failed")
                        
                        if not self.trainer.can_continue():
                            self.logger.warning("Cannot continue (privacy budget exhausted or other issue)")
                            break
                        
                        continue
                    
                    completed_rounds += 1
                    
                    if not self.trainer.can_continue():
                        self.logger.info("Privacy budget exhausted or limit reached. Stopping client.")
                        break
                    
                    if round_num < max_rounds - 1:
                        self.logger.info(f"Waiting {poll_interval} seconds before next round...")
                        time.sleep(poll_interval)
                        
                except KeyboardInterrupt:
                    self.logger.info("Keyboard interrupt detected, stopping...")
                    break
                except Exception as e:
                    self.logger.error(f"Error in continuous mode: {e}", exc_info=True)
                    continue
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Continuous participation complete")
            self.logger.info(f"  - Completed rounds: {completed_rounds}/{max_rounds}")
            self.logger.info(f"{'='*60}")
            
            summary = self.get_training_summary()
            self.logger.info(f"Training Summary: {json.dumps(summary, indent=2, default=str)}")

    def try_load_checkpoint(self, round_num: Optional[int] = None) -> bool:
        with self._lock:
            return self.trainer.load_from_checkpoint(round_num)

    def close(self):
        with self._lock:
            self.logger.info(f"Closing client {self.client_id}")
            
            if self.is_registered:
                self.unregister()
            
            try:
                self.session.close()
            except Exception as e:
                self.logger.warning(f"Error closing session: {e}")
            
            self.logger.info(f"Client {self.client_id} closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
