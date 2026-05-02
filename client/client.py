import torch
import requests
import json
import copy
import time
from typing import Dict, List, Any, Optional
from torch.utils.data import DataLoader
import uuid

from .trainer import FederatedClientTrainer
from common.models import TeacherModel, StudentModel


class FederatedClient:
    def __init__(self, 
                 client_id: Optional[str] = None,
                 config: Dict[str, Any] = None,
                 server_url: str = "http://127.0.0.1:5000"):
        self.client_id = client_id if client_id else str(uuid.uuid4())
        self.config = config
        self.server_url = server_url
        
        self.trainer = FederatedClientTrainer(self.client_id, config)
        self.is_registered = False
        self.current_round = 0
        
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})

    def register(self, client_info: Optional[Dict[str, Any]] = None) -> bool:
        if self.is_registered:
            print(f"Client {self.client_id} is already registered")
            return True
        
        info = client_info if client_info else {}
        info.update(self.trainer.get_client_info())
        info['client_id'] = self.client_id
        
        try:
            response = self.session.post(
                f"{self.server_url}/api/register",
                json=info
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    self.is_registered = True
                    print(f"Client {self.client_id} registered successfully")
                    return True
                else:
                    print(f"Registration failed: {result.get('message')}")
            else:
                print(f"Registration request failed with status: {response.status_code}")
        except Exception as e:
            print(f"Registration error: {e}")
        
        return False

    def unregister(self) -> bool:
        if not self.is_registered:
            return True
        
        try:
            response = self.session.post(
                f"{self.server_url}/api/unregister",
                json={'client_id': self.client_id}
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get('success'):
                    self.is_registered = False
                    print(f"Client {self.client_id} unregistered successfully")
                    return True
        except Exception as e:
            print(f"Unregistration error: {e}")
        
        return False

    def get_global_model(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self.is_registered:
            print("Client not registered. Please register first.")
            return None
        
        try:
            response = self.session.get(
                f"{self.server_url}/api/global_model",
                params={'client_id': self.client_id}
            )
            
            if response.status_code == 200:
                result = response.json()
                
                if result.get('success') and 'model_state' in result:
                    model_state = {}
                    for key, value in result['model_state'].items():
                        model_state[key] = torch.tensor(value)
                    
                    print(f"Received global model from server")
                    return model_state
                else:
                    print(f"Failed to get global model: {result.get('message')}")
            else:
                print(f"Get global model request failed with status: {response.status_code}")
        except Exception as e:
            print(f"Get global model error: {e}")
        
        return None

    def get_server_status(self) -> Optional[Dict[str, Any]]:
        try:
            response = self.session.get(f"{self.server_url}/api/status")
            
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            print(f"Get server status error: {e}")
        
        return None

    def wait_for_round(self, poll_interval: int = 2, timeout: int = 60) -> Optional[int]:
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            status = self.get_server_status()
            
            if status:
                server_round = status.get('current_round', 0)
                
                if server_round > self.current_round:
                    print(f"New round {server_round} started")
                    return server_round
                
                if status.get('is_running'):
                    time.sleep(poll_interval)
                else:
                    print("Server is not running")
                    return None
            else:
                print("Failed to get server status")
                time.sleep(poll_interval)
        
        print(f"Timeout waiting for new round")
        return None

    def participate_in_round(self, 
                              dataloader: DataLoader,
                              vocab: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        if not self.is_registered:
            print("Client not registered. Please register first.")
            return None
        
        global_model_state = self.get_global_model()
        if global_model_state is None:
            print("Failed to get global model")
            return None
        
        self.trainer.load_global_model(global_model_state)
        self.trainer.set_local_data(dataloader, vocab)
        
        print(f"Client {self.client_id} starting local training...")
        model_update, metrics, privacy_consumption = self.trainer.train_local()
        
        print(f"Client {self.client_id} local training completed. Uploading update...")
        result = self.upload_update(model_update, metrics, privacy_consumption)
        
        if result and result.get('success'):
            self.current_round += 1
            print(f"Client {self.client_id} update uploaded successfully")
        
        return result

    def upload_update(self, 
                      model_update: Dict[str, torch.Tensor],
                      metrics: Dict[str, Any],
                      privacy_consumption: Dict[str, float]) -> Optional[Dict[str, Any]]:
        if not self.is_registered:
            print("Client not registered. Please register first.")
            return None
        
        serializable_update = {}
        for key, value in model_update.items():
            serializable_update[key] = value.cpu().numpy().tolist()
        
        payload = {
            'client_id': self.client_id,
            'model_update': serializable_update,
            'metrics': metrics,
            'privacy_consumption': privacy_consumption,
            'round': self.current_round
        }
        
        try:
            response = self.session.post(
                f"{self.server_url}/api/upload_update",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"Upload update failed with status: {response.status_code}")
        except Exception as e:
            print(f"Upload update error: {e}")
        
        return None

    def get_training_summary(self) -> Dict[str, Any]:
        return self.trainer.get_training_summary()

    def get_client_info(self) -> Dict[str, Any]:
        info = self.trainer.get_client_info()
        info['client_id'] = self.client_id
        info['is_registered'] = self.is_registered
        info['current_round'] = self.current_round
        info['server_url'] = self.server_url
        return info

    def run_continuous(self, 
                        dataloader: DataLoader,
                        vocab: Optional[Dict] = None,
                        max_rounds: int = 10,
                        poll_interval: int = 2):
        if not self.is_registered:
            print("Client not registered. Please register first.")
            return
        
        print(f"Client {self.client_id} starting continuous participation...")
        
        for round_num in range(max_rounds):
            print(f"\n{'='*50}")
            print(f"Waiting for round {round_num + 1}...")
            
            result = self.participate_in_round(dataloader, vocab)
            
            if result is None:
                print(f"Failed to participate in round {round_num + 1}")
                break
            
            if not self.trainer.can_continue():
                print(f"Privacy budget exhausted. Stopping client.")
                break
            
            if round_num < max_rounds - 1:
                print(f"Waiting {poll_interval} seconds before next round...")
                time.sleep(poll_interval)
        
        print(f"\nClient {self.client_id} finished participation")
        print(f"Training Summary: {self.get_training_summary()}")

    def close(self):
        if self.is_registered:
            self.unregister()
        self.session.close()
