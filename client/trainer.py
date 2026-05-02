import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Any, Optional, Tuple
import copy
import numpy as np

from .differential_privacy import DifferentialPrivacyEngine
from .knowledge_distillation import KnowledgeDistiller
from common.models import TeacherModel, StudentModel


class FederatedClientTrainer:
    def __init__(self, 
                 client_id: str, 
                 config: Dict[str, Any],
                 device: Optional[torch.device] = None):
        self.client_id = client_id
        self.config = config
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model_config = config.get('model', {})
        self.training_config = config.get('training', {})
        self.dp_config = config.get('differential_privacy', {})
        self.kd_config = config.get('knowledge_distillation', {})
        
        self.local_epochs = self.training_config.get('local_epochs', 5)
        self.batch_size = self.training_config.get('batch_size', 32)
        self.learning_rate = self.training_config.get('learning_rate', 0.001)
        
        self.dp_engine = DifferentialPrivacyEngine(config)
        self.kd_engine = KnowledgeDistiller(config)
        
        self.teacher_model = None
        self.student_model = None
        self.use_kd = self.kd_config.get('enabled', False)
        
        self.training_history = []
        self.privacy_consumption = []
        
        self.data_size = 0
        self.vocab = None

    def init_models(self, vocab_size: int = 10000, num_classes: int = 3):
        teacher_config = self.model_config.get('teacher', {})
        student_config = self.model_config.get('student', {})
        
        self.teacher_model = TeacherModel(
            vocab_size=vocab_size,
            embedding_dim=teacher_config.get('embedding_dim', 128),
            hidden_size=teacher_config.get('hidden_size', 256),
            num_layers=teacher_config.get('num_layers', 2),
            num_classes=num_classes,
            dropout=teacher_config.get('dropout', 0.2)
        ).to(self.device)
        
        if self.use_kd:
            self.student_model = StudentModel(
                vocab_size=vocab_size,
                embedding_dim=student_config.get('embedding_dim', 64),
                hidden_size=student_config.get('hidden_size', 64),
                num_layers=student_config.get('num_layers', 1),
                num_classes=num_classes,
                dropout=student_config.get('dropout', 0.1)
            ).to(self.device)
        else:
            self.student_model = None

    def load_global_model(self, global_model_state: Dict[str, torch.Tensor]):
        if self.teacher_model is None:
            self._init_from_state(global_model_state)
        else:
            self.teacher_model.load_state_dict(global_model_state)
        
        if self.use_kd and self.student_model is None:
            self._init_student_from_teacher()

    def _init_from_state(self, model_state: Dict[str, torch.Tensor]):
        vocab_size = 10000
        num_classes = 3
        
        for key, value in model_state.items():
            if 'embedding' in key and 'weight' in key:
                vocab_size = value.shape[0]
            elif 'fc' in key and 'weight' in key and len(value.shape) == 2:
                num_classes = value.shape[0]
        
        self.init_models(vocab_size, num_classes)
        self.teacher_model.load_state_dict(model_state)

    def _init_student_from_teacher(self):
        if self.teacher_model is None:
            return
        
        teacher_state = self.teacher_model.state_dict()
        
        vocab_size = 10000
        num_classes = 3
        for key, value in teacher_state.items():
            if 'embedding' in key and 'weight' in key:
                vocab_size = value.shape[0]
            elif 'fc' in key and 'weight' in key and len(value.shape) == 2:
                num_classes = value.shape[0]
        
        student_config = self.model_config.get('student', {})
        self.student_model = StudentModel(
            vocab_size=vocab_size,
            embedding_dim=student_config.get('embedding_dim', 64),
            hidden_size=student_config.get('hidden_size', 64),
            num_layers=student_config.get('num_layers', 1),
            num_classes=num_classes,
            dropout=student_config.get('dropout', 0.1)
        ).to(self.device)

    def set_local_data(self, dataloader: DataLoader, vocab: Optional[Dict] = None):
        self.dataloader = dataloader
        if vocab is not None:
            self.vocab = vocab
        
        self.data_size = len(dataloader.dataset) if hasattr(dataloader.dataset, '__len__') else 0

    def train_local(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, float]]:
        if self.teacher_model is None:
            raise ValueError("Model not initialized. Call init_models or load_global_model first.")
        
        if not hasattr(self, 'dataloader'):
            raise ValueError("Local data not set. Call set_local_data first.")
        
        if self.use_kd:
            return self._train_with_kd()
        else:
            return self._train_standard()

    def _train_standard(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, float]]:
        self.teacher_model.train()
        optimizer = optim.Adam(self.teacher_model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        total_epsilon_used = 0.0
        epoch_losses = []
        epoch_accuracies = []
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0
            num_batches = 0
            
            for batch_data in self.dataloader:
                input_ids = batch_data['input_ids'].to(self.device)
                labels = batch_data['label'].to(self.device)
                batch_size = input_ids.size(0)
                
                optimizer.zero_grad()
                
                self.dp_engine.before_backward(self.teacher_model, batch_size)
                
                logits = self.teacher_model(input_ids)
                loss = criterion(logits, labels)
                
                loss.backward()
                
                epsilon_consumed = self.dp_engine.after_backward(self.teacher_model)
                total_epsilon_used += epsilon_consumed
                
                optimizer.step()
                
                epoch_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                epoch_correct += (preds == labels).sum().item()
                epoch_total += labels.size(0)
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            accuracy = epoch_correct / epoch_total if epoch_total > 0 else 0.0
            
            epoch_losses.append(avg_loss)
            epoch_accuracies.append(accuracy)
            
            print(f"Client {self.client_id} - Epoch {epoch + 1}/{self.local_epochs}: "
                  f"Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        model_update = copy.deepcopy(self.teacher_model.state_dict())
        
        model_update, extra_epsilon = self.dp_engine.privatize_model_update(model_update)
        total_epsilon_used += extra_epsilon
        
        metrics = {
            'losses': epoch_losses,
            'accuracies': epoch_accuracies,
            'final_loss': epoch_losses[-1] if epoch_losses else 0.0,
            'final_accuracy': epoch_accuracies[-1] if epoch_accuracies else 0.0,
            'data_size': self.data_size
        }
        
        privacy_consumption = {
            'epsilon': total_epsilon_used,
            'delta': self.dp_engine.delta
        }
        
        self.training_history.append(metrics)
        self.privacy_consumption.append(privacy_consumption)
        
        return model_update, metrics, privacy_consumption

    def _train_with_kd(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, float]]:
        if self.student_model is None:
            self._init_student_from_teacher()
        
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        self.student_model.train()
        optimizer = optim.Adam(self.student_model.parameters(), lr=self.learning_rate)
        
        total_epsilon_used = 0.0
        epoch_losses = []
        epoch_accuracies = []
        epoch_kl_divs = []
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            epoch_kl_div = 0.0
            num_batches = 0
            
            for batch_data in self.dataloader:
                input_ids = batch_data['input_ids'].to(self.device)
                labels = batch_data['label'].to(self.device)
                batch_size = input_ids.size(0)
                
                optimizer.zero_grad()
                
                self.dp_engine.before_backward(self.student_model, batch_size)
                
                student_logits = self.student_model(input_ids)
                with torch.no_grad():
                    teacher_logits = self.teacher_model(input_ids)
                
                loss = self.kd_engine.distillation_loss(student_logits, teacher_logits, labels)
                
                loss.backward()
                
                epsilon_consumed = self.dp_engine.after_backward(self.student_model)
                total_epsilon_used += epsilon_consumed
                
                optimizer.step()
                
                with torch.no_grad():
                    student_preds = torch.argmax(student_logits, dim=1)
                    accuracy = (student_preds == labels).float().mean().item()
                    
                    soft_student = torch.softmax(student_logits / self.kd_engine.temperature, dim=1)
                    soft_teacher = torch.softmax(teacher_logits / self.kd_engine.temperature, dim=1)
                    kl_div = torch.nn.functional.kl_div(
                        torch.log(soft_student + 1e-10),
                        soft_teacher,
                        reduction='batchmean'
                    ).item()
                
                epoch_loss += loss.item()
                epoch_accuracy += accuracy
                epoch_kl_div += kl_div
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            avg_accuracy = epoch_accuracy / num_batches if num_batches > 0 else 0.0
            avg_kl_div = epoch_kl_div / num_batches if num_batches > 0 else 0.0
            
            epoch_losses.append(avg_loss)
            epoch_accuracies.append(avg_accuracy)
            epoch_kl_divs.append(avg_kl_div)
            
            print(f"Client {self.client_id} (KD) - Epoch {epoch + 1}/{self.local_epochs}: "
                  f"Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}, KL Div: {avg_kl_div:.4f}")
        
        model_update = copy.deepcopy(self.student_model.state_dict())
        
        model_update, extra_epsilon = self.dp_engine.privatize_model_update(model_update)
        total_epsilon_used += extra_epsilon
        
        metrics = {
            'losses': epoch_losses,
            'accuracies': epoch_accuracies,
            'kl_divergences': epoch_kl_divs,
            'final_loss': epoch_losses[-1] if epoch_losses else 0.0,
            'final_accuracy': epoch_accuracies[-1] if epoch_accuracies else 0.0,
            'data_size': self.data_size,
            'using_knowledge_distillation': True
        }
        
        privacy_consumption = {
            'epsilon': total_epsilon_used,
            'delta': self.dp_engine.delta
        }
        
        self.training_history.append(metrics)
        self.privacy_consumption.append(privacy_consumption)
        
        return model_update, metrics, privacy_consumption

    def get_client_info(self) -> Dict[str, Any]:
        info = {
            'client_id': self.client_id,
            'device': str(self.device),
            'data_size': self.data_size,
            'using_differential_privacy': self.dp_engine.enabled,
            'using_knowledge_distillation': self.use_kd,
        }
        
        if self.dp_engine.enabled:
            info['privacy_status'] = self.dp_engine.get_privacy_status()
        
        return info

    def get_training_summary(self) -> Dict[str, Any]:
        return {
            'client_id': self.client_id,
            'training_history': self.training_history,
            'privacy_consumption': self.privacy_consumption,
            'privacy_summary': self.dp_engine.get_privacy_status() if self.dp_engine.enabled else None
        }

    def can_continue(self) -> bool:
        return self.dp_engine.can_continue_training()

    def reset(self):
        self.training_history = []
        self.privacy_consumption = []
        self.dp_engine.reset()
        self.kd_engine.reset()
