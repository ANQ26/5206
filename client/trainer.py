import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from typing import Dict, List, Any, Optional, Tuple
import copy
import numpy as np
import threading
from datetime import datetime

from .differential_privacy import DifferentialPrivacyEngine
from .knowledge_distillation import KnowledgeDistiller
from common.models import TeacherModel, StudentModel
from common.utils import (
    setup_logger, ResourceMonitor, CheckpointManager, ExceptionHandler,
    calculate_model_stats, validate_model_state, clone_and_detach
)


class FederatedClientTrainer:
    _instance_lock = threading.Lock()
    
    def __init__(self, 
                 client_id: str, 
                 config: Dict[str, Any],
                 device: Optional[torch.device] = None,
                 enable_checkpoint: bool = True):
        self.client_id = client_id
        self.config = config
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.logger = setup_logger(f"client_{client_id}")
        self.exception_handler = ExceptionHandler(self.logger)
        self.resource_monitor = ResourceMonitor()
        
        self.model_config = config.get('model', {})
        self.training_config = config.get('training', {})
        self.dp_config = config.get('differential_privacy', {})
        self.kd_config = config.get('knowledge_distillation', {})
        
        self.local_epochs = self.training_config.get('local_epochs', 5)
        self.batch_size = self.training_config.get('batch_size', 32)
        self.learning_rate = self.training_config.get('learning_rate', 0.001)
        self.validation_split = self.training_config.get('validation_split', 0.1)
        
        self.dp_engine = DifferentialPrivacyEngine(config)
        self.kd_engine = KnowledgeDistiller(config)
        
        self.teacher_model: Optional[TeacherModel] = None
        self.student_model: Optional[StudentModel] = None
        self.use_kd = self.kd_config.get('enabled', False)
        
        self.global_model_params: Optional[Dict[str, torch.Tensor]] = None
        
        self.training_history: List[Dict] = []
        self.privacy_consumption: List[Dict] = []
        self.validation_history: List[Dict] = []
        
        self.data_size = 0
        self.vocab: Optional[Dict] = None
        self.dataloader: Optional[DataLoader] = None
        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        
        self.current_round = 0
        self._training_lock = threading.RLock()
        
        self.enable_checkpoint = enable_checkpoint
        if enable_checkpoint:
            self.checkpoint_manager = CheckpointManager(client_id=client_id)
        else:
            self.checkpoint_manager = None
        
        self._is_training = False
        
        self.logger.info(f"FederatedClientTrainer initialized: {client_id}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Knowledge Distillation: {'Enabled' if self.use_kd else 'Disabled'}")
        self.logger.info(f"Differential Privacy: {'Enabled' if self.dp_engine.enabled else 'Disabled'}")

    def _infer_model_params_from_state(self, model_state: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        vocab_size = 10000
        num_classes = 3
        
        try:
            for key, value in model_state.items():
                if 'embedding' in key and 'weight' in key:
                    vocab_size = value.shape[0]
                    self.logger.debug(f"Inferred vocab_size: {vocab_size}")
                elif 'fc' in key and 'weight' in key and len(value.shape) == 2:
                    if value.shape[0] < value.shape[1] or value.shape[0] <= 10:
                        num_classes = value.shape[0]
                        self.logger.debug(f"Inferred num_classes: {num_classes}")
        except Exception as e:
            self.logger.warning(f"Error inferring model params: {e}")
        
        return vocab_size, num_classes

    def init_models(self, vocab_size: int = 10000, num_classes: int = 3):
        with self._training_lock:
            teacher_config = self.model_config.get('teacher', {})
            student_config = self.model_config.get('student', {})
            
            self.logger.info(f"Initializing models with vocab_size={vocab_size}, num_classes={num_classes}")
            
            self.teacher_model = TeacherModel(
                vocab_size=vocab_size,
                embedding_dim=teacher_config.get('embedding_dim', 128),
                hidden_size=teacher_config.get('hidden_size', 256),
                num_layers=teacher_config.get('num_layers', 2),
                num_classes=num_classes,
                dropout=teacher_config.get('dropout', 0.2)
            ).to(self.device)
            
            teacher_stats = calculate_model_stats(self.teacher_model)
            self.logger.info(f"Teacher model initialized: {teacher_stats}")
            
            if self.use_kd:
                self.student_model = StudentModel(
                    vocab_size=vocab_size,
                    embedding_dim=student_config.get('embedding_dim', 64),
                    hidden_size=student_config.get('hidden_size', 64),
                    num_layers=student_config.get('num_layers', 1),
                    num_classes=num_classes,
                    dropout=student_config.get('dropout', 0.1)
                ).to(self.device)
                
                student_stats = calculate_model_stats(self.student_model)
                self.logger.info(f"Student model initialized: {student_stats}")
                self.logger.info(f"Compression ratio: {teacher_stats['total_parameters'] / student_stats['total_parameters']:.2f}x")
            else:
                self.student_model = None

    def load_global_model(self, global_model_state: Dict[str, torch.Tensor]):
        with self._training_lock:
            self.logger.info("Loading global model...")
            
            if not validate_model_state(global_model_state):
                self.logger.error("Invalid model state received")
                raise ValueError("Invalid model state dictionary")
            
            self.global_model_params = copy.deepcopy(global_model_state)
            
            vocab_size, num_classes = self._infer_model_params_from_state(global_model_state)
            
            if self.teacher_model is None:
                self.logger.info(f"Teacher model not initialized, creating new one...")
                self.init_models(vocab_size, num_classes)
            
            try:
                self.teacher_model.load_state_dict(global_model_state, strict=True)
                self.logger.info("Global model loaded successfully into teacher model")
            except RuntimeError as e:
                self.logger.warning(f"Strict load failed, attempting partial load: {e}")
                self.teacher_model.load_state_dict(global_model_state, strict=False)
                self.logger.info("Global model loaded partially")
            
            if self.use_kd and self.student_model is not None:
                self._sync_student_vocab_matching()
            
            self.logger.info("Global model loading complete")

    def _sync_student_vocab_matching(self):
        if self.teacher_model is None or self.student_model is None:
            return
        
        self.logger.info("Synchronizing student model with teacher model parameters...")
        
        with torch.no_grad():
            teacher_embedding = self.teacher_model.embedding.weight
            student_embedding = self.student_model.embedding.weight
            
            if teacher_embedding.shape[0] != student_embedding.shape[0]:
                self.logger.warning(f"Vocab size mismatch: teacher={teacher_embedding.shape[0]}, "
                                  f"student={student_embedding.shape[0]}. Recreating student model.")
                
                vocab_size = teacher_embedding.shape[0]
                num_classes = list(self.teacher_model.fc.modules())[-1].out_features
                
                student_config = self.model_config.get('student', {})
                self.student_model = StudentModel(
                    vocab_size=vocab_size,
                    embedding_dim=student_config.get('embedding_dim', 64),
                    hidden_size=student_config.get('hidden_size', 64),
                    num_layers=student_config.get('num_layers', 1),
                    num_classes=num_classes,
                    dropout=student_config.get('dropout', 0.1)
                ).to(self.device)
                
                self.logger.info(f"Student model recreated with vocab_size={vocab_size}, num_classes={num_classes}")

    def set_local_data(self, dataloader: DataLoader, vocab: Optional[Dict] = None):
        with self._training_lock:
            self.dataloader = dataloader
            if vocab is not None:
                self.vocab = vocab
            
            dataset = dataloader.dataset
            self.data_size = len(dataset) if hasattr(dataset, '__len__') else 0
            
            if self.validation_split > 0 and self.data_size > 10:
                val_size = int(self.data_size * self.validation_split)
                train_size = self.data_size - val_size
                
                indices = list(range(self.data_size))
                np.random.shuffle(indices)
                
                train_indices = indices[:train_size]
                val_indices = indices[train_size:]
                
                train_dataset = Subset(dataset, train_indices)
                val_dataset = Subset(dataset, val_indices)
                
                self.train_loader = DataLoader(
                    train_dataset, 
                    batch_size=dataloader.batch_size,
                    shuffle=True
                )
                self.val_loader = DataLoader(
                    val_dataset,
                    batch_size=dataloader.batch_size,
                    shuffle=False
                )
                
                self.logger.info(f"Data split: train={len(train_indices)}, val={len(val_indices)}")
            else:
                self.train_loader = dataloader
                self.val_loader = None
                self.logger.info(f"Data loaded: {self.data_size} samples (no validation split)")

    def _apply_dp_to_gradients(self, model: nn.Module, batch_size: int) -> float:
        if not self.dp_engine.enabled:
            return 0.0
        
        try:
            self.dp_engine.before_backward(model, batch_size)
            epsilon_consumed = self.dp_engine.after_backward(model)
            return epsilon_consumed
        except Exception as e:
            self.logger.error(f"Error applying differential privacy: {e}")
            return 0.0

    def _apply_dp_to_update(self, model_state: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], float]:
        if not self.dp_engine.enabled:
            return model_state, 0.0
        
        try:
            return self.dp_engine.privatize_model_update(model_state)
        except Exception as e:
            self.logger.error(f"Error privatizing model update: {e}")
            return model_state, 0.0

    def validate_model(self, model: nn.Module, dataloader: DataLoader) -> Dict[str, float]:
        model.eval()
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in dataloader:
                input_ids = batch_data['input_ids'].to(self.device)
                labels = batch_data['label'].to(self.device)
                
                logits = model(input_ids)
                loss = criterion(logits, labels)
                
                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                total_correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'total_samples': total_samples
        }

    def train_local(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
        with self._training_lock:
            if self._is_training:
                self.logger.warning("Training already in progress, skipping this call")
                raise RuntimeError("Training already in progress")
            
            if self.teacher_model is None:
                error_msg = "Teacher model not initialized. Call load_global_model first."
                self.logger.error(error_msg)
                raise ValueError(error_msg)
            
            if self.train_loader is None:
                error_msg = "Training data not set. Call set_local_data first."
                self.logger.error(error_msg)
                raise ValueError(error_msg)
            
            self._is_training = True
            start_time = datetime.now()
            
            try:
                self.logger.info(f"Starting local training - Round {self.current_round + 1}")
                
                resource_stats_start = self.resource_monitor.get_full_stats()
                self.logger.info(f"Resource stats before training: {resource_stats_start}")
                
                if self.use_kd:
                    result = self._train_with_knowledge_distillation()
                else:
                    result = self._train_standard()
                
                model_updates, metrics, privacy_consumption = result
                
                resource_stats_end = self.resource_monitor.get_full_stats()
                self.logger.info(f"Resource stats after training: {resource_stats_end}")
                
                if self.val_loader is not None:
                    self.logger.info("Running validation...")
                    if self.use_kd and self.student_model is not None:
                        val_metrics = self.validate_model(self.student_model, self.val_loader)
                    else:
                        val_metrics = self.validate_model(self.teacher_model, self.val_loader)
                    
                    metrics['validation'] = val_metrics
                    self.validation_history.append({
                        'round': self.current_round,
                        'metrics': val_metrics,
                        'timestamp': datetime.now().isoformat()
                    })
                    self.logger.info(f"Validation results: {val_metrics}")
                
                duration = (datetime.now() - start_time).total_seconds()
                metrics['training_duration_seconds'] = duration
                metrics['resource_stats_start'] = resource_stats_start
                metrics['resource_stats_end'] = resource_stats_end
                
                if self.enable_checkpoint and self.checkpoint_manager is not None:
                    try:
                        self.checkpoint_manager.save_checkpoint(
                            round_num=self.current_round,
                            model_state=model_updates.get('teacher_update', model_updates.get('model_update', {})),
                            metrics=metrics,
                            privacy_state=self.dp_engine.noise_mechanism.get_privacy_summary() if self.dp_engine.enabled else None
                        )
                        self.checkpoint_manager.cleanup_old_checkpoints(keep_last=5)
                    except Exception as e:
                        self.logger.error(f"Failed to save checkpoint: {e}")
                
                self.training_history.append(metrics)
                self.privacy_consumption.append(privacy_consumption)
                self.current_round += 1
                
                self.logger.info(f"Local training completed - Round {self.current_round}")
                self.logger.info(f"Training metrics: loss={metrics.get('final_loss'):.4f}, "
                               f"accuracy={metrics.get('final_accuracy'):.4f}")
                self.logger.info(f"Privacy consumption: epsilon={privacy_consumption.get('epsilon', 0):.6f}")
                
                return model_updates, metrics, privacy_consumption
                
            except Exception as e:
                self.logger.error(f"Training failed with exception: {e}", exc_info=True)
                raise
            finally:
                self._is_training = False

    def _train_standard(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
        self.logger.info("Starting standard training (teacher model only)")
        
        self.teacher_model.train()
        optimizer = optim.Adam(self.teacher_model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        total_epsilon_used = 0.0
        epoch_losses = []
        epoch_accuracies = []
        batch_grad_norms = []
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0
            num_batches = 0
            
            for batch_idx, batch_data in enumerate(self.train_loader):
                try:
                    input_ids = batch_data['input_ids'].to(self.device)
                    labels = batch_data['label'].to(self.device)
                    batch_size = input_ids.size(0)
                    
                    optimizer.zero_grad()
                    
                    logits = self.teacher_model(input_ids)
                    loss = criterion(logits, labels)
                    
                    loss.backward()
                    
                    if self.dp_engine.enabled:
                        epsilon = self._apply_dp_to_gradients(self.teacher_model, batch_size)
                        total_epsilon_used += epsilon
                        
                        total_norm = 0.0
                        for param in self.teacher_model.parameters():
                            if param.grad is not None:
                                total_norm += param.grad.data.norm(2).item() ** 2
                        batch_grad_norms.append(total_norm ** 0.5)
                    
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    preds = torch.argmax(logits, dim=1)
                    epoch_correct += (preds == labels).sum().item()
                    epoch_total += labels.size(0)
                    num_batches += 1
                    
                    if batch_idx % 10 == 0:
                        self.logger.debug(f"Epoch {epoch+1}, Batch {batch_idx}: "
                                        f"loss={loss.item():.4f}, "
                                        f"batch_accuracy={(preds == labels).float().mean().item():.4f}")
                        
                except Exception as e:
                    self.logger.error(f"Error in batch {batch_idx}: {e}")
                    continue
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            accuracy = epoch_correct / epoch_total if epoch_total > 0 else 0.0
            
            epoch_losses.append(avg_loss)
            epoch_accuracies.append(accuracy)
            
            self.logger.info(f"Standard Training - Epoch {epoch + 1}/{self.local_epochs}: "
                           f"Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        teacher_update = copy.deepcopy(self.teacher_model.state_dict())
        teacher_update, extra_epsilon = self._apply_dp_to_update(teacher_update)
        total_epsilon_used += extra_epsilon
        
        model_updates = {
            'model_update': teacher_update,
            'teacher_update': teacher_update,
            'update_type': 'standard'
        }
        
        metrics = {
            'losses': epoch_losses,
            'accuracies': epoch_accuracies,
            'final_loss': epoch_losses[-1] if epoch_losses else 0.0,
            'final_accuracy': epoch_accuracies[-1] if epoch_accuracies else 0.0,
            'data_size': self.data_size,
            'using_knowledge_distillation': False,
            'batch_grad_norms': batch_grad_norms[-100:] if batch_grad_norms else []
        }
        
        privacy_consumption = {
            'epsilon': total_epsilon_used,
            'delta': self.dp_engine.delta
        }
        
        return model_updates, metrics, privacy_consumption

    def _train_with_knowledge_distillation(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
        self.logger.info("Starting knowledge distillation training (teacher -> student)")
        
        if self.student_model is None:
            self.logger.error("Student model not initialized for KD training")
            raise ValueError("Student model required for knowledge distillation")
        
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        self.student_model.train()
        optimizer = optim.Adam(self.student_model.parameters(), lr=self.learning_rate)
        
        total_epsilon_used = 0.0
        epoch_losses = []
        epoch_accuracies = []
        epoch_kl_divs = []
        batch_grad_norms = []
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            epoch_kl_div = 0.0
            num_batches = 0
            
            for batch_idx, batch_data in enumerate(self.train_loader):
                try:
                    input_ids = batch_data['input_ids'].to(self.device)
                    labels = batch_data['label'].to(self.device)
                    batch_size = input_ids.size(0)
                    
                    optimizer.zero_grad()
                    
                    student_logits = self.student_model(input_ids)
                    with torch.no_grad():
                        teacher_logits = self.teacher_model(input_ids)
                    
                    loss = self.kd_engine.distillation_loss(student_logits, teacher_logits, labels)
                    
                    loss.backward()
                    
                    if self.dp_engine.enabled:
                        epsilon = self._apply_dp_to_gradients(self.student_model, batch_size)
                        total_epsilon_used += epsilon
                        
                        total_norm = 0.0
                        for param in self.student_model.parameters():
                            if param.grad is not None:
                                total_norm += param.grad.data.norm(2).item() ** 2
                        batch_grad_norms.append(total_norm ** 0.5)
                    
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
                    
                    if batch_idx % 10 == 0:
                        self.logger.debug(f"KD Epoch {epoch+1}, Batch {batch_idx}: "
                                        f"loss={loss.item():.4f}, accuracy={accuracy:.4f}, kl_div={kl_div:.4f}")
                        
                except Exception as e:
                    self.logger.error(f"Error in KD batch {batch_idx}: {e}")
                    continue
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            avg_accuracy = epoch_accuracy / num_batches if num_batches > 0 else 0.0
            avg_kl_div = epoch_kl_div / num_batches if num_batches > 0 else 0.0
            
            epoch_losses.append(avg_loss)
            epoch_accuracies.append(avg_accuracy)
            epoch_kl_divs.append(avg_kl_div)
            
            self.logger.info(f"KD Training - Epoch {epoch + 1}/{self.local_epochs}: "
                           f"Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}, KL Div: {avg_kl_div:.4f}")
        
        student_update = copy.deepcopy(self.student_model.state_dict())
        student_update, extra_epsilon = self._apply_dp_to_update(student_update)
        total_epsilon_used += extra_epsilon
        
        teacher_update = copy.deepcopy(self.teacher_model.state_dict())
        
        model_updates = {
            'model_update': teacher_update,
            'teacher_update': teacher_update,
            'student_update': student_update,
            'update_type': 'knowledge_distillation'
        }
        
        metrics = {
            'losses': epoch_losses,
            'accuracies': epoch_accuracies,
            'kl_divergences': epoch_kl_divs,
            'final_loss': epoch_losses[-1] if epoch_losses else 0.0,
            'final_accuracy': epoch_accuracies[-1] if epoch_accuracies else 0.0,
            'data_size': self.data_size,
            'using_knowledge_distillation': True,
            'batch_grad_norms': batch_grad_norms[-100:] if batch_grad_norms else []
        }
        
        privacy_consumption = {
            'epsilon': total_epsilon_used,
            'delta': self.dp_engine.delta
        }
        
        return model_updates, metrics, privacy_consumption

    def load_from_checkpoint(self, round_num: Optional[int] = None) -> bool:
        if not self.enable_checkpoint or self.checkpoint_manager is None:
            self.logger.warning("Checkpoint not enabled, cannot load")
            return False
        
        checkpoint = self.checkpoint_manager.load_checkpoint(round_num)
        if checkpoint is None:
            return False
        
        try:
            model_state = checkpoint.get('model_state', {})
            if model_state and self.teacher_model is not None:
                self.teacher_model.load_state_dict(model_state)
                self.logger.info("Teacher model restored from checkpoint")
            
            self.current_round = checkpoint.get('round', 0)
            self.logger.info(f"Checkpoint loaded: round {self.current_round}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load from checkpoint: {e}")
            return False

    def get_client_info(self) -> Dict[str, Any]:
        info = {
            'client_id': self.client_id,
            'device': str(self.device),
            'data_size': self.data_size,
            'current_round': self.current_round,
            'is_training': self._is_training,
            'using_differential_privacy': self.dp_engine.enabled,
            'using_knowledge_distillation': self.use_kd,
            'checkpoint_enabled': self.enable_checkpoint
        }
        
        if self.dp_engine.enabled:
            info['privacy_status'] = self.dp_engine.get_privacy_status()
        
        return info

    def get_training_summary(self) -> Dict[str, Any]:
        return {
            'client_id': self.client_id,
            'current_round': self.current_round,
            'training_history': self.training_history[-10:] if len(self.training_history) > 10 else self.training_history,
            'privacy_consumption': self.privacy_consumption,
            'validation_history': self.validation_history,
            'privacy_summary': self.dp_engine.get_privacy_status() if self.dp_engine.enabled else None
        }

    def can_continue(self) -> bool:
        if self.dp_engine.enabled:
            return self.dp_engine.can_continue_training()
        return True

    def get_resource_stats(self) -> Dict[str, Any]:
        return self.resource_monitor.get_full_stats()

    def reset(self):
        with self._training_lock:
            self.logger.info("Resetting trainer state...")
            
            self.training_history = []
            self.privacy_consumption = []
            self.validation_history = []
            self.current_round = 0
            self._is_training = False
            
            self.dp_engine.reset()
            self.kd_engine.reset()
            
            self.teacher_model = None
            self.student_model = None
            self.global_model_params = None
            
            self.logger.info("Trainer reset complete")

    def __del__(self):
        try:
            if self._is_training:
                self.logger.warning("Trainer being destroyed while training is in progress")
        except:
            pass
