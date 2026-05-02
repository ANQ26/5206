import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Any, Optional, Tuple
import copy


class KnowledgeDistiller:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        kd_config = config.get('knowledge_distillation', {})
        
        self.enabled = kd_config.get('enabled', True)
        self.temperature = kd_config.get('temperature', 3.0)
        self.alpha = kd_config.get('alpha', 0.7)
        self.hard_label_weight = kd_config.get('hard_label_weight', 0.3)
        
        self.teacher_model = None
        self.student_model = None
        
        self.distillation_history = []

    def set_models(self, teacher_model: nn.Module, student_model: nn.Module):
        self.teacher_model = teacher_model
        self.student_model = student_model
        
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def distillation_loss(self, 
                           student_logits: torch.Tensor, 
                           teacher_logits: torch.Tensor,
                           labels: torch.Tensor) -> torch.Tensor:
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        
        distillation_loss = F.kl_div(
            soft_student, 
            soft_teacher, 
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        hard_loss = F.cross_entropy(student_logits, labels)
        
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_loss
        
        return total_loss

    def train_step(self, 
                   student_model: nn.Module,
                   teacher_model: nn.Module,
                   optimizer: torch.optim.Optimizer,
                   batch_data: Dict[str, torch.Tensor],
                   device: torch.device) -> Tuple[float, Dict[str, float]]:
        student_model.train()
        teacher_model.eval()
        
        input_ids = batch_data['input_ids'].to(device)
        labels = batch_data['label'].to(device)
        
        optimizer.zero_grad()
        
        student_logits = student_model(input_ids)
        with torch.no_grad():
            teacher_logits = teacher_model(input_ids)
        
        loss = self.distillation_loss(student_logits, teacher_logits, labels)
        
        loss.backward()
        optimizer.step()
        
        with torch.no_grad():
            student_preds = torch.argmax(student_logits, dim=1)
            accuracy = (student_preds == labels).float().mean().item()
            
            soft_student = F.softmax(student_logits / self.temperature, dim=1)
            soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
            kl_div = F.kl_div(
                torch.log(soft_student + 1e-10),
                soft_teacher,
                reduction='batchmean'
            ).item()
        
        metrics = {
            'accuracy': accuracy,
            'kl_divergence': kl_div,
            'distillation_loss': loss.item()
        }
        
        return loss.item(), metrics

    def train_with_distillation(self,
                                 student_model: nn.Module,
                                 teacher_model: nn.Module,
                                 dataloader: torch.utils.data.DataLoader,
                                 optimizer: torch.optim.Optimizer,
                                 num_epochs: int,
                                 device: torch.device) -> Dict[str, Any]:
        self.set_models(teacher_model, student_model)
        
        training_history = {
            'epochs': [],
            'losses': [],
            'accuracies': [],
            'kl_divergences': []
        }
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            epoch_kl_div = 0.0
            num_batches = 0
            
            for batch_data in dataloader:
                loss, metrics = self.train_step(
                    student_model, teacher_model, optimizer, batch_data, device
                )
                
                epoch_loss += loss
                epoch_accuracy += metrics['accuracy']
                epoch_kl_div += metrics['kl_divergence']
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            avg_accuracy = epoch_accuracy / num_batches if num_batches > 0 else 0.0
            avg_kl_div = epoch_kl_div / num_batches if num_batches > 0 else 0.0
            
            training_history['epochs'].append(epoch + 1)
            training_history['losses'].append(avg_loss)
            training_history['accuracies'].append(avg_accuracy)
            training_history['kl_divergences'].append(avg_kl_div)
            
            print(f"Distillation Epoch {epoch + 1}/{num_epochs}: "
                  f"Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}, "
                  f"KL Div: {avg_kl_div:.4f}")
        
        self.distillation_history.append(training_history)
        
        return {
            'final_loss': avg_loss,
            'final_accuracy': avg_accuracy,
            'training_history': training_history
        }

    def compress_model(self, 
                       student_model: nn.Module,
                       quantization: bool = True,
                       pruning: bool = False) -> nn.Module:
        compressed_model = copy.deepcopy(student_model)
        
        if quantization:
            compressed_model = torch.quantization.quantize_dynamic(
                compressed_model,
                {nn.Linear, nn.LSTM},
                dtype=torch.qint8
            )
        
        if pruning:
            for name, module in compressed_model.named_modules():
                if isinstance(module, nn.Linear):
                    nn.utils.prune.l1_unstructured(module, name='weight', amount=0.3)
                    nn.utils.prune.remove(module, 'weight')
        
        return compressed_model

    def get_compression_stats(self, 
                               original_model: nn.Module,
                               compressed_model: nn.Module) -> Dict[str, Any]:
        original_size = sum(p.numel() for p in original_model.parameters())
        compressed_size = sum(p.numel() for p in compressed_model.parameters())
        
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        size_reduction = (1 - compressed_size / original_size) * 100 if original_size > 0 else 0.0
        
        return {
            'original_parameters': original_size,
            'compressed_parameters': compressed_size,
            'compression_ratio': compression_ratio,
            'size_reduction_percent': size_reduction
        }

    def evaluate_student(self,
                          student_model: nn.Module,
                          teacher_model: nn.Module,
                          dataloader: torch.utils.data.DataLoader,
                          device: torch.device) -> Dict[str, Any]:
        student_model.eval()
        teacher_model.eval()
        
        total_student_correct = 0
        total_teacher_correct = 0
        total_samples = 0
        total_kl_div = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in dataloader:
                input_ids = batch_data['input_ids'].to(device)
                labels = batch_data['label'].to(device)
                
                student_logits = student_model(input_ids)
                teacher_logits = teacher_model(input_ids)
                
                student_preds = torch.argmax(student_logits, dim=1)
                teacher_preds = torch.argmax(teacher_logits, dim=1)
                
                total_student_correct += (student_preds == labels).sum().item()
                total_teacher_correct += (teacher_preds == labels).sum().item()
                total_samples += labels.size(0)
                
                soft_student = F.softmax(student_logits / self.temperature, dim=1)
                soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
                kl_div = F.kl_div(
                    torch.log(soft_student + 1e-10),
                    soft_teacher,
                    reduction='batchmean'
                ).item()
                total_kl_div += kl_div
                num_batches += 1
        
        student_accuracy = total_student_correct / total_samples if total_samples > 0 else 0.0
        teacher_accuracy = total_teacher_correct / total_samples if total_samples > 0 else 0.0
        avg_kl_div = total_kl_div / num_batches if num_batches > 0 else 0.0
        
        return {
            'student_accuracy': student_accuracy,
            'teacher_accuracy': teacher_accuracy,
            'accuracy_gap': teacher_accuracy - student_accuracy,
            'average_kl_divergence': avg_kl_div,
            'total_samples': total_samples
        }

    def reset(self):
        self.teacher_model = None
        self.student_model = None
        self.distillation_history = []
