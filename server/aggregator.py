import torch
import copy
from typing import Dict, List, Any, Optional
from collections import OrderedDict
import numpy as np


class FederatedAggregator:
    def __init__(self, strategy: str = 'fedavg'):
        self.strategy = strategy
        self.aggregation_history = []
        self.client_contributions = {}

    def aggregate(self, 
                  client_updates: List[Dict[str, torch.Tensor]], 
                  client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        if not client_updates:
            raise ValueError("No client updates to aggregate")
        
        if client_weights is None:
            client_weights = [1.0 / len(client_updates) for _ in client_updates]
        
        if len(client_updates) != len(client_weights):
            raise ValueError("Number of client updates must match number of weights")
        
        if self.strategy == 'fedavg':
            return self._fedavg_aggregate(client_updates, client_weights)
        elif self.strategy == 'weighted_fedavg':
            return self._weighted_fedavg_aggregate(client_updates, client_weights)
        elif self.strategy == 'median':
            return self._median_aggregate(client_updates)
        else:
            return self._fedavg_aggregate(client_updates, client_weights)

    def _fedavg_aggregate(self, 
                          client_updates: List[Dict[str, torch.Tensor]], 
                          client_weights: List[float]) -> Dict[str, torch.Tensor]:
        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]
        
        aggregated_model = {}
        first_client = client_updates[0]
        
        for key in first_client.keys():
            aggregated_tensor = torch.zeros_like(first_client[key], dtype=torch.float32)
            
            for i, update in enumerate(client_updates):
                aggregated_tensor += update[key] * normalized_weights[i]
            
            aggregated_model[key] = aggregated_tensor
        
        self._record_aggregation(client_updates, aggregated_model, normalized_weights)
        
        return aggregated_model

    def _weighted_fedavg_aggregate(self, 
                                     client_updates: List[Dict[str, torch.Tensor]], 
                                     client_weights: List[float]) -> Dict[str, torch.Tensor]:
        total_samples = sum(client_weights)
        sample_weights = [w / total_samples for w in client_weights]
        
        return self._fedavg_aggregate(client_updates, sample_weights)

    def _median_aggregate(self, 
                           client_updates: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        aggregated_model = {}
        first_client = client_updates[0]
        
        for key in first_client.keys():
            all_tensors = [update[key] for update in client_updates]
            stacked_tensors = torch.stack(all_tensors)
            median_tensor = torch.median(stacked_tensors, dim=0).values
            aggregated_model[key] = median_tensor
        
        self._record_aggregation(client_updates, aggregated_model, None)
        
        return aggregated_model

    def _record_aggregation(self, 
                             client_updates: List[Dict[str, torch.Tensor]], 
                             aggregated_model: Dict[str, torch.Tensor],
                             weights: Optional[List[float]]):
        aggregation_record = {
            'num_clients': len(client_updates),
            'weights': weights,
            'aggregated_params': aggregated_model,
            'client_update_similarity': self._calculate_update_similarity(client_updates)
        }
        self.aggregation_history.append(aggregation_record)

    def _calculate_update_similarity(self, 
                                      client_updates: List[Dict[str, torch.Tensor]]) -> float:
        if len(client_updates) < 2:
            return 1.0
        
        similarities = []
        first_client = client_updates[0]
        
        for key in first_client.keys():
            if 'weight' in key or 'bias' in key:
                tensors = [update[key].flatten() for update in client_updates]
                
                for i in range(len(tensors)):
                    for j in range(i + 1, len(tensors)):
                        similarity = torch.nn.functional.cosine_similarity(
                            tensors[i].unsqueeze(0), 
                            tensors[j].unsqueeze(0)
                        ).item()
                        similarities.append(similarity)
        
        if similarities:
            return float(np.mean(similarities))
        return 0.0

    def get_aggregation_quality(self) -> Dict[str, Any]:
        if not self.aggregation_history:
            return {'status': 'no_aggregations'}
        
        latest = self.aggregation_history[-1]
        
        return {
            'num_clients_aggregated': latest['num_clients'],
            'update_similarity': latest['client_update_similarity'],
            'total_aggregations': len(self.aggregation_history)
        }

    def get_convergence_metrics(self) -> Dict[str, List[float]]:
        if not self.aggregation_history:
            return {'similarity_history': []}
        
        similarity_history = [record['client_update_similarity'] for record in self.aggregation_history]
        
        return {
            'similarity_history': similarity_history
        }

    def reset(self):
        self.aggregation_history = []
        self.client_contributions = {}
