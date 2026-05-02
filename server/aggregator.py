import torch
import copy
from typing import Dict, List, Any, Optional
import numpy as np
import logging


class FederatedAggregator:
    def __init__(self, strategy: str = 'fedavg', logger: Optional[logging.Logger] = None):
        self.strategy = strategy
        self.aggregation_history: List[Dict] = []
        self.client_contributions: Dict[str, Any] = {}
        
        self.logger = logger if logger else logging.getLogger('aggregator')

    def aggregate(self, 
                  client_updates: List[Dict[str, torch.Tensor]], 
                  client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        if not client_updates:
            self.logger.error("No client updates to aggregate")
            raise ValueError("No client updates to aggregate")
        
        if client_weights is None:
            client_weights = [1.0 / len(client_updates) for _ in client_updates]
        
        if len(client_updates) != len(client_weights):
            self.logger.error(f"Number of client updates ({len(client_updates)}) does not match weights ({len(client_weights)})")
            raise ValueError("Number of client updates must match number of weights")
        
        self.logger.info(f"Aggregating {len(client_updates)} updates using strategy: {self.strategy}")
        self.logger.debug(f"Client weights: {client_weights}")
        
        try:
            if self.strategy == 'fedavg':
                result = self._fedavg_aggregate(client_updates, client_weights)
            elif self.strategy == 'weighted_fedavg':
                result = self._weighted_fedavg_aggregate(client_updates, client_weights)
            elif self.strategy == 'median':
                result = self._median_aggregate(client_updates)
            else:
                self.logger.warning(f"Unknown strategy '{self.strategy}', using default 'fedavg'")
                result = self._fedavg_aggregate(client_updates, client_weights)
            
            self.logger.info("Aggregation completed successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Aggregation failed: {e}", exc_info=True)
            raise

    def _fedavg_aggregate(self, 
                          client_updates: List[Dict[str, torch.Tensor]], 
                          client_weights: List[float]) -> Dict[str, torch.Tensor]:
        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]
        
        self.logger.debug(f"Normalized weights: {normalized_weights}")
        
        aggregated_model = {}
        first_client = client_updates[0]
        
        for key in first_client.keys():
            try:
                aggregated_tensor = torch.zeros_like(first_client[key], dtype=torch.float32)
                
                for i, update in enumerate(client_updates):
                    if key in update:
                        aggregated_tensor += update[key] * normalized_weights[i]
                    else:
                        self.logger.warning(f"Key '{key}' not found in update {i}")
                
                aggregated_model[key] = aggregated_tensor
                
            except Exception as e:
                self.logger.error(f"Error aggregating parameter '{key}': {e}")
                raise
        
        self._record_aggregation(client_updates, aggregated_model, normalized_weights)
        
        return aggregated_model

    def _weighted_fedavg_aggregate(self, 
                                     client_updates: List[Dict[str, torch.Tensor]], 
                                     client_weights: List[float]) -> Dict[str, torch.Tensor]:
        total_samples = sum(client_weights)
        sample_weights = [w / total_samples for w in client_weights]
        
        self.logger.info(f"Using weighted FedAvg with {len(client_weights)} clients")
        self.logger.debug(f"Total samples weight: {total_samples}")
        
        return self._fedavg_aggregate(client_updates, sample_weights)

    def _median_aggregate(self, 
                           client_updates: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        self.logger.info("Using median aggregation (robust to outliers)")
        
        aggregated_model = {}
        first_client = client_updates[0]
        
        for key in first_client.keys():
            try:
                all_tensors = [update[key] for update in client_updates]
                stacked_tensors = torch.stack(all_tensors)
                median_tensor = torch.median(stacked_tensors, dim=0).values
                aggregated_model[key] = median_tensor
                
            except Exception as e:
                self.logger.error(f"Error computing median for parameter '{key}': {e}")
                raise
        
        self._record_aggregation(client_updates, aggregated_model, None)
        
        return aggregated_model

    def _record_aggregation(self, 
                             client_updates: List[Dict[str, torch.Tensor]], 
                             aggregated_model: Dict[str, torch.Tensor],
                             weights: Optional[List[float]]):
        similarity = self._calculate_update_similarity(client_updates)
        
        aggregation_record = {
            'num_clients': len(client_updates),
            'weights': weights,
            'client_update_similarity': similarity,
            'timestamp': self._get_timestamp()
        }
        
        self.aggregation_history.append(aggregation_record)
        
        self.logger.info(f"Aggregation recorded: num_clients={len(client_updates)}, similarity={similarity:.4f}")

    def _calculate_update_similarity(self, 
                                      client_updates: List[Dict[str, torch.Tensor]]) -> float:
        if len(client_updates) < 2:
            self.logger.debug("Less than 2 clients, similarity set to 1.0")
            return 1.0
        
        similarities = []
        first_client = client_updates[0]
        
        for key in first_client.keys():
            if 'weight' in key or 'bias' in key:
                try:
                    tensors = [update[key].flatten() for update in client_updates]
                    
                    for i in range(len(tensors)):
                        for j in range(i + 1, len(tensors)):
                            try:
                                similarity = torch.nn.functional.cosine_similarity(
                                    tensors[i].unsqueeze(0), 
                                    tensors[j].unsqueeze(0)
                                ).item()
                                similarities.append(similarity)
                            except Exception as e:
                                self.logger.warning(f"Error computing similarity for clients {i}-{j}: {e}")
                                
                except Exception as e:
                    self.logger.warning(f"Error processing key '{key}': {e}")
        
        if similarities:
            avg_similarity = float(np.mean(similarities))
            self.logger.debug(f"Computed average similarity: {avg_similarity:.4f} from {len(similarities)} pairs")
            return avg_similarity
        
        self.logger.warning("No valid similarities computed, returning 0.0")
        return 0.0

    def get_aggregation_quality(self) -> Dict[str, Any]:
        if not self.aggregation_history:
            self.logger.debug("No aggregation history available")
            return {'status': 'no_aggregations'}
        
        latest = self.aggregation_history[-1]
        
        quality = {
            'num_clients_aggregated': latest['num_clients'],
            'update_similarity': latest['client_update_similarity'],
            'total_aggregations': len(self.aggregation_history)
        }
        
        self.logger.debug(f"Aggregation quality: {quality}")
        return quality

    def get_convergence_metrics(self) -> Dict[str, List[float]]:
        if not self.aggregation_history:
            return {'similarity_history': []}
        
        similarity_history = [record['client_update_similarity'] for record in self.aggregation_history]
        
        metrics = {
            'similarity_history': similarity_history
        }
        
        self.logger.debug(f"Convergence metrics: {len(similarity_history)} records")
        return metrics

    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().isoformat()

    def reset(self):
        self.logger.info("Resetting aggregator state...")
        self.aggregation_history = []
        self.client_contributions = {}
        self.logger.info("Aggregator reset complete")
