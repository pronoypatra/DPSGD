"""
Federated learning framework with Client and Server classes.
"""
import torch
import torch.nn as nn
import copy
import numpy as np
from typing import List, Dict, Optional
from torch.utils.data import DataLoader

try:
    from .dpsgd import DPSGD, train_with_dpsgd
except ImportError:
    from dpsgd import DPSGD, train_with_dpsgd


class Client:
    """Federated learning client."""
    
    def __init__(self, client_id: int, dataloader: DataLoader, device: torch.device):
        """
        Initialize a federated client.
        
        Args:
            client_id: Unique client identifier
            dataloader: DataLoader for client's local data
            device: Device to run training on
        """
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.dataset_size = len(dataloader.dataset)
    
    def train_local(self, model: nn.Module, criterion: nn.Module,
                   noise_multiplier: float, clipping_norm: float,
                   learning_rate: float, momentum: float,
                   num_epochs: int, use_dpsgd: bool = True) -> Dict:
        """
        Train model locally on client's data.
        
        Args:
            model: Global model to train
            criterion: Loss function
            noise_multiplier: Noise multiplier for DPSGD
            clipping_norm: Gradient clipping norm
            learning_rate: Learning rate
            momentum: Momentum for SGD
            num_epochs: Number of local epochs
            use_dpsgd: Whether to use DPSGD (True) or regular SGD (False)
            
        Returns:
            Dictionary with training metrics and updated model state
        """
        # Copy model to avoid modifying the original
        local_model = copy.deepcopy(model)
        local_model.train()
        
        if use_dpsgd:
            # Train with DPSGD
            metrics = train_with_dpsgd(
                local_model, self.dataloader, criterion, self.device,
                noise_multiplier, clipping_norm, learning_rate, momentum, num_epochs
            )
        else:
            # Train with regular SGD
            optimizer = torch.optim.SGD(
                local_model.parameters(),
                lr=learning_rate,
                momentum=momentum
            )
            
            losses = []
            for epoch in range(num_epochs):
                epoch_loss = 0.0
                num_batches = 0
                
                for data, target in self.dataloader:
                    data, target = data.to(self.device), target.to(self.device)
                    
                    optimizer.zero_grad()
                    output = local_model(data)
                    loss = criterion(output, target)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                
                avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
                losses.append(avg_loss)
            
            metrics = {'losses': losses, 'privacy_spent': 0.0, 'steps': num_epochs}
        
        # Get model state dict
        model_state = local_model.state_dict()
        
        return {
            'model_state': model_state,
            'dataset_size': self.dataset_size,
            'metrics': metrics
        }
    
    def get_dataset_size(self) -> int:
        """Get the size of client's dataset."""
        return self.dataset_size


class Server:
    """Federated learning server."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize federated server.
        
        Args:
            model: Global model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.global_model_state = model.state_dict()
    
    def aggregate(self, client_updates: List[Dict], aggregation_method: str = 'fedavg') -> Dict:
        """
        Aggregate client model updates using Federated Averaging (FedAvg).
        
        Args:
            client_updates: List of client updates, each containing:
                - 'model_state': Updated model state dict
                - 'dataset_size': Size of client's dataset
                - 'metrics': Training metrics
            aggregation_method: Aggregation method ('fedavg' or 'uniform')
            
        Returns:
            Dictionary with aggregated model state and metrics
        """
        if len(client_updates) == 0:
            return {'model_state': self.global_model_state, 'metrics': {}}
        
        # Federated Averaging
        if aggregation_method == 'fedavg':
            # Weight by dataset size
            total_size = sum(update['dataset_size'] for update in client_updates)
            weights = [update['dataset_size'] / total_size for update in client_updates]
        else:
            # Uniform averaging
            weights = [1.0 / len(client_updates)] * len(client_updates)
        
        # Initialize aggregated state dict
        aggregated_state = {}
        for key in client_updates[0]['model_state'].keys():
            aggregated_state[key] = torch.zeros_like(
                client_updates[0]['model_state'][key]
            )
        
        # Weighted average
        for update, weight in zip(client_updates, weights):
            for key in aggregated_state.keys():
                aggregated_state[key] += weight * update['model_state'][key].to(self.device)
        
        # Update global model
        self.global_model_state = aggregated_state
        self.model.load_state_dict(aggregated_state)
        
        # Aggregate metrics
        aggregated_metrics = {
            'num_clients': len(client_updates),
            'total_dataset_size': total_size if aggregation_method == 'fedavg' else sum(
                update['dataset_size'] for update in client_updates
            )
        }
        
        # Average privacy spent (for FedDP)
        privacy_spent_list = [
            update['metrics'].get('privacy_spent', 0.0)
            for update in client_updates
        ]
        if privacy_spent_list:
            aggregated_metrics['avg_privacy_spent'] = np.mean(privacy_spent_list)
            aggregated_metrics['max_privacy_spent'] = np.max(privacy_spent_list)
        
        return {
            'model_state': aggregated_state,
            'metrics': aggregated_metrics
        }
    
    def get_model(self) -> nn.Module:
        """Get the current global model."""
        return self.model
    
    def update_model(self, model_state: Dict):
        """Update the global model with new state."""
        self.model.load_state_dict(model_state)
        self.global_model_state = model_state
    
    def evaluate(self, test_loader: DataLoader, criterion: nn.Module) -> Dict:
        """
        Evaluate the global model on test data.
        
        Args:
            test_loader: Test data loader
            criterion: Loss function
            
        Returns:
            Dictionary with evaluation metrics (accuracy, loss)
        """
        self.model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += criterion(output, target).item()
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100.0 * correct / total if total > 0 else 0.0
        avg_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'loss': avg_loss,
            'correct': correct,
            'total': total
        }

