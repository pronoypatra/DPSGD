"""
FedDP: Federated Differential Privacy algorithm combining FL with DPSGD.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Optional
from tqdm import tqdm

try:
    from .federated import Client, Server
    from .dpsgd import compute_noise_multiplier_iterative
except ImportError:
    from federated import Client, Server
    from dpsgd import compute_noise_multiplier_iterative


class FedDP:
    """
    Federated Differential Privacy algorithm.
    
    Combines federated learning with differentially private SGD.
    """
    
    def __init__(self, server: Server, clients: List[Client], test_loader,
                 criterion: nn.Module, config):
        """
        Initialize FedDP algorithm.
        
        Args:
            server: Federated server
            clients: List of federated clients
            test_loader: Test data loader for evaluation
            criterion: Loss function
            config: Configuration object
        """
        self.server = server
        self.clients = clients
        self.test_loader = test_loader
        self.criterion = criterion
        self.config = config
        
        # Training history
        self.history = {
            'round': [],
            'accuracy': [],
            'loss': [],
            'privacy_spent': [],
            'epsilon': []
        }
    
    def select_clients(self, round_num: int) -> List[int]:
        """
        Select clients to participate in this round.
        
        Args:
            round_num: Current round number
            
        Returns:
            List of selected client indices
        """
        num_participants = int(self.config.num_clients * self.config.client_participation_rate)
        num_participants = max(1, min(num_participants, len(self.clients)))
        
        # Random selection
        np.random.seed(self.config.random_seed + round_num)
        selected = np.random.choice(
            len(self.clients),
            size=num_participants,
            replace=False
        ).tolist()
        
        return selected
    
    def compute_noise_multiplier_for_epsilon(self, epsilon: float, 
                                            total_steps: int) -> float:
        """
        Compute noise multiplier for desired epsilon.
        
        Args:
            epsilon: Desired privacy budget
            total_steps: Total number of training steps across all rounds
            
        Returns:
            Noise multiplier
        """
        # Estimate sample rate (average across clients)
        avg_client_size = np.mean([c.get_dataset_size() for c in self.clients])
        sample_rate = self.config.batch_size / avg_client_size
        
        # Clamp sample rate to (0, 1) - RDP accountant requires 0 < q < 1
        # If batch_size >= dataset_size, use a sample rate close to 1 but not 1
        if sample_rate >= 1.0:
            sample_rate = 0.99  # Use 99% sampling rate as upper bound
        elif sample_rate <= 0.0:
            sample_rate = 0.01  # Use 1% sampling rate as lower bound
        
        # Compute noise multiplier iteratively
        noise_multiplier = compute_noise_multiplier_iterative(
            epsilon=epsilon,
            delta=self.config.delta,
            steps=total_steps,
            sample_rate=sample_rate,
            clipping_norm=self.config.clipping_norm
        )
        
        return noise_multiplier
    
    def train(self, epsilon: Optional[float] = None,
             noise_multiplier: Optional[float] = None,
             verbose: bool = True) -> Dict:
        """
        Run FedDP training.
        
        Args:
            epsilon: Target epsilon (if None, uses noise_multiplier)
            noise_multiplier: Noise multiplier (if None, computed from epsilon)
            verbose: Whether to show progress
            
        Returns:
            Dictionary with training history and final metrics
        """
        # Determine noise multiplier
        if noise_multiplier is None:
            if epsilon is None:
                raise ValueError("Either epsilon or noise_multiplier must be provided")
            
            # Estimate total steps
            # Calculate expected number of participating clients per round (as integer)
            num_participating_clients = int(
                len(self.clients) * self.config.client_participation_rate
            )
            num_participating_clients = max(1, num_participating_clients)
            
            total_steps = int(
                self.config.num_rounds * 
                self.config.local_epochs * 
                num_participating_clients
            )
            
            noise_multiplier = self.compute_noise_multiplier_for_epsilon(
                epsilon, total_steps
            )
        
        # Reset history
        self.history = {
            'round': [],
            'accuracy': [],
            'loss': [],
            'privacy_spent': [],
            'epsilon': []
        }
        
        # Training loop
        iterator = range(self.config.num_rounds)
        if verbose:
            iterator = tqdm(iterator, desc="FedDP Training")
        
        for round_num in iterator:
            # Select participating clients
            selected_clients = self.select_clients(round_num)
            
            # Client local training
            client_updates = []
            for client_idx in selected_clients:
                client = self.clients[client_idx]
                
                update = client.train_local(
                    model=self.server.get_model(),
                    criterion=self.criterion,
                    noise_multiplier=noise_multiplier,
                    clipping_norm=self.config.clipping_norm,
                    learning_rate=self.config.learning_rate,
                    momentum=self.config.momentum,
                    num_epochs=self.config.local_epochs,
                    use_dpsgd=True
                )
                
                client_updates.append(update)
            
            # Server aggregation
            aggregation_result = self.server.aggregate(client_updates)
            
            # Evaluate on test set
            eval_metrics = self.server.evaluate(self.test_loader, self.criterion)
            
            # Track privacy spent (average across clients)
            avg_privacy = aggregation_result['metrics'].get('avg_privacy_spent', 0.0)
            
            # Update history
            self.history['round'].append(round_num + 1)
            self.history['accuracy'].append(eval_metrics['accuracy'])
            self.history['loss'].append(eval_metrics['loss'])
            self.history['privacy_spent'].append(avg_privacy)
            self.history['epsilon'].append(epsilon if epsilon is not None else 0.0)
            
            if verbose:
                iterator.set_postfix({
                    'Acc': f"{eval_metrics['accuracy']:.2f}%",
                    'Loss': f"{eval_metrics['loss']:.4f}",
                    'Eps': f"{avg_privacy:.3f}" if avg_privacy > 0 else "N/A"
                })
        
        return {
            'history': self.history,
            'final_accuracy': self.history['accuracy'][-1] if self.history['accuracy'] else 0.0,
            'final_loss': self.history['loss'][-1] if self.history['loss'] else 0.0,
            'noise_multiplier': noise_multiplier,
            'epsilon': epsilon
        }
    
    def get_history(self) -> Dict:
        """Get training history."""
        return self.history.copy()
    
    def get_model(self) -> nn.Module:
        """Get the trained global model."""
        return self.server.get_model()

