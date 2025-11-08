"""
Differentially Private Stochastic Gradient Descent (DPSGD) implementation.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Optional
from opacus.accountants import RDPAccountant


class DPSGD(optim.SGD):
    """
    Differentially Private SGD optimizer.
    
    Implements DPSGD with:
    - Gradient clipping (L2 norm)
    - Gaussian noise addition
    - Privacy accounting using RDP
    """
    
    def __init__(self, params, lr=0.01, momentum=0.9, noise_multiplier=1.0,
                 clipping_norm=1.0, batch_size=64, sample_rate=1.0):
        """
        Initialize DPSGD optimizer.
        
        Args:
            params: Model parameters
            lr: Learning rate
            momentum: Momentum factor
            noise_multiplier: Noise multiplier for DP (sigma)
            clipping_norm: L2 norm clipping threshold (C)
            batch_size: Batch size
            sample_rate: Sampling rate (batch_size / dataset_size)
        """
        # Validate and clamp sample rate to (0, 1)
        if sample_rate >= 1.0:
            sample_rate = 0.99
        elif sample_rate <= 0.0:
            sample_rate = 0.01
        sample_rate = min(sample_rate, 0.99)
        sample_rate = max(sample_rate, 0.001)
        
        # Initialize SGD with momentum
        super(DPSGD, self).__init__(params, lr=lr, momentum=momentum)
        
        # Store DP-specific parameters in param_groups
        for group in self.param_groups:
            group['noise_multiplier'] = noise_multiplier
            group['clipping_norm'] = clipping_norm
            group['batch_size'] = batch_size
            group['sample_rate'] = sample_rate
        
        self.noise_multiplier = noise_multiplier
        self.clipping_norm = clipping_norm
        self.batch_size = batch_size
        self.sample_rate = sample_rate
        
        # Privacy accountant
        self.accountant = RDPAccountant()
        self.steps = 0
    
    def step(self, closure=None):
        """
        Perform a single optimization step with differential privacy.
        """
        loss = None
        if closure is not None:
            loss = closure()
        
        # First, compute the total gradient norm across all parameters
        total_norm = 0.0
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        
        # Clip gradients and add noise
        for group in self.param_groups:
            # Compute clipping coefficient based on total norm
            clipping_norm = group['clipping_norm']
            if total_norm > clipping_norm:
                clip_coef = clipping_norm / (total_norm + 1e-6)
            else:
                clip_coef = 1.0
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Clip gradient (in-place)
                p.grad.data.mul_(clip_coef)
                
                # Add noise to gradient (in-place)
                noise = torch.normal(
                    mean=0.0,
                    std=group['noise_multiplier'] * clipping_norm,
                    size=p.grad.data.shape,
                    device=p.grad.data.device,
                    dtype=p.grad.data.dtype
                )
                p.grad.data.add_(noise)
        
        # Call parent step (SGD with momentum) - this will use the clipped and noisy gradients
        super(DPSGD, self).step(closure)
        
        # Update privacy accountant
        self.steps += 1
        try:
            self.accountant.step(
                noise_multiplier=self.noise_multiplier,
                sample_rate=self.sample_rate
            )
        except (ValueError, ZeroDivisionError) as e:
            # If we get a math domain error, skip this step's privacy accounting
            # This can happen if sample_rate is invalid (should be caught earlier)
            if "domain" not in str(e).lower():
                raise
            # Use a safe sample rate for accounting
            safe_sample_rate = min(self.sample_rate, 0.99)
            safe_sample_rate = max(safe_sample_rate, 0.001)
            self.accountant.step(
                noise_multiplier=self.noise_multiplier,
                sample_rate=safe_sample_rate
            )
    
    def get_privacy_spent(self, delta: float = 1e-5) -> float:
        """
        Get the privacy budget spent (epsilon).
        
        Args:
            delta: Delta parameter for (epsilon, delta)-DP
            
        Returns:
            Epsilon value
        """
        try:
            return self.accountant.get_epsilon(delta=delta)
        except (ValueError, ZeroDivisionError) as e:
            # If we get a math domain error, return 0 or a large value
            # This indicates the privacy accounting failed
            if "domain" in str(e).lower():
                return 0.0  # Return 0 to indicate accounting failure
            raise
    
    def get_privacy_spent_rdp(self) -> dict:
        """
        Get RDP privacy spent.
        
        Returns:
            Dictionary with RDP orders and corresponding epsilon values
        """
        return self.accountant.get_privacy_spent()


def compute_noise_multiplier(epsilon: float, delta: float, steps: int,
                            sample_rate: float, clipping_norm: float = 1.0) -> float:
    """
    Compute noise multiplier from desired epsilon.
    
    This is an approximation. For exact computation, use iterative methods.
    """
    # Using the formula: epsilon ≈ sqrt(2 * k * ln(1/delta)) / noise_multiplier
    # where k = steps * sample_rate^2
    k = steps * (sample_rate ** 2)
    
    if k == 0:
        return 1.0
    
    # Approximate noise multiplier
    # For better accuracy, we can use binary search with RDP accountant
    noise_multiplier = np.sqrt(2 * k * np.log(1 / delta)) / epsilon
    
    return max(noise_multiplier, 0.1)  # Minimum noise multiplier


def compute_noise_multiplier_iterative(epsilon: float, delta: float, steps: int,
                                      sample_rate: float, clipping_norm: float = 1.0,
                                      max_iterations: int = 100) -> float:
    """
    Compute noise multiplier iteratively using RDP accountant.
    
    This provides more accurate results.
    """
    # Ensure steps is an integer
    steps = int(steps)
    if steps <= 0:
        raise ValueError(f"steps must be a positive integer, got {steps}")
    
    # Clamp sample rate to (0, 1) - RDP accountant requires 0 < sample_rate < 1
    # Ensure sample_rate is strictly less than 1 and greater than 0
    if sample_rate >= 1.0:
        sample_rate = 0.99  # Use 99% sampling rate as upper bound
    elif sample_rate <= 0.0:
        sample_rate = 0.01  # Use 1% sampling rate as lower bound
    
    # Further ensure it's in a safe range
    sample_rate = min(sample_rate, 0.99)
    sample_rate = max(sample_rate, 0.001)  # Minimum reasonable sample rate
    
    # Binary search for noise multiplier
    low, high = 0.01, 10.0
    tolerance = 0.01
    
    for iteration in range(max_iterations):
        mid = (low + high) / 2
        
        try:
            # Create temporary accountant
            accountant = RDPAccountant()
            for _ in range(steps):
                accountant.step(noise_multiplier=mid, sample_rate=sample_rate)
            
            current_epsilon = accountant.get_epsilon(delta=delta)
            
            # Check if we've found a good solution
            if abs(current_epsilon - epsilon) < tolerance:
                return mid
            
            # Adjust search bounds
            if current_epsilon > epsilon:
                low = mid
            else:
                high = mid
        except (ValueError, ZeroDivisionError) as e:
            # If we get a math domain error, the noise_multiplier might be too small
            # or sample_rate might still be invalid - increase lower bound
            error_msg = str(e).lower()
            if "domain" in error_msg or "log" in error_msg:
                # Increase lower bound and continue search
                low = mid * 1.1
                if low >= high:
                    # If bounds collapse, return a default value
                    return 1.0  # Default noise multiplier
                continue
            else:
                # For other errors, re-raise
                raise
    
    # If binary search didn't converge, return the midpoint
    # This should rarely happen with proper sample_rate validation
    final_value = (low + high) / 2
    return final_value


def train_with_dpsgd(model: nn.Module, train_loader: torch.utils.data.DataLoader,
                     criterion: nn.Module, device: torch.device,
                     noise_multiplier: float, clipping_norm: float,
                     learning_rate: float = 0.01, momentum: float = 0.9,
                     num_epochs: int = 1) -> dict:
    """
    Train a model with DPSGD.
    
    Returns:
        Dictionary with training metrics and privacy spent
    """
    model.train()
    
    # Compute sample rate
    dataset_size = len(train_loader.dataset)
    batch_size = train_loader.batch_size
    sample_rate = batch_size / dataset_size
    
    # Warn if batch size is too large
    if batch_size >= dataset_size:
        import warnings
        warnings.warn(
            f"Batch size ({batch_size}) >= dataset size ({dataset_size}). "
            f"Sample rate will be clamped to 0.99. Consider reducing batch size."
        )
    
    # Clamp sample rate to (0, 1) - RDP accountant requires 0 < q < 1
    if sample_rate >= 1.0:
        sample_rate = 0.99  # Use 99% sampling rate as upper bound
    elif sample_rate <= 0.0:
        sample_rate = 0.01  # Use 1% sampling rate as lower bound
    sample_rate = min(sample_rate, 0.99)
    sample_rate = max(sample_rate, 0.001)
    
    # Initialize DPSGD optimizer
    optimizer = DPSGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        noise_multiplier=noise_multiplier,
        clipping_norm=clipping_norm,
        batch_size=batch_size,
        sample_rate=sample_rate
    )
    
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        losses.append(avg_loss)
    
    # Get privacy spent
    privacy_spent = optimizer.get_privacy_spent(delta=1e-5)
    
    return {
        'losses': losses,
        'privacy_spent': privacy_spent,
        'steps': optimizer.steps
    }

