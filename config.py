"""
Configuration management for FedDP with DPSGD.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import argparse


@dataclass
class Config:
    """Centralized configuration for FedDP training."""
    
    # Dataset configuration
    dataset: str = "mnist"  # Options: "mnist", "cifar10", "binary"
    
    # Federated learning parameters
    num_clients: int = 10
    num_rounds: int = 50
    client_participation_rate: float = 1.0  # Fraction of clients participating per round
    
    # Privacy parameters
    epsilon_values: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 5.0])
    delta: float = 1e-5
    noise_multiplier: Optional[float] = None  # If None, computed from epsilon
    clipping_norm: float = 1.0  # L2 norm clipping threshold
    
    # Training parameters
    batch_size: int = 64
    local_epochs: int = 5  # Number of local epochs per client per round
    learning_rate: float = 0.01
    momentum: float = 0.9
    
    # Model parameters
    model_type: Optional[str] = None  # Auto-selected based on dataset if None
    
    # Data partitioning
    iid: bool = True  # IID or non-IID data distribution
    
    # Analysis parameters
    save_dir: str = "results"
    plot_format: str = "png"
    
    # Reproducibility
    random_seed: int = 42
    
    # Device
    device: str = "cuda"  # "cuda" or "cpu"
    
    @classmethod
    def from_args(cls, args: Optional[argparse.Namespace] = None) -> 'Config':
        """Create config from command line arguments."""
        if args is None:
            parser = cls.get_parser()
            args = parser.parse_args()
        
        # Parse epsilon values if provided as string
        if isinstance(args.epsilon_values, str):
            epsilon_values = [float(e.strip()) for e in args.epsilon_values.split(',')]
        else:
            epsilon_values = args.epsilon_values
        
        return cls(
            dataset=args.dataset,
            num_clients=args.num_clients,
            num_rounds=args.num_rounds,
            client_participation_rate=args.client_participation_rate,
            epsilon_values=epsilon_values,
            delta=args.delta,
            noise_multiplier=args.noise_multiplier,
            clipping_norm=args.clipping_norm,
            batch_size=args.batch_size,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            momentum=args.momentum,
            model_type=args.model_type,
            iid=args.iid,
            save_dir=args.save_dir,
            plot_format=args.plot_format,
            random_seed=args.random_seed,
            device=args.device
        )
    
    @classmethod
    def get_parser(cls) -> argparse.ArgumentParser:
        """Get argument parser for command line configuration."""
        parser = argparse.ArgumentParser(description="FedDP with DPSGD Configuration")
        
        parser.add_argument("--dataset", type=str, default="mnist",
                          choices=["mnist", "cifar10", "binary"],
                          help="Dataset to use")
        parser.add_argument("--num_clients", type=int, default=10,
                          help="Number of federated clients")
        parser.add_argument("--num_rounds", type=int, default=50,
                          help="Number of federated rounds")
        parser.add_argument("--client_participation_rate", type=float, default=1.0,
                          help="Fraction of clients participating per round")
        parser.add_argument("--epsilon_values", type=str, default="0.5,1.0,2.0,5.0",
                          help="Comma-separated list of epsilon values to test")
        parser.add_argument("--delta", type=float, default=1e-5,
                          help="Delta parameter for differential privacy")
        parser.add_argument("--noise_multiplier", type=float, default=None,
                          help="Noise multiplier (if None, computed from epsilon)")
        parser.add_argument("--clipping_norm", type=float, default=1.0,
                          help="L2 norm clipping threshold")
        parser.add_argument("--batch_size", type=int, default=64,
                          help="Batch size for training")
        parser.add_argument("--local_epochs", type=int, default=5,
                          help="Number of local epochs per client per round")
        parser.add_argument("--learning_rate", type=float, default=0.01,
                          help="Learning rate")
        parser.add_argument("--momentum", type=float, default=0.9,
                          help="Momentum for SGD")
        parser.add_argument("--model_type", type=str, default=None,
                          choices=[None, "resnet", "cnn", "mlp"],
                          help="Model type (auto-selected if None)")
        parser.add_argument("--iid", action="store_true", default=True,
                          help="Use IID data distribution")
        parser.add_argument("--non_iid", dest="iid", action="store_false",
                          help="Use non-IID data distribution")
        parser.add_argument("--save_dir", type=str, default="results",
                          help="Directory to save results and plots")
        parser.add_argument("--plot_format", type=str, default="png",
                          help="Format for saving plots")
        parser.add_argument("--random_seed", type=int, default=42,
                          help="Random seed for reproducibility")
        parser.add_argument("--device", type=str, default="cuda",
                          choices=["cuda", "cpu"],
                          help="Device to use for training")
        
        return parser
    
    def get_model_type(self) -> str:
        """Get model type based on dataset if not explicitly set."""
        if self.model_type is not None:
            return self.model_type
        
        if self.dataset == "cifar10":
            return "resnet"
        elif self.dataset == "mnist":
            return "cnn"
        elif self.dataset == "binary":
            return "mlp"
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

