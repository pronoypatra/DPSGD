"""
Main training script for FedDP with DPSGD.
"""
import torch
import torch.nn as nn
import os
import sys
from typing import Dict, List
import numpy as np

try:
    from .config import Config
    from .datasets import FederatedDataset
    from .models import get_model
    from .federated import Client, Server
    from .feddp import FedDP
    from .analysis import Analyzer
except ImportError:
    # For direct execution
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import Config
    from datasets import FederatedDataset
    from models import get_model
    from federated import Client, Server
    from feddp import FedDP
    from analysis import Analyzer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_experiment(config: Config, dataset_name: str = None) -> Dict:
    """
    Run a complete FedDP experiment.
    
    Args:
        config: Configuration object
        dataset_name: Override dataset name from config
        
    Returns:
        Dictionary with all results
    """
    if dataset_name:
        config.dataset = dataset_name
    
    print(f"\n{'='*60}")
    print(f"Running FedDP Experiment: {config.dataset.upper()}")
    print(f"{'='*60}\n")
    
    # Set random seed
    set_seed(config.random_seed)
    
    # Set device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load and partition dataset
    print("Loading and partitioning dataset...")
    fed_dataset = FederatedDataset(
        dataset_name=config.dataset,
        num_clients=config.num_clients,
        iid=config.iid,
        batch_size=config.batch_size,
        random_seed=config.random_seed
    )
    
    test_loader = fed_dataset.get_test_dataloader()
    num_classes = fed_dataset.get_num_classes()
    input_dim = fed_dataset.get_input_dim()
    
    print(f"Dataset: {config.dataset}")
    print(f"Number of clients: {config.num_clients}")
    print(f"Number of classes: {num_classes}")
    print(f"Test set size: {len(test_loader.dataset)}")
    
    # Initialize model
    model_type = config.get_model_type()
    print(f"Model type: {model_type}")
    
    model_kwargs = {'num_classes': num_classes}
    if input_dim:
        model_kwargs['input_dim'] = input_dim
    
    model = get_model(model_type, config.dataset, **model_kwargs)
    model = model.to(device)
    
    # Initialize server
    server = Server(model, device)
    
    # Initialize clients
    clients = []
    for i in range(config.num_clients):
        client_dataloader = fed_dataset.get_client_dataloader(i)
        client = Client(i, client_dataloader, device)
        clients.append(client)
        print(f"Client {i}: {client.get_dataset_size()} samples")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Initialize FedDP
    feddp = FedDP(server, clients, test_loader, criterion, config)
    
    # Run experiments for different epsilon values
    all_results = {}
    all_histories = {}
    
    print(f"\nTesting {len(config.epsilon_values)} epsilon values: {config.epsilon_values}\n")
    
    for epsilon in config.epsilon_values:
        print(f"\n{'─'*60}")
        print(f"Training with ε = {epsilon}")
        print(f"{'─'*60}")
        
        # Train with this epsilon
        result = feddp.train(epsilon=epsilon, verbose=True)
        
        all_results[epsilon] = result
        all_histories[epsilon] = feddp.get_history()
        
        print(f"\nFinal Accuracy: {result['final_accuracy']:.2f}%")
        print(f"Final Loss: {result['final_loss']:.4f}")
        print(f"Noise Multiplier: {result['noise_multiplier']:.4f}")
    
    return {
        'config': config,
        'results': all_results,
        'histories': all_histories,
        'dataset_name': config.dataset
    }


def run_all_analyses(experiment_results: Dict, analyzer: Analyzer):
    """
    Run all analysis and generate plots.
    
    Args:
        experiment_results: Results from run_experiment
        analyzer: Analyzer instance
    """
    dataset_name = experiment_results['dataset_name']
    results = experiment_results['results']
    histories = experiment_results['histories']
    
    print(f"\n{'='*60}")
    print(f"Generating Analysis Plots for {dataset_name.upper()}")
    print(f"{'='*60}\n")
    
    # 1. Privacy-utility tradeoff
    print("1. Privacy-Utility Tradeoff...")
    analyzer.plot_privacy_utility_tradeoff(results, dataset_name)
    
    # 2. Convergence for each epsilon
    print("\n2. Convergence Analysis (individual)...")
    for epsilon, history in histories.items():
        analyzer.plot_convergence(history, epsilon=epsilon, dataset_name=dataset_name)
    
    # 3. Multiple convergence comparison
    print("\n3. Convergence Comparison (all epsilons)...")
    analyzer.plot_multiple_convergence(histories, dataset_name)
    
    # 4. Privacy spent over rounds
    print("\n4. Privacy Budget Consumption...")
    for epsilon, history in histories.items():
        analyzer.plot_privacy_spent_over_rounds(history, epsilon=epsilon, 
                                               dataset_name=dataset_name)
    
    print(f"\nAll plots saved to: {analyzer.save_dir}")


def main():
    """Main entry point."""
    import argparse
    
    # Parse arguments
    parser = Config.get_parser()
    args = parser.parse_args()
    config = Config.from_args(args)
    
    # Create save directory
    os.makedirs(config.save_dir, exist_ok=True)
    
    # Initialize analyzer
    analyzer = Analyzer(save_dir=config.save_dir, plot_format=config.plot_format)
    
    # Run experiments for all datasets
    all_dataset_results = {}
    
    datasets_to_run = ["mnist", "cifar10", "binary"]
    
    for dataset in datasets_to_run:
        try:
            # Update config for this dataset
            config.dataset = dataset
            config.model_type = None  # Auto-select
            
            # Run experiment
            experiment_results = run_experiment(config, dataset_name=dataset)
            all_dataset_results[dataset] = experiment_results
            
            # Run analyses for this dataset
            run_all_analyses(experiment_results, analyzer)
            
        except Exception as e:
            print(f"\nError running experiment for {dataset}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Cross-dataset comparisons
    if len(all_dataset_results) > 1:
        print(f"\n{'='*60}")
        print("Generating Cross-Dataset Comparisons")
        print(f"{'='*60}\n")
        
        # Prepare data for cross-dataset comparison
        epsilon_results = {}
        for dataset, exp_results in all_dataset_results.items():
            epsilon_results[dataset] = exp_results['results']
        
        # Epsilon comparison across datasets
        print("Epsilon Comparison Across Datasets...")
        analyzer.plot_epsilon_comparison_across_datasets(epsilon_results)
        
        # Dataset comparison for each epsilon
        for epsilon in config.epsilon_values:
            dataset_comparison = {}
            for dataset, exp_results in all_dataset_results.items():
                if epsilon in exp_results['results']:
                    dataset_comparison[dataset] = exp_results['results'][epsilon]
            
            if dataset_comparison:
                print(f"Dataset Comparison for ε={epsilon}...")
                analyzer.plot_dataset_comparison(dataset_comparison, metric='final_accuracy')
    
    print(f"\n{'='*60}")
    print("All experiments completed!")
    print(f"Results saved to: {config.save_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

