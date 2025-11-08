"""
Analysis and visualization functions for FedDP experiments.
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, List, Optional
from collections import defaultdict


class Analyzer:
    """Analyzer for FedDP experiments."""
    
    def __init__(self, save_dir: str = "results", plot_format: str = "png"):
        """
        Initialize analyzer.
        
        Args:
            save_dir: Directory to save plots
            plot_format: Format for saving plots (png, pdf, etc.)
        """
        self.save_dir = save_dir
        self.plot_format = plot_format
        os.makedirs(save_dir, exist_ok=True)
        
        # Style settings
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            try:
                plt.style.use('seaborn-darkgrid')
            except:
                plt.style.use('ggplot')
        self.colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    def plot_privacy_utility_tradeoff(self, results: Dict[str, Dict], 
                                     dataset_name: str = ""):
        """
        Plot privacy-utility tradeoff (epsilon vs accuracy).
        
        Args:
            results: Dictionary mapping epsilon values to result dictionaries
                Each result dict should have 'final_accuracy' and 'epsilon'
            dataset_name: Name of dataset for title
        """
        epsilons = sorted(results.keys())
        accuracies = [results[eps]['final_accuracy'] for eps in epsilons]
        
        plt.figure(figsize=(10, 6))
        plt.plot(epsilons, accuracies, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Epsilon (ε)', fontsize=12)
        plt.ylabel('Test Accuracy (%)', fontsize=12)
        plt.title(f'Privacy-Utility Tradeoff{f" - {dataset_name}" if dataset_name else ""}', 
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(self.save_dir, 
                               f'privacy_utility_tradeoff_{dataset_name}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_convergence(self, history: Dict, epsilon: float = None,
                        dataset_name: str = "", label: str = None):
        """
        Plot convergence over rounds (accuracy and loss).
        
        Args:
            history: Training history dictionary with 'round', 'accuracy', 'loss'
            epsilon: Epsilon value for label
            dataset_name: Name of dataset
            label: Custom label
        """
        rounds = history['round']
        accuracy = history['accuracy']
        loss = history['loss']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        ax1.plot(rounds, accuracy, linewidth=2, marker='o', markersize=4)
        ax1.set_xlabel('Round', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy Convergence', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Loss plot
        ax2.plot(rounds, loss, linewidth=2, marker='s', markersize=4, color='orange')
        ax2.set_xlabel('Round', fontsize=12)
        ax2.set_ylabel('Test Loss', fontsize=12)
        ax2.set_title('Loss Convergence', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Overall title
        title_label = label or (f"ε={epsilon}" if epsilon is not None else "")
        fig.suptitle(f'Convergence Analysis{f" - {dataset_name}" if dataset_name else ""} {title_label}',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        suffix = f"_{dataset_name}_{epsilon}" if epsilon else f"_{dataset_name}"
        filename = os.path.join(self.save_dir, f'convergence{suffix}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_multiple_convergence(self, histories: Dict[str, Dict],
                                 dataset_name: str = ""):
        """
        Plot convergence for multiple epsilon values.
        
        Args:
            histories: Dictionary mapping epsilon values to history dictionaries
            dataset_name: Name of dataset
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epsilons = sorted(histories.keys(), key=float)
        colors = plt.cm.viridis(np.linspace(0, 1, len(epsilons)))
        
        for eps, color in zip(epsilons, colors):
            history = histories[eps]
            rounds = history['round']
            accuracy = history['accuracy']
            loss = history['loss']
            
            ax1.plot(rounds, accuracy, label=f'ε={eps}', linewidth=2, color=color)
            ax2.plot(rounds, loss, label=f'ε={eps}', linewidth=2, color=color)
        
        ax1.set_xlabel('Round', fontsize=12)
        ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy Convergence', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Round', fontsize=12)
        ax2.set_ylabel('Test Loss', fontsize=12)
        ax2.set_title('Loss Convergence', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(f'Convergence Comparison{f" - {dataset_name}" if dataset_name else ""}',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.save_dir, 
                               f'convergence_comparison_{dataset_name}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_client_participation_impact(self, results: Dict[float, Dict],
                                        dataset_name: str = ""):
        """
        Plot impact of client participation rate.
        
        Args:
            results: Dictionary mapping participation rates to result dictionaries
            dataset_name: Name of dataset
        """
        participation_rates = sorted(results.keys())
        accuracies = [results[rate]['final_accuracy'] for rate in participation_rates]
        
        plt.figure(figsize=(10, 6))
        plt.plot(participation_rates, accuracies, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Client Participation Rate', fontsize=12)
        plt.ylabel('Test Accuracy (%)', fontsize=12)
        plt.title(f'Client Participation Impact{f" - {dataset_name}" if dataset_name else ""}',
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(self.save_dir,
                               f'client_participation_{dataset_name}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_noise_scale_effects(self, results: Dict[float, Dict],
                                 dataset_name: str = ""):
        """
        Plot effects of noise scale (noise multiplier) on accuracy.
        
        Args:
            results: Dictionary mapping noise multipliers to result dictionaries
            dataset_name: Name of dataset
        """
        noise_multipliers = sorted(results.keys())
        accuracies = [results[nm]['final_accuracy'] for nm in noise_multipliers]
        
        plt.figure(figsize=(10, 6))
        plt.plot(noise_multipliers, accuracies, marker='o', linewidth=2, markersize=8)
        plt.xlabel('Noise Multiplier (σ)', fontsize=12)
        plt.ylabel('Test Accuracy (%)', fontsize=12)
        plt.title(f'Noise Scale Effects{f" - {dataset_name}" if dataset_name else ""}',
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(self.save_dir,
                               f'noise_scale_effects_{dataset_name}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_dataset_comparison(self, results: Dict[str, Dict],
                               metric: str = 'final_accuracy'):
        """
        Plot comparison across different datasets.
        
        Args:
            results: Dictionary mapping dataset names to result dictionaries
            metric: Metric to compare ('final_accuracy' or 'final_loss')
        """
        datasets = list(results.keys())
        values = [results[ds][metric] for ds in datasets]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(datasets, values, color=self.colors[:len(datasets)])
        plt.xlabel('Dataset', fontsize=12)
        plt.ylabel('Test Accuracy (%)' if metric == 'final_accuracy' else 'Test Loss', 
                   fontsize=12)
        plt.title(f'Dataset Comparison - {metric.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.2f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        filename = os.path.join(self.save_dir,
                               f'dataset_comparison_{metric}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_epsilon_comparison_across_datasets(self, all_results: Dict[str, Dict[str, Dict]]):
        """
        Plot epsilon comparison across all datasets.
        
        Args:
            all_results: Nested dictionary: dataset_name -> epsilon -> results
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        datasets = list(all_results.keys())
        epsilons = sorted(set(
            eps for dataset_results in all_results.values()
            for eps in dataset_results.keys()
        ), key=float)
        
        x = np.arange(len(epsilons))
        width = 0.25
        
        for i, dataset in enumerate(datasets):
            accuracies = [
                all_results[dataset].get(eps, {}).get('final_accuracy', 0)
                for eps in epsilons
            ]
            offset = (i - len(datasets)/2 + 0.5) * width
            ax.bar(x + offset, accuracies, width, label=dataset, 
                  color=self.colors[i % len(self.colors)])
        
        ax.set_xlabel('Epsilon (ε)', fontsize=12)
        ax.set_ylabel('Test Accuracy (%)', fontsize=12)
        ax.set_title('Epsilon Comparison Across Datasets', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(epsilons)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = os.path.join(self.save_dir,
                               f'epsilon_comparison_all_datasets.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")
    
    def plot_privacy_spent_over_rounds(self, history: Dict, epsilon: float = None,
                                      dataset_name: str = ""):
        """
        Plot privacy spent over training rounds.
        
        Args:
            history: Training history with 'round' and 'privacy_spent'
            epsilon: Target epsilon
            dataset_name: Name of dataset
        """
        if 'privacy_spent' not in history or not history['privacy_spent']:
            print("No privacy spent data available for plotting")
            return
        
        rounds = history['round']
        privacy_spent = history['privacy_spent']
        
        plt.figure(figsize=(10, 6))
        plt.plot(rounds, privacy_spent, linewidth=2, marker='o', markersize=4)
        if epsilon:
            plt.axhline(y=epsilon, color='r', linestyle='--', 
                       label=f'Target ε={epsilon}', linewidth=2)
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Privacy Spent (ε)', fontsize=12)
        plt.title(f'Privacy Budget Consumption{f" - {dataset_name}" if dataset_name else ""}',
                 fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        suffix = f"_{dataset_name}_{epsilon}" if epsilon else f"_{dataset_name}"
        filename = os.path.join(self.save_dir,
                               f'privacy_spent{suffix}.{self.plot_format}')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")

