# FedDP with DPSGD Implementation

A comprehensive implementation of Federated Differential Privacy (FedDP) using Differentially Private Stochastic Gradient Descent (DPSGD).

## Features

- **Multiple Datasets**: Support for MNIST, CIFAR-10, and binary classification (Breast Cancer)
- **Multiple Models**: ResNet (CIFAR-10), CNN (MNIST), MLP (Binary)
- **Differential Privacy**: Full DPSGD implementation with privacy accounting
- **Federated Learning**: Complete federated averaging framework
- **Comprehensive Analysis**: Multiple visualization and analysis tools
- **Configurable Parameters**: Easy-to-configure experiment settings

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. The code will automatically download datasets (MNIST, CIFAR-10) on first run.

## Usage

### Basic Usage

Run all experiments with default settings:
```bash
python -m feddp_dpsgd.run
```

Or using the standalone script:
```bash
cd feddp_dpsgd
python run.py
```

### Command Line Arguments

Configure experiments using command line arguments:

```bash
python -m feddp_dpsgd.run \
    --dataset mnist \
    --num_clients 10 \
    --num_rounds 50 \
    --epsilon_values "0.5,1.0,2.0,5.0" \
    --batch_size 64 \
    --local_epochs 5 \
    --learning_rate 0.01 \
    --save_dir results
```

### Configuration Parameters

#### Dataset Parameters
- `--dataset`: Dataset to use (`mnist`, `cifar10`, `binary`)
- `--iid` / `--non_iid`: Data distribution (IID or non-IID)

#### Federated Learning Parameters
- `--num_clients`: Number of federated clients (default: 10)
- `--num_rounds`: Number of federated rounds (default: 50)
- `--client_participation_rate`: Fraction of clients per round (default: 1.0)
- `--local_epochs`: Local training epochs per client (default: 5)

#### Privacy Parameters
- `--epsilon_values`: Comma-separated epsilon values (default: "0.5,1.0,2.0,5.0")
- `--delta`: Delta parameter for (ε,δ)-DP (default: 1e-5)
- `--clipping_norm`: L2 gradient clipping threshold (default: 1.0)
- `--noise_multiplier`: Noise multiplier (if None, computed from epsilon)

#### Training Parameters
- `--batch_size`: Batch size (default: 64)
- `--learning_rate`: Learning rate (default: 0.01)
- `--momentum`: Momentum for SGD (default: 0.9)

#### Other Parameters
- `--save_dir`: Directory to save results (default: "results")
- `--plot_format`: Plot file format (default: "png")
- `--random_seed`: Random seed (default: 42)
- `--device`: Device to use (`cuda` or `cpu`, default: "cuda")

## Project Structure

```
feddp_dpsgd/
├── config.py          # Configuration management
├── dpsgd.py           # DPSGD optimizer implementation
├── federated.py       # Federated learning framework
├── feddp.py           # FedDP main algorithm
├── models.py          # Model architectures
├── datasets.py        # Dataset loaders and partitioning
├── analysis.py        # Analysis and plotting functions
├── train.py           # Main training script
├── run.py             # Standalone entry point
├── requirements.txt   # Dependencies
└── README.md          # This file
```

## Analysis and Plots

The implementation generates comprehensive analysis plots saved as PNG files:

1. **Privacy-Utility Tradeoff**: Epsilon vs accuracy for each dataset
2. **Convergence Analysis**: Accuracy and loss over rounds (individual and comparison)
3. **Privacy Budget Consumption**: Privacy spent over training rounds
4. **Cross-Dataset Comparisons**: Comparison across MNIST, CIFAR-10, and binary datasets
5. **Epsilon Comparison**: Epsilon effects across all datasets

All plots are saved in the `results/` directory (or specified `--save_dir`).

## How It Works

### DPSGD (Differentially Private SGD)
- Gradient clipping: L2 norm clipping to bound sensitivity
- Noise addition: Gaussian noise added to gradients
- Privacy accounting: RDP (Rényi Differential Privacy) accountant

### FedDP Algorithm
1. **Initialization**: Server initializes global model
2. **Client Selection**: Random selection of participating clients
3. **Local Training**: Each client trains locally with DPSGD
4. **Aggregation**: Server aggregates model updates using FedAvg
5. **Evaluation**: Global model evaluated on test set
6. **Repeat**: Steps 2-5 for specified number of rounds

### Privacy Composition
- Privacy budget tracked per client using RDP accountant
- Composition handled across federated rounds
- Global privacy guarantee maintained

## Example Results

The implementation will:
- Train models on MNIST, CIFAR-10, and binary datasets
- Test multiple epsilon values (0.5, 1.0, 2.0, 5.0 by default)
- Generate comprehensive analysis plots
- Save all results and visualizations

## Customization

### Adding New Datasets
1. Add dataset loader in `datasets.py`
2. Update `get_num_classes()` and `get_input_dim()` methods
3. Add appropriate model in `models.py` if needed

### Adding New Models
1. Implement model class in `models.py`
2. Add to `get_model()` factory function
3. Update `config.py` if needed

### Custom Analysis
Extend `Analyzer` class in `analysis.py` to add custom plots and metrics.

## Requirements

- Python 3.7+
- PyTorch 2.0+
- NumPy
- Matplotlib
- scikit-learn
- opacus (for privacy accounting)
- tqdm (for progress bars)

## Notes

- Training time depends on dataset, number of clients, and rounds
- GPU recommended for CIFAR-10 experiments
- Privacy accounting uses RDP (Rényi Differential Privacy)
- All plots are saved as high-resolution PNG files (300 DPI)

## License

This implementation is provided for research and educational purposes.

