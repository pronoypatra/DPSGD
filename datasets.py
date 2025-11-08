"""
Dataset loaders and federated data partitioning.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import datasets, transforms
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple
import random


class FederatedDataset:
    """Manages federated data partitioning."""
    
    def __init__(self, dataset_name: str, num_clients: int, iid: bool = True, 
                 batch_size: int = 64, random_seed: int = 42):
        self.dataset_name = dataset_name
        self.num_clients = num_clients
        self.iid = iid
        self.batch_size = batch_size
        self.random_seed = random_seed
        
        # Set random seeds
        np.random.seed(random_seed)
        random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        self.train_data, self.test_data = self._load_dataset()
        self.client_datasets = self._partition_data()
    
    def _load_dataset(self) -> Tuple[Dataset, Dataset]:
        """Load the specified dataset."""
        if self.dataset_name == "mnist":
            return self._load_mnist()
        elif self.dataset_name == "cifar10":
            return self._load_cifar10()
        elif self.dataset_name == "binary":
            return self._load_binary()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _load_mnist(self) -> Tuple[Dataset, Dataset]:
        """Load MNIST dataset."""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )
        
        return train_dataset, test_dataset
    
    def _load_cifar10(self) -> Tuple[Dataset, Dataset]:
        """Load CIFAR-10 dataset."""
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train
        )
        test_dataset = datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test
        )
        
        return train_dataset, test_dataset
    
    def _load_binary(self) -> Tuple[Dataset, Dataset]:
        """Load binary classification dataset (Breast Cancer)."""
        data, labels = load_breast_cancer(return_X_y=True)
        
        # Normalize features
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
        
        # Convert to tensors
        X = torch.FloatTensor(data)
        y = torch.LongTensor(labels)
        
        # Split into train and test (80-20)
        n_samples = len(X)
        n_train = int(0.8 * n_samples)
        indices = np.random.permutation(n_samples)
        train_indices = indices[:n_train]
        test_indices = indices[n_train:]
        
        train_dataset = TensorDataset(X[train_indices], y[train_indices])
        test_dataset = TensorDataset(X[test_indices], y[test_indices])
        
        return train_dataset, test_dataset
    
    def _partition_data(self) -> List[Dataset]:
        """Partition data among clients."""
        if self.iid:
            return self._partition_iid()
        else:
            return self._partition_non_iid()
    
    def _partition_iid(self) -> List[Dataset]:
        """IID data partitioning - random shuffle and split."""
        if isinstance(self.train_data, TensorDataset):
            # For binary dataset
            X, y = self.train_data.tensors
            indices = np.random.permutation(len(X))
            client_indices = np.array_split(indices, self.num_clients)
            
            client_datasets = []
            for idx in client_indices:
                client_datasets.append(TensorDataset(X[idx], y[idx]))
            return client_datasets
        else:
            # For MNIST/CIFAR-10
            indices = np.random.permutation(len(self.train_data))
            client_indices = np.array_split(indices, self.num_clients)
            
            client_datasets = []
            for idx in client_indices:
                client_datasets.append(torch.utils.data.Subset(self.train_data, idx))
            return client_datasets
    
    def _partition_non_iid(self) -> List[Dataset]:
        """Non-IID data partitioning - sort by label and distribute."""
        if isinstance(self.train_data, TensorDataset):
            # For binary dataset
            X, y = self.train_data.tensors
            # Sort by label
            sorted_indices = np.argsort(y.numpy())
            # Distribute sorted indices among clients
            client_indices = np.array_split(sorted_indices, self.num_clients)
            
            client_datasets = []
            for idx in client_indices:
                client_datasets.append(TensorDataset(X[idx], y[idx]))
            return client_datasets
        else:
            # For MNIST/CIFAR-10 - sort by label
            labels = np.array([self.train_data[i][1] for i in range(len(self.train_data))])
            sorted_indices = np.argsort(labels)
            # Distribute sorted indices among clients
            client_indices = np.array_split(sorted_indices, self.num_clients)
            
            client_datasets = []
            for idx in client_indices:
                client_datasets.append(torch.utils.data.Subset(self.train_data, idx))
            return client_datasets
    
    def get_client_dataloader(self, client_id: int) -> DataLoader:
        """Get DataLoader for a specific client."""
        # Ensure batch size doesn't exceed dataset size
        dataset_size = len(self.client_datasets[client_id])
        effective_batch_size = min(self.batch_size, max(1, dataset_size))
        
        return DataLoader(
            self.client_datasets[client_id],
            batch_size=effective_batch_size,
            shuffle=True
        )
    
    def get_test_dataloader(self) -> DataLoader:
        """Get DataLoader for test set."""
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            shuffle=False
        )
    
    def get_input_dim(self) -> int:
        """Get input dimension for the dataset."""
        if self.dataset_name == "binary":
            if isinstance(self.train_data, TensorDataset):
                return self.train_data.tensors[0].shape[1]
        return None
    
    def get_num_classes(self) -> int:
        """Get number of classes for the dataset."""
        if self.dataset_name == "mnist" or self.dataset_name == "cifar10":
            return 10
        elif self.dataset_name == "binary":
            return 2
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")

