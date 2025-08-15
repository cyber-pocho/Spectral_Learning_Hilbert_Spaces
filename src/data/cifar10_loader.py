import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from typing import Tuple, Optional

class SpectralTransform: 
    """Custom transforms optimized for spectral learning"""

    def __init__(self, 
                 normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                 normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
                 ):
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
    def get_train_transform(self): 
        """training with data augmentation"""
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(self.normalize_mean, self.normalize_std)
        ])
    def get_test_transforms(self): 
        """testing without augmentation"""
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.normalize_mean, self.normalize_std)
        ])

def dataloaders_cifar10(
        data_root: str = './data',
        batch_size : int = 128,
        val_split: float = 0.1, 
        num_workers: int = 4, 
        pin_memory: bool = True, 
        download: bool = True, 
) -> Tuple[DataLoader, DataLoader, DataLoader]: 
    """
    Create CIFAR-10 train, validation, and test dataloaders
    
    Args:
        data_root: Root directory for data storage
        batch_size: Batch size for training
        val_split: Fraction of training data to use for validation
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        download: Whether to download the dataset if not present
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    spectral_transform = SpectralTransform()
    train_transform = spectral_transform.get_train_transform()
    test_transform = spectral_transform.get_test_transform()

    # load datasets

    train_dataset_full = torchvision.datasets.CIFAR10(
        root = data_root,
        train=True, 
        download=download,
        transform=test_transform,
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root, 
        train=False, 
        download=download, 
        transform=test_transform
    )

    #train/validation split
    train_size = int((1-val_split))*len(train_dataset_full)
    val_size = len(train_dataset_full) - train_size

    train_dataset, val_dataset = random_split(
        train_dataset_full, 
        [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    val_dataset.dataset = torchvision.datasets.CIFAR10(
        root = data_root, 
        train  = True,
        download=False, 
        transform=test_transform 
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=pin_memory, 
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader

def analyze_dataset_properties(train_loader: DataLoader): 
    """Analyze dataset properties for spectral learning optimization"""
    print("=== CIFAR-10 Dataset Analysis ===")

    data_batch, target_batch = next(iter(train_loader))