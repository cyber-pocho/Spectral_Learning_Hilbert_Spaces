"""
CIFAR-10 Dataset Loader for Spectral Learning
Handles data loading, preprocessing, and train/val/test splits
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
from typing import Tuple, Dict, Optional
import os

class CIFAR10DataLoader:
    """
    CIFAR-10 data loader optimized for spectral learning models
    """
    
    def __init__(
        self,
        data_dir: str = "./data",
        batch_size: int = 128,
        num_workers: int = 4,
        val_split: float = 0.1,
        normalize: bool = True,
        augment: bool = True,
        pin_memory: bool = True
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.normalize = normalize
        self.augment = augment
        self.pin_memory = pin_memory
        
        # CIFAR-10 statistics
        self.mean = (0.4914, 0.4822, 0.4465)
        self.std = (0.2023, 0.1994, 0.2010)
        
        self._setup_transforms()
        self._load_datasets()
    
    def _setup_transforms(self):
        """Setup data transforms for train/val/test"""
        
        # Base transforms
        base_transforms = []
        if self.normalize:
            base_transforms.append(transforms.Normalize(self.mean, self.std))
        
        # Training transforms with augmentation
        train_transforms = [transforms.ToTensor()]
        if self.augment:
            train_transforms.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop(32, padding=4),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            ])
        train_transforms.extend(base_transforms)
        
        # Test transforms (no augmentation)
        test_transforms = [transforms.ToTensor()] + base_transforms
        
        self.train_transform = transforms.Compose(train_transforms)
        self.test_transform = transforms.Compose(test_transforms)
    
    def _load_datasets(self):
        """Load CIFAR-10 datasets"""
        
        # Download and load training set
        train_dataset_full = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.train_transform
        )
        
        # Download and load test set
        self.test_dataset = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=False,
            download=True,
            transform=self.test_transform
        )
        
        # Split training set into train and validation
        train_size = int((1 - self.val_split) * len(train_dataset_full))
        val_size = len(train_dataset_full) - train_size
        
        self.train_dataset, val_dataset = random_split(
            train_dataset_full, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42)  # For reproducibility
        )
        
        # Create validation dataset with test transforms (no augmentation)
        val_dataset_clean = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=False,
            transform=self.test_transform
        )
        
        # Get validation indices
        val_indices = val_dataset.indices
        self.val_dataset = torch.utils.data.Subset(val_dataset_clean, val_indices)
    
    def get_dataloaders(self) -> Dict[str, DataLoader]:
        """Return train/val/test dataloaders"""
        
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True  # Important for spectral operations
        )
        
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False
        )
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }
    
    def get_class_names(self) -> list:
        """Return CIFAR-10 class names"""
        return ['airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck']
    
    def get_dataset_info(self) -> dict:
        """Return dataset statistics"""
        return {
            'num_classes': 10,
            'input_shape': (3, 32, 32),
            'train_samples': len(self.train_dataset),
            'val_samples': len(self.val_dataset),
            'test_samples': len(self.test_dataset),
            'mean': self.mean,
            'std': self.std,
            'class_names': self.get_class_names()
        }

def optimize_batch_size_for_spectral(model, device='cuda', max_batch_size=512):
    """
    Find optimal batch size for spectral operations to maximize GPU utilization
    """
    model.to(device)
    model.eval()
    
    optimal_batch_size = 32
    max_memory_used = 0
    
    for batch_size in [32, 64, 128, 256, 512]:
        if batch_size > max_batch_size:
            break
            
        try:
            # Create dummy batch
            dummy_input = torch.randn(batch_size, 3, 32, 32).to(device)
            
            # Clear cache
            torch.cuda.empty_cache()
            
            # Forward pass
            with torch.no_grad():
                _ = model(dummy_input)
            
            # Check memory usage
            memory_used = torch.cuda.max_memory_allocated()
            
            if memory_used < torch.cuda.get_device_properties(0).total_memory * 0.8:
                optimal_batch_size = batch_size
                max_memory_used = memory_used
            else:
                break
                
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                break
            else:
                raise e
    
    print(f"Optimal batch size: {optimal_batch_size}")
    print(f"Memory usage: {max_memory_used / 1024**3:.2f} GB")
    
    return optimal_batch_size

if __name__ == "__main__":
    data_loader = CIFAR10DataLoader(batch_size=64, val_split=0.1)
    dataloaders = data_loader.get_dataloaders()
    
    print("Dataset Info:")
    info = data_loader.get_dataset_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    print(f"\nDataloader Sizes:")
    for split, loader in dataloaders.items():
        print(f"  {split}: {len(loader)} batches")
    
    train_loader = dataloaders['train']
    batch = next(iter(train_loader))
    images, labels = batch
    
    print(f"\nSample Batch:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Image range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"  Unique labels: {sorted(labels.unique().tolist())}")