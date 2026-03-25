"""
CIFAR-10 dataset loading and preprocessing pipeline.
Provides training augmentations and test transforms with proper normalization.
"""

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import DataConfig


# CIFAR-10 class names
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_train_transforms(config: DataConfig):
    """Training transforms with data augmentation."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.mean, std=config.std),
    ])


def get_test_transforms(config: DataConfig):
    """Test transforms (normalization only)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=config.mean, std=config.std),
    ])


def get_dataloaders(config: DataConfig):
    """
    Create CIFAR-10 train and test DataLoaders.

    Args:
        config: DataConfig with dataset parameters.

    Returns:
        train_loader, test_loader: PyTorch DataLoader instances.
    """
    train_transform = get_train_transforms(config)
    test_transform = get_test_transforms(config)

    train_dataset = torchvision.datasets.CIFAR10(
        root=config.data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=config.data_dir,
        train=False,
        download=True,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    print(f"Dataset: CIFAR-10")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Test samples:     {len(test_dataset)}")
    print(f"  Batch size:       {config.batch_size}")
    print(f"  Classes:          {CIFAR10_CLASSES}")

    return train_loader, test_loader
