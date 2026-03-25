"""
Configuration module for ViT image classification experiments.
Defines hyperparameters for baseline ViT and hybrid CNN+ViT models.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    """Data loading and augmentation configuration."""
    dataset: str = "cifar10"
    data_dir: str = "./data/cifar10"
    batch_size: int = 128
    num_workers: int = 4
    # CIFAR-10 normalization statistics
    mean: tuple = (0.4914, 0.4822, 0.4465)
    std: tuple = (0.2470, 0.2435, 0.2616)


@dataclass
class ViTConfig:
    """Configuration for the baseline Vision Transformer."""
    model_name: str = "vit"
    img_size: int = 32
    in_channels: int = 3
    patch_size: int = 4
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    mlp_dim: int = 512
    num_classes: int = 10
    dropout: float = 0.1
    attn_dropout: float = 0.0


@dataclass
class HybridViTConfig:
    """Configuration for the improved Hybrid CNN + ViT model."""
    model_name: str = "hybrid"
    img_size: int = 32
    in_channels: int = 3
    # CNN feature extractor settings
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    cnn_kernel_size: int = 3
    # Transformer settings (applied after CNN)
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    mlp_dim: int = 512
    num_classes: int = 10
    dropout: float = 0.1
    attn_dropout: float = 0.0


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    label_smoothing: float = 0.1
    # Directories
    checkpoint_dir: str = "./results/checkpoints"
    plot_dir: str = "./results/plots"
    results_dir: str = "./results"
