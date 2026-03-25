"""
Training pipeline for ViT image classification models.
Supports AdamW optimizer with cosine annealing LR scheduler and warmup.
"""

import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for training stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Track metrics
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def validate(model, test_loader, criterion, device):
    """Evaluate model on test set and return average loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def create_optimizer_and_scheduler(model, train_config, steps_per_epoch):
    """Create AdamW optimizer with cosine annealing + linear warmup."""
    optimizer = AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    # Linear warmup scheduler
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=train_config.warmup_epochs,
    )

    # Cosine annealing after warmup
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=train_config.epochs - train_config.warmup_epochs,
        eta_min=1e-6,
    )

    # Combine: warmup then cosine
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[train_config.warmup_epochs],
    )

    return optimizer, scheduler


def train_model(model, train_loader, test_loader, train_config, device, model_name="model"):
    """
    Full training loop with logging, checkpointing, and history tracking.

    Args:
        model: The model to train.
        train_loader: Training data loader.
        test_loader: Test/validation data loader.
        train_config: TrainConfig with hyperparameters.
        device: torch device.
        model_name: Name for saving checkpoints and logs.

    Returns:
        history: Dict with training metrics over epochs.
    """
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {model_name}")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Loss function with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=train_config.label_smoothing)

    # Optimizer and scheduler
    optimizer, scheduler = create_optimizer_and_scheduler(
        model, train_config, len(train_loader)
    )

    # Create checkpoint directory
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_epoch = 0

    print(f"\nStarting training for {train_config.epochs} epochs...")
    print(f"{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>9} {'LR':>10} {'Time':>7}")
    print("-" * 75)

    for epoch in range(1, train_config.epochs + 1):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validate
        val_loss, val_acc = validate(model, test_loader, criterion, device)

        # Step scheduler
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - start_time

        # Log
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # Print progress
        print(
            f"{epoch:>6d} {train_loss:>11.4f} {train_acc:>9.2f}% "
            f"{val_loss:>10.4f} {val_acc:>8.2f}% {current_lr:>10.6f} {epoch_time:>6.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            checkpoint_path = os.path.join(
                train_config.checkpoint_dir, f"{model_name}_best.pth"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, checkpoint_path)

    print(f"\nTraining complete!")
    print(f"  Best validation accuracy: {best_val_acc:.2f}% (epoch {best_epoch})")

    return history
