"""
Evaluation module for model assessment and comparison.
Computes Accuracy, F1 Score, ROC-AUC, and generates visualizations.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

from data.dataset import CIFAR10_CLASSES


@torch.no_grad()
def get_predictions(model, test_loader, device):
    """
    Get all predictions and ground truth labels from the test set.

    Returns:
        all_labels: numpy array of true labels
        all_preds: numpy array of predicted labels
        all_probs: numpy array of predicted probabilities (for ROC-AUC)
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, preds = outputs.max(1)

        all_labels.append(labels.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)

    return all_labels, all_preds, all_probs


def compute_metrics(labels, preds, probs):
    """
    Compute classification metrics.

    Returns:
        dict with accuracy, f1_score, roc_auc
    """
    acc = accuracy_score(labels, preds) * 100
    f1 = f1_score(labels, preds, average='macro') * 100
    roc_auc = roc_auc_score(labels, probs, multi_class='ovr', average='macro') * 100

    return {
        "accuracy": round(acc, 2),
        "f1_score": round(f1, 2),
        "roc_auc": round(roc_auc, 2),
    }


def evaluate_model(model, test_loader, device, model_name="model", plot_dir="./results/plots"):
    """
    Full evaluation: compute metrics, print report, save confusion matrix.

    Args:
        model: Trained model.
        test_loader: Test data loader.
        device: torch device.
        model_name: Name for saving plots.
        plot_dir: Directory to save plots.

    Returns:
        metrics: Dict with accuracy, f1_score, roc_auc.
    """
    os.makedirs(plot_dir, exist_ok=True)

    # Get predictions
    labels, preds, probs = get_predictions(model, test_loader, device)

    # Compute metrics
    metrics = compute_metrics(labels, preds, probs)

    print(f"\n{'='*50}")
    print(f"Evaluation Results: {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"  F1 Score:  {metrics['f1_score']:.2f}%")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.2f}%")
    print(f"{'='*50}")

    # Classification report
    print(f"\nClassification Report ({model_name}):")
    print(classification_report(labels, preds, target_names=CIFAR10_CLASSES))

    # Plot confusion matrix
    plot_confusion_matrix(labels, preds, model_name, plot_dir)

    return metrics


def plot_confusion_matrix(labels, preds, model_name, plot_dir):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CIFAR10_CLASSES)),
        yticks=np.arange(len(CIFAR10_CLASSES)),
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ylabel='True Label',
        xlabel='Predicted Label',
        title=f'Confusion Matrix - {model_name}'
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    for i in range(len(CIFAR10_CLASSES)):
        for j in range(len(CIFAR10_CLASSES)):
            ax.text(j, i, f'{cm[i, j]}',
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > 0.5 else "black",
                    fontsize=8)

    fig.tight_layout()
    save_path = os.path.join(plot_dir, f'{model_name}_confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion matrix saved to: {save_path}")


def plot_training_curves(histories, model_names, plot_dir):
    """
    Plot training curves for one or more models.

    Args:
        histories: List of history dicts from training.
        model_names: List of model name strings.
        plot_dir: Directory to save plots.
    """
    os.makedirs(plot_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['#2196F3', '#FF5722']  # Blue for baseline, orange for improved

    for i, (history, name) in enumerate(zip(histories, model_names)):
        epochs = range(1, len(history['train_loss']) + 1)
        color = colors[i % len(colors)]

        # Training & Validation Loss
        axes[0].plot(epochs, history['train_loss'], '-', color=color, alpha=0.7, label=f'{name} (train)')
        axes[0].plot(epochs, history['val_loss'], '--', color=color, label=f'{name} (val)')

        # Training & Validation Accuracy
        axes[1].plot(epochs, history['train_acc'], '-', color=color, alpha=0.7, label=f'{name} (train)')
        axes[1].plot(epochs, history['val_acc'], '--', color=color, label=f'{name} (val)')

        # Learning Rate
        axes[2].plot(epochs, history['lr'], '-', color=color, label=name)

    axes[0].set_title('Loss over Epochs', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Accuracy over Epochs', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title('Learning Rate Schedule', fontsize=13)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle('Training Curves Comparison', fontsize=15, fontweight='bold')
    fig.tight_layout()

    save_path = os.path.join(plot_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to: {save_path}")


def plot_metrics_comparison(metrics_dict, plot_dir):
    """
    Bar chart comparing metrics between models.

    Args:
        metrics_dict: Dict mapping model_name -> metrics dict.
        plot_dir: Directory to save plots.
    """
    os.makedirs(plot_dir, exist_ok=True)

    model_names = list(metrics_dict.keys())
    metric_names = ['accuracy', 'f1_score', 'roc_auc']
    metric_labels = ['Accuracy (%)', 'F1 Score (%)', 'ROC-AUC (%)']

    x = np.arange(len(metric_names))
    width = 0.3
    colors = ['#2196F3', '#FF5722']

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, name in enumerate(model_names):
        values = [metrics_dict[name][m] for m in metric_names]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colors[i % len(colors)], alpha=0.85)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(True, axis='y', alpha=0.3)

    fig.tight_layout()
    save_path = os.path.join(plot_dir, 'metrics_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Metrics comparison saved to: {save_path}")


def save_results(metrics_dict, histories, model_names, results_dir):
    """Save all results to JSON."""
    os.makedirs(results_dir, exist_ok=True)

    results = {}
    for name in model_names:
        results[name] = {
            "metrics": metrics_dict[name],
            "best_val_acc": max(histories[name]["val_acc"]) if name in histories else None,
        }

    save_path = os.path.join(results_dir, 'results.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {save_path}")
