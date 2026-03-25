"""
Main entry point for ViT image classification experiments.

Usage:
    # Train baseline ViT
    python main.py --model vit --epochs 100

    # Train hybrid CNN+ViT
    python main.py --model hybrid --epochs 100

    # Train both and compare
    python main.py --model both --epochs 100

    # Quick smoke test
    python main.py --model both --epochs 2 --batch_size 64
"""

import argparse
import os
import json
import torch

from config import DataConfig, ViTConfig, HybridViTConfig, TrainConfig
from data.dataset import get_dataloaders
from models.vit import ViT
from models.hybrid_vit import HybridViT
from train import train_model
from evaluate import (
    evaluate_model,
    plot_training_curves,
    plot_metrics_comparison,
    save_results,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vision Transformer Image Classification on CIFAR-10"
    )
    parser.add_argument(
        "--model", type=str, default="both",
        choices=["vit", "hybrid", "both"],
        help="Model to train: 'vit' (baseline), 'hybrid' (improved), or 'both' (default: both)"
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--embed_dim", type=int, default=256, help="Embedding dimension (default: 256)")
    parser.add_argument("--num_heads", type=int, default=8, help="Number of attention heads (default: 8)")
    parser.add_argument("--num_layers", type=int, default=6, help="Number of transformer layers (default: 6)")
    parser.add_argument("--patch_size", type=int, default=4, help="Patch size for ViT (default: 4)")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate (default: 0.1)")
    parser.add_argument("--device", type=str, default=None, help="Device: 'cuda' or 'cpu' (auto-detect)")
    return parser.parse_args()


def build_model(model_type, args):
    """Build model from command-line arguments."""
    if model_type == "vit":
        config = ViTConfig(
            patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
        model = ViT.from_config(config)
        return model, config
    elif model_type == "hybrid":
        config = HybridViTConfig(
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
        model = HybridViT.from_config(config)
        return model, config
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_experiment(model_type, args, train_loader, test_loader, train_config, device):
    """Run a single training + evaluation experiment."""
    print(f"\n{'='*60}")
    print(f"  Experiment: {model_type.upper()}")
    print(f"{'='*60}")

    # Build model
    model, model_config = build_model(model_type, args)
    print(f"\nModel configuration:")
    for key, val in vars(model_config).items():
        print(f"  {key}: {val}")

    # Train
    history = train_model(
        model, train_loader, test_loader, train_config, device,
        model_name=model_type
    )

    # Load best checkpoint for evaluation
    checkpoint_path = os.path.join(train_config.checkpoint_dir, f"{model_type}_best.pth")
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"\nLoaded best checkpoint from epoch {checkpoint['epoch']} "
              f"(val_acc: {checkpoint['val_acc']:.2f}%)")

    # Evaluate
    metrics = evaluate_model(
        model, test_loader, device,
        model_name=model_type,
        plot_dir=train_config.plot_dir
    )

    return history, metrics


def main():
    args = parse_args()

    # Device setup
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Data configuration
    data_config = DataConfig(batch_size=args.batch_size)
    train_loader, test_loader = get_dataloaders(data_config)

    # Training configuration
    train_config = TrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
    )

    # Determine which models to train
    if args.model == "both":
        model_types = ["vit", "hybrid"]
    else:
        model_types = [args.model]

    # Run experiments
    all_histories = {}
    all_metrics = {}

    for model_type in model_types:
        history, metrics = run_experiment(
            model_type, args, train_loader, test_loader, train_config, device
        )
        all_histories[model_type] = history
        all_metrics[model_type] = metrics

    # Generate comparison plots if both models were trained
    if len(model_types) > 1:
        print(f"\n{'='*60}")
        print(f"  Generating Comparison Plots")
        print(f"{'='*60}")

        plot_training_curves(
            [all_histories[m] for m in model_types],
            model_types,
            train_config.plot_dir,
        )
        plot_metrics_comparison(all_metrics, train_config.plot_dir)

    # Save results
    save_results(all_metrics, all_histories, model_types, train_config.results_dir)

    # Final summary
    print(f"\n{'='*60}")
    print(f"  Final Summary")
    print(f"{'='*60}")
    for name in model_types:
        m = all_metrics[name]
        print(f"\n  {name.upper()}:")
        print(f"    Accuracy:  {m['accuracy']:.2f}%")
        print(f"    F1 Score:  {m['f1_score']:.2f}%")
        print(f"    ROC-AUC:   {m['roc_auc']:.2f}%")

    if len(model_types) > 1:
        acc_diff = all_metrics['hybrid']['accuracy'] - all_metrics['vit']['accuracy']
        print(f"\n  Hybrid vs ViT accuracy difference: {acc_diff:+.2f}%")

    print(f"\nResults saved to: {train_config.results_dir}")
    print(f"Plots saved to:   {train_config.plot_dir}")


if __name__ == "__main__":
    main()
