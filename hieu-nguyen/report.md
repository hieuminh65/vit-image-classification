# ViT Image Classification — Results Report

## Project Overview

Implemented a complete Vision Transformer image classification pipeline on CIFAR-10 with two architectures:
1. **Baseline ViT** — standard patch-based Vision Transformer
2. **Hybrid CNN+ViT** — CNN feature extractor + transformer encoder (proposed improvement)

## Project Structure

```
vit-image-classification/
├── config.py          # Hyperparameter configs (dataclasses)
├── main.py            # CLI entry point (--model vit|hybrid|both)
├── train.py           # Training loop, AdamW + cosine LR w/ warmup
├── evaluate.py        # Metrics, confusion matrices, comparison plots
├── requirements.txt
├── data/
│   └── dataset.py     # CIFAR-10 loading + augmentation pipeline
├── models/
│   ├── vit.py         # Baseline ViT (3.2M params)
│   └── hybrid_vit.py  # Hybrid CNN+ViT (3.6M params)
└── results/
    ├── results.json
    ├── checkpoints/    # Best model weights
    └── plots/          # All visualizations
```

## Model Architectures

| Component | Baseline ViT | Hybrid CNN+ViT |
|-----------|-------------|----------------|
| Input processing | Raw patches (4×4) | CNN feature extractor → transformer |
| CNN blocks | — | 3 conv blocks (64→128→256 channels) |
| Patch sequence | 64 patches | 64 feature regions |
| Embed dim | 256 | 256 |
| Transformer layers | 6 | 6 |
| Attention heads | 8 | 8 |
| Parameters | 3,195,146 | 3,620,106 |

## Training Configuration

- **Optimizer**: AdamW (lr=1e-3, weight_decay=0.05)
- **Schedule**: Linear warmup (10 epochs) → Cosine annealing
- **Augmentation**: RandomCrop(32,pad=4), HorizontalFlip, ColorJitter
- **Label smoothing**: 0.1
- **Epochs**: 100, **Batch size**: 128
- **GPU**: NVIDIA RTX 3090

---

## Results

### Final Metrics Comparison

| Metric | ViT (Baseline) | Hybrid (Improved) | Difference |
|--------|:--------------:|:-----------------:|:----------:|
| **Accuracy** | 85.43% | **88.35%** | **+2.92%** |
| **F1 Score** | 85.37% | **88.34%** | **+2.97%** |
| **ROC-AUC** | 98.03% | 97.81% | -0.22% |

> The hybrid CNN+ViT model outperforms the baseline ViT by **+2.92% accuracy** and **+2.97% F1 score**, confirming the hypothesis that a CNN feature extractor improves ViT performance on small image datasets.

### Metrics Comparison Chart

![Metrics comparison between baseline ViT and hybrid CNN+ViT](../results/plots/metrics_comparison.png)

### Training Curves

![Training loss, accuracy, and learning rate over 100 epochs](../results/plots/training_curves.png)

### Per-Class Performance

**Baseline ViT:**

| Class | Precision | Recall | F1 |
|-------|:---------:|:------:|:--:|
| airplane | 0.85 | 0.88 | 0.87 |
| automobile | 0.91 | 0.93 | 0.92 |
| bird | 0.86 | 0.79 | 0.82 |
| cat | 0.74 | 0.70 | 0.72 |
| deer | 0.85 | 0.83 | 0.84 |
| dog | 0.78 | 0.79 | 0.78 |
| frog | 0.91 | 0.89 | 0.90 |
| horse | 0.84 | 0.91 | 0.88 |
| ship | 0.91 | 0.91 | 0.91 |
| truck | 0.89 | 0.91 | 0.90 |

**Hybrid CNN+ViT:**

| Class | Precision | Recall | F1 |
|-------|:---------:|:------:|:--:|
| airplane | 0.89 | 0.90 | 0.89 |
| automobile | 0.94 | 0.95 | 0.95 |
| bird | 0.84 | 0.85 | 0.85 |
| cat | 0.78 | 0.74 | 0.76 |
| deer | 0.89 | 0.87 | 0.88 |
| dog | 0.79 | 0.84 | 0.81 |
| frog | 0.92 | 0.93 | 0.92 |
| horse | 0.93 | 0.89 | 0.91 |
| ship | 0.94 | 0.93 | 0.93 |
| truck | 0.91 | 0.93 | 0.92 |

### Confusion Matrices

**Baseline ViT:**

![ViT Baseline Confusion Matrix](../results/plots/vit_confusion_matrix.png)

**Hybrid CNN+ViT:**

![Hybrid CNN+ViT Confusion Matrix](../results/plots/hybrid_confusion_matrix.png)

## Key Findings

1. **Hybrid model converges faster** — reached higher accuracy in fewer epochs
2. **Biggest improvements**: automobile (+3%), bird (+3%), deer (+4%), horse (+3%)
3. **Cat/dog** remain the hardest classes for both models (visually similar)
4. **ROC-AUC** is very high for both (~98%), showing strong class separability

## How to Run

```bash
# Train both models and compare
python main.py --model both --epochs 100

# Train only baseline ViT
python main.py --model vit --epochs 100

# Train only hybrid model
python main.py --model hybrid --epochs 100

# Quick test (2 epochs)
python main.py --model both --epochs 2 --batch_size 64
```
