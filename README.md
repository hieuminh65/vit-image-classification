# Vision Transformer Image Classification (CIFAR-10)

Transformer-based image classification pipeline for the CIFAR-10 dataset.

## Architectures
- **Baseline ViT** (`models/vit.py`): Standard patch-based Vision Transformer.
- **Hybrid CNN+ViT** (`models/hybrid_vit.py`): Extended architecture utilizing a CNN feature extractor prior to the transformer encoder.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

The `main.py` entry point handles the training loop, dataset loading, and evaluation.

```bash
# Train baseline ViT
python main.py --model vit --epochs 100

# Train Hybrid CNN+ViT
python main.py --model hybrid --epochs 100

# Train both sequentially and generate comparison metrics
python main.py --model both --epochs 100
```

Results, including `.pth` weights, confusion matrices, and metrics, are stored in `results/`.

---

## Extending the Pipeline: Adding Custom Architectures

To integrate a new model into the training and evaluation pipeline, implement the following interface points:

### 1. Configuration (`config.py`)
Define a dataclass for your model's hyperparameters:
```python
@dataclass
class CustomModelConfig:
    model_name: str = "custom_model"
    img_size: int = 32
    in_channels: int = 3
    num_classes: int = 10
    hidden_dim: int = 128
```

### 2. Model Implementation (`models/`)
Create your `nn.Module` subclass. The `forward` pass must output logits of shape `(BatchSize, num_classes)`. Expose your module in `models/__init__.py`.

Provide a `from_config` method for instantiation:
```python
import torch.nn as nn

class CustomModel(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=128, num_classes=10):
        super().__init__()
        # ... layer definitions ...

    def forward(self, x):
        return x # Expected shape: (B, 10)

    @staticmethod
    def from_config(config):
        return CustomModel(
            in_channels=config.in_channels,
            hidden_dim=config.hidden_dim,
            num_classes=config.num_classes
        )
```

### 3. Registration (`main.py`)
Register the model in the CLI parser and model builder:
```python
# main.py: parse_args()
parser.add_argument("--model", type=str, default="both",
                    choices=["vit", "hybrid", "custom_model", "all"])

# main.py: build_model()
elif model_type == "custom_model":
    from config import CustomModelConfig
    config = CustomModelConfig(...)
    return CustomModel.from_config(config), config
```

The model can then be trained via `python main.py --model custom_model`.
