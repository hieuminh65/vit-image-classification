"""
Hybrid CNN + Vision Transformer for image classification.

Architecture:
    Image → CNN Feature Extractor → Flatten to Patch Sequence
    → [CLS] + Positional Embedding → Transformer Encoder
    → Classification Head → Logits

The CNN extracts local spatial features before the transformer
models global relationships, combining strengths of both approaches.
"""

import torch
import torch.nn as nn

from models.vit import TransformerEncoderBlock


class CNNFeatureExtractor(nn.Module):
    """
    Lightweight CNN to extract local spatial features before the transformer.

    Architecture: 3 convolutional blocks that progressively expand channels
    and reduce spatial dimensions, producing rich feature maps for the transformer.

    Block structure: Conv2d → BatchNorm → ReLU
    Downsampling via stride-2 convolutions for efficiency.

    For 32x32 input with default channels [64, 128, 256]:
        Block 1: (B, 3, 32, 32) → (B, 64, 16, 16)   [stride=2]
        Block 2: (B, 64, 16, 16) → (B, 128, 8, 8)    [stride=2]
        Block 3: (B, 128, 8, 8) → (B, 256, 8, 8)     [stride=1, preserves size]
    Final output: (B, 256, 8, 8) → 64 spatial positions of dim 256
    """

    def __init__(self, in_channels=3, channels=None, kernel_size=3):
        super().__init__()
        if channels is None:
            channels = [64, 128, 256]

        layers = []
        prev_ch = in_channels
        for i, ch in enumerate(channels):
            # First two blocks downsample with stride=2; last block preserves spatial size
            stride = 2 if i < 2 else 1
            padding = kernel_size // 2
            layers.extend([
                nn.Conv2d(prev_ch, ch, kernel_size=kernel_size,
                          stride=stride, padding=padding),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            ])
            prev_ch = ch

        self.features = nn.Sequential(*layers)
        self.out_channels = channels[-1]

    def forward(self, x):
        return self.features(x)  # (B, out_channels, H', W')


class HybridViT(nn.Module):
    """
    Hybrid CNN + Vision Transformer for image classification.

    This model combines a lightweight CNN feature extractor with a
    transformer encoder. The CNN captures local spatial patterns
    (edges, textures), while the transformer models global relationships
    between the CNN-extracted feature regions.

    Pipeline:
        Image → CNN Feature Extractor → Reshape to sequence
        → Linear projection → [CLS] + Positional Embedding
        → Transformer Encoder → Classification Head

    Advantages over standard ViT:
        - CNN provides translation-equivariant local features
        - Better inductive bias for small datasets like CIFAR-10
        - Reduced sequence length (CNN downsamples spatial dimensions)
        - More stable training with fewer epochs

    Args:
        img_size: Input image size (assumes square images).
        in_channels: Number of input channels (3 for RGB).
        cnn_channels: Channel sizes for CNN blocks.
        cnn_kernel_size: Kernel size for CNN convolutions.
        embed_dim: Transformer embedding dimension.
        num_heads: Number of attention heads.
        num_layers: Number of transformer encoder blocks.
        mlp_dim: Hidden dimension of the MLP in each block.
        num_classes: Number of output classes.
        dropout: Dropout rate.
        attn_dropout: Dropout rate for attention weights.
    """

    def __init__(self, img_size=32, in_channels=3,
                 cnn_channels=None, cnn_kernel_size=3,
                 embed_dim=256, num_heads=8, num_layers=6, mlp_dim=512,
                 num_classes=10, dropout=0.1, attn_dropout=0.0):
        super().__init__()

        if cnn_channels is None:
            cnn_channels = [64, 128, 256]

        # CNN feature extractor
        self.cnn = CNNFeatureExtractor(in_channels, cnn_channels, cnn_kernel_size)

        # Compute the spatial size after CNN
        # With default config: 32 → 16 → 8 (two stride-2 convs)
        spatial_size = img_size
        for i in range(len(cnn_channels)):
            if i < 2:  # stride=2 for first two blocks
                spatial_size = spatial_size // 2
        self.num_patches = spatial_size * spatial_size  # 8*8 = 64

        # Linear projection from CNN output channels to embed_dim
        cnn_out_channels = cnn_channels[-1]
        self.proj = nn.Linear(cnn_out_channels, embed_dim)

        # Learnable CLS token and positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)

        # Transformer encoder (reusing blocks from baseline ViT)
        self.encoder = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout, attn_dropout)
            for _ in range(num_layers)
        ])

        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize transformer-specific weights."""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]

        # CNN feature extraction
        x = self.cnn(x)  # (B, cnn_out_channels, H', W')

        # Reshape feature maps to sequence: (B, C, H, W) → (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, cnn_out_channels)

        # Project to embedding dimension
        x = self.proj(x)  # (B, num_patches, embed_dim)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches + 1, embed_dim)

        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_dropout(x)

        # Transformer encoder
        x = self.encoder(x)

        # Classification using CLS token
        x = self.norm(x[:, 0])  # (B, embed_dim)
        x = self.head(x)        # (B, num_classes)

        return x

    @staticmethod
    def from_config(config):
        """Create HybridViT from a HybridViTConfig dataclass."""
        return HybridViT(
            img_size=config.img_size,
            in_channels=config.in_channels,
            cnn_channels=config.cnn_channels,
            cnn_kernel_size=config.cnn_kernel_size,
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            mlp_dim=config.mlp_dim,
            num_classes=config.num_classes,
            dropout=config.dropout,
            attn_dropout=config.attn_dropout,
        )
