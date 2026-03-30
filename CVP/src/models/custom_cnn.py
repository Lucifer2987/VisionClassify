"""
custom_cnn.py
-------------
Custom CNN architecture with a Channel Attention Module for CIFAR-10 classification.

Architecture:
    ConvBlock1 (3→32)  → ConvBlock2 (32→64) → ConvBlock3 (64→128)
    → ChannelAttention(128) → ConvBlock4 (128→256)
    → GlobalAvgPool → FC(256→128) → Dropout → FC(128→10)

The Channel Attention module lets the network selectively emphasize
informative feature channels and suppress less useful ones — inspired
by the Squeeze-and-Excitation idea but implemented independently.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    A single convolutional block:
        Conv2D → BatchNorm → ReLU → (optional) MaxPool
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, pool: bool = True):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2, 2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        x = self.pool(x)
        return x


class ChannelAttention(nn.Module):
    """
    Channel Attention Module.

    Computes a soft weighting vector over channels using both
    average-pooled and max-pooled spatial statistics, then combines
    them through a shared two-layer MLP. The result is multiplied
    element-wise with the input feature map.

    reduction (int): bottleneck ratio for the MLP hidden size.
    """

    def __init__(self, num_channels: int, reduction: int = 8):
        super(ChannelAttention, self).__init__()
        hidden = max(num_channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(num_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Global average and max pooling over spatial dimensions
        avg_pool = x.mean(dim=[2, 3])          # (B, C)
        max_pool = x.amax(dim=[2, 3])          # (B, C)

        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)

        scale = torch.sigmoid(avg_out + max_out)   # (B, C)
        scale = scale.unsqueeze(-1).unsqueeze(-1)   # (B, C, 1, 1)
        return x * scale


class CustomCNN(nn.Module):
    """
    Custom CNN for CIFAR-10 image classification.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default 10 for CIFAR-10).
    dropout_rate : float
        Dropout probability before the final classifier (default 0.5).
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.5):
        super(CustomCNN, self).__init__()

        # Feature extraction backbone
        self.block1 = ConvBlock(3, 32, pool=True)    # 32x32 → 16x16
        self.block2 = ConvBlock(32, 64, pool=True)   # 16x16 → 8x8
        self.block3 = ConvBlock(64, 128, pool=False) # 8x8 → 8x8

        # Channel attention after block3
        self.channel_attention = ChannelAttention(128, reduction=8)

        self.block4 = ConvBlock(128, 256, pool=True) # 8x8 → 4x4

        # Classifier head
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # (B, 256, 1, 1)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Weight initialisation
        self._init_weights()

    def _init_weights(self):
        """Kaiming He initialisation for conv layers; Xavier for linear."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.channel_attention(x)
        x = self.block4(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)   # Flatten

        x = F.relu(self.fc1(x), inplace=True)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def get_feature_maps(self, x: torch.Tensor):
        """
        Returns the final convolutional feature maps before pooling.
        Used for Grad-CAM visualisation.
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.channel_attention(x)
        x = self.block4(x)
        return x   # (B, 256, 4, 4)


if __name__ == "__main__":
    model = CustomCNN(num_classes=10)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    print(f"Output shape: {out.shape}")   # Expected: (4, 10)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")
