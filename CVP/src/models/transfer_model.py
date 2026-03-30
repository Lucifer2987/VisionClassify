"""
transfer_model.py
-----------------
Transfer learning model based on ResNet-18 pretrained on ImageNet.

Only the final fully-connected layer is replaced to match the target
number of classes. During training, you can choose to:
  - fine_tune=False : freeze all layers except the final FC (feature extraction)
  - fine_tune=True  : unfreeze all layers (full fine-tuning)

CIFAR-10 images are 32×32; the first conv and pool are adapted so
spatial resolution is preserved better at small input sizes.
"""

import torch
import torch.nn as nn
from torchvision import models


class TransferResNet(nn.Module):
    """
    ResNet-18 adapted for CIFAR-10 (32×32 images) via transfer learning.

    Modifications vs. the standard ImageNet ResNet-18:
      - Replaces the 7×7 stride-2 stem conv with a 3×3 stride-1 conv
        so small 32×32 images do not lose too much spatial resolution.
      - Removes the first MaxPool layer for the same reason.
      - Replaces the final 1000-class FC head with an FC for num_classes.

    Parameters
    ----------
    num_classes : int
        Target number of output classes.
    fine_tune : bool
        If True, all weights are unfrozen. If False, only the FC head
        and the adapted stem are trainable.
    """

    def __init__(self, num_classes: int = 10, fine_tune: bool = True):
        super(TransferResNet, self).__init__()

        # Load ImageNet-pretrained ResNet-18
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # --- Adapt stem for 32×32 inputs ---
        # Replace 7×7-s2 conv → 3×3-s1 conv; keep same output channels (64)
        backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        # Reinitialise the replaced conv from scratch
        nn.init.kaiming_normal_(backbone.conv1.weight, mode='fan_out',
                                nonlinearity='relu')

        # Remove the first MaxPool to avoid excessive downsampling
        backbone.maxpool = nn.Identity()

        # Replace the final FC layer for target classes
        in_features = backbone.fc.in_features  # 512 for ResNet-18
        backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

        self.backbone = backbone
        self.num_classes = num_classes

        # Freeze / unfreeze according to fine_tune flag
        self._set_trainable(fine_tune)

    def _set_trainable(self, fine_tune: bool):
        """Freeze or unfreeze backbone weights."""
        if fine_tune:
            for param in self.backbone.parameters():
                param.requires_grad = True
        else:
            # Freeze all first
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Unfreeze the adapted stem and final head
            for param in self.backbone.conv1.parameters():
                param.requires_grad = True
            for param in self.backbone.fc.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def unfreeze_all(self):
        """Unfreeze every parameter (call mid-training for gradual fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature maps from the last residual block (layer4).
        Used for Grad-CAM visualisation.
        Returns tensor of shape (B, 512, H, W).
        """
        bb = self.backbone
        x = bb.conv1(x)
        x = bb.bn1(x)
        x = bb.relu(x)
        x = bb.maxpool(x)  # Identity in our case
        x = bb.layer1(x)
        x = bb.layer2(x)
        x = bb.layer3(x)
        x = bb.layer4(x)   # (B, 512, H, W)
        return x


if __name__ == "__main__":
    model = TransferResNet(num_classes=10, fine_tune=True)
    dummy = torch.randn(4, 3, 32, 32)
    out = model(dummy)
    print(f"Output shape: {out.shape}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable / Total params: {trainable:,} / {total:,}")
