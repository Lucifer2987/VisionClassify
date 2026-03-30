"""
dataset.py
----------
CIFAR-10 data loading with a carefully crafted augmentation pipeline.

Training augmentations applied:
  1. RandomHorizontalFlip          — basic spatial invariance
  2. RandomCrop(32, padding=4)     — shift invariance
  3. ColorJitter                   — colour robustness
  4. RandomGrayscale(p=0.05)       — mild texture distraction
  5. Normalize (ImageNet μ/σ)      — faster convergence

Test set: only Normalize (no randomness → deterministic evaluation).
"""

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# CIFAR-10 class names (ordered by label index)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Computed channel-wise mean and std over the CIFAR-10 training split
_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def _build_transforms(train: bool) -> transforms.Compose:
    """Return the appropriate transform pipeline for train or test split."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.05
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
        ])


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    val_fraction: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Download (if needed) and return DataLoaders for CIFAR-10.

    The official 50 000-image training set is split into train and
    validation subsets using `val_fraction`. The 10 000-image test set
    is returned unchanged.

    Parameters
    ----------
    data_dir      : root directory where CIFAR-10 will be stored.
    batch_size    : number of samples per mini-batch.
    val_fraction  : fraction of training data reserved for validation.
    num_workers   : parallel data-loading workers.
    seed          : random seed for the train/val split.

    Returns
    -------
    (train_loader, val_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    # Full training dataset (with augmentation transforms)
    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True,
        transform=_build_transforms(train=True)
    )
    # Validation will reuse the same data object but needs plain transforms;
    # we swap the transform after splitting.
    full_train_plain = datasets.CIFAR10(
        root=data_dir, train=True, download=False,
        transform=_build_transforms(train=False)
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=_build_transforms(train=False)
    )

    # Reproducible split
    n_total = len(full_train)
    n_val   = int(n_total * val_fraction)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(n_total), [n_train, n_val], generator=generator
    )

    train_subset = torch.utils.data.Subset(full_train,       train_indices.indices)
    val_subset   = torch.utils.data.Subset(full_train_plain, val_indices.indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=True
    )

    print(
        f"[Dataset] Train: {len(train_subset):,}  |  "
        f"Val: {len(val_subset):,}  |  "
        f"Test: {len(test_dataset):,}"
    )
    return train_loader, val_loader, test_loader


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Reverse CIFAR-10 normalisation for display purposes.
    Input tensor shape: (C, H, W) or (B, C, H, W).
    """
    mean = torch.tensor(_CIFAR10_MEAN).view(3, 1, 1)
    std  = torch.tensor(_CIFAR10_STD).view(3, 1, 1)
    if tensor.ndim == 4:
        mean = mean.unsqueeze(0)
        std  = std.unsqueeze(0)
    return tensor * std + mean
