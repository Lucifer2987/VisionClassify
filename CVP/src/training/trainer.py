"""
trainer.py
----------
Training loop with:
  - CosineAnnealingLR learning-rate schedule
  - Early stopping (patience-based)
  - Best-model checkpointing
  - Per-epoch console logging + history dict for later plotting
"""

import os
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm


class EarlyStopping:
    """
    Monitors validation loss and stops training when it has not
    improved for `patience` consecutive epochs.

    Parameters
    ----------
    patience : int      -- how many epochs to wait after last improvement
    min_delta : float   -- minimum change to count as improvement
    """

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self._counter  = 0
        self._best     = float("inf")
        self.stop      = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self._best - self.min_delta:
            self._best   = val_loss
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                self.stop = True
        return self.stop


class Trainer:
    """
    Encapsulates the full training and validation loop.

    Parameters
    ----------
    model        : nn.Module — the model to train.
    device       : torch.device — cpu / cuda.
    optimizer    : 'adam' or 'sgd'.
    lr           : initial learning rate.
    weight_decay : L2 regularisation coefficient.
    patience     : early-stopping patience (epochs).
    results_dir  : where to save checkpoints and logs.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        optimizer: str = "adam",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 10,
        results_dir: str = "./results",
    ):
        self.model       = model.to(device)
        self.device      = device
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        # Loss criterion
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

        # Optimiser
        if optimizer.lower() == "sgd":
            self.optimizer = SGD(
                model.parameters(), lr=lr,
                momentum=0.9, weight_decay=weight_decay, nesterov=True
            )
        else:
            self.optimizer = Adam(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )

        # Training history for plotting
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":  [],
            "lr":         [],
        }

        self._early_stop = EarlyStopping(patience=patience)
        self._best_val_acc = 0.0
        self._best_ckpt: Optional[str] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_epoch(
        self, loader: DataLoader, train: bool
    ):
        """Run one epoch of training or evaluation. Returns (loss, acc)."""
        self.model.train(train)
        total_loss = 0.0
        correct    = 0
        total      = 0

        desc = "Train" if train else "Val  "
        pbar = tqdm(loader, desc=desc, leave=False, unit="batch")

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for images, labels in pbar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                logits = self.model(images)
                loss   = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    # Gradient clipping prevents exploding gradients
                    nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                total_loss += loss.item() * images.size(0)
                preds       = logits.argmax(dim=1)
                correct    += preds.eq(labels).sum().item()
                total      += images.size(0)

                pbar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    acc=f"{100.0 * correct / total:.2f}%"
                )

        avg_loss = total_loss / total
        acc      = 100.0 * correct / total
        return avg_loss, acc

    def _save_checkpoint(self, epoch: int, tag: str) -> str:
        """Save model + optimiser state to disk. Returns checkpoint path."""
        path = os.path.join(self.results_dir, f"{tag}.pth")
        torch.save(
            {
                "epoch":      epoch,
                "model_state_dict":     self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_acc":         self._best_val_acc,
            },
            path,
        )
        return path

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs:       int = 30,
        model_name:   str = "model",
    ) -> Dict[str, List[float]]:
        """
        Train the model for up to `epochs` epochs with early stopping.

        Returns
        -------
        history : dict with keys train_loss, train_acc, val_loss, val_acc, lr
        """
        scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)

        print(f"\n{'='*60}")
        print(f"  Training  |  Epochs: {epochs}  |  Device: {self.device}")
        print(f"{'='*60}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            train_loss, train_acc = self._run_epoch(train_loader, train=True)
            val_loss,   val_acc   = self._run_epoch(val_loader,   train=False)

            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["lr"].append(current_lr)

            elapsed = time.time() - t0
            print(
                f"Epoch [{epoch:>3}/{epochs}] "
                f"| Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}% "
                f"| Val Loss: {val_loss:.4f}  Acc: {val_acc:.2f}% "
                f"| LR: {current_lr:.6f} "
                f"| {elapsed:.1f}s"
            )

            # Checkpoint best model
            if val_acc > self._best_val_acc:
                self._best_val_acc = val_acc
                self._best_ckpt = self._save_checkpoint(epoch, f"best_{model_name}")
                print(f"  ✓ New best val acc: {val_acc:.2f}% — checkpoint saved.")

            # Early stopping check
            if self._early_stop(val_loss):
                print(f"\n  Early stopping triggered at epoch {epoch}.")
                break

        # Always save the last epoch
        self._save_checkpoint(epoch, f"last_{model_name}")

        print(f"\n{'='*60}")
        print(f"  Best Validation Accuracy : {self._best_val_acc:.2f}%")
        print(f"  Checkpoint saved to      : {self._best_ckpt}")
        print(f"{'='*60}\n")

        return self.history

    def load_checkpoint(self, path: str):
        """Load model weights from a checkpoint file."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        print(f"[Trainer] Loaded checkpoint from '{path}'  "
              f"(epoch {ckpt.get('epoch', '?')}, "
              f"best_val_acc={ckpt.get('best_val_acc', 0):.2f}%)")
