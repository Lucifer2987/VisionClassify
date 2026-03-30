"""
visualizer.py
-------------
Plotting utilities for the training/evaluation pipeline.

Functions
---------
plot_training_curves  -- loss and accuracy over epochs
plot_confusion_matrix -- heatmap of confusion matrix
plot_sample_grid      -- random sample images with predictions
grad_cam              -- class activation map superimposed on image

Grad-CAM is implemented from scratch:
  1. Register a forward hook on the target conv layer to capture activations.
  2. Register a backward hook to capture gradients of the score w.r.t. activations.
  3. Pool gradients globally → channel weights → weighted sum of activations → ReLU.
  4. Resize the heat-map to input resolution and overlay with alpha blending.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for CLI)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

from src.data.dataset import CIFAR10_CLASSES, denormalize


class Visualizer:
    """
    Collection of static visualisation methods for a CV classification project.

    All plots are saved to `results_dir` as PNG files.
    """

    def __init__(self, results_dir: str = "./results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        # Consistent style
        plt.rcParams.update({
            "font.family":  "DejaVu Sans",
            "axes.spines.top":    False,
            "axes.spines.right":  False,
            "figure.dpi":  120,
        })

    # ------------------------------------------------------------------
    # Training curves
    # ------------------------------------------------------------------

    def plot_training_curves(
        self,
        history: Dict[str, List[float]],
        model_name: str = "model",
    ) -> str:
        """Plot loss and accuracy curves side-by-side. Returns saved path."""
        epochs = range(1, len(history["train_loss"]) + 1)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"Training History — {model_name}", fontsize=14, fontweight="bold")

        # Loss
        axes[0].plot(epochs, history["train_loss"], label="Train", color="#4C72B0", lw=2)
        axes[0].plot(epochs, history["val_loss"],   label="Val",   color="#DD8452", lw=2, linestyle="--")
        axes[0].set_title("Cross-Entropy Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        # Accuracy
        axes[1].plot(epochs, history["train_acc"], label="Train", color="#4C72B0", lw=2)
        axes[1].plot(epochs, history["val_acc"],   label="Val",   color="#DD8452", lw=2, linestyle="--")
        axes[1].set_title("Accuracy (%)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend()

        # Learning rate
        axes[2].plot(epochs, history["lr"], color="#55A868", lw=2)
        axes[2].set_title("Learning Rate Schedule")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("LR")
        axes[2].set_yscale("log")

        plt.tight_layout()
        save_path = os.path.join(self.results_dir, f"training_curves_{model_name}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved training curves → {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------------

    def plot_confusion_matrix(
        self,
        all_labels: List[int],
        all_preds:  List[int],
        class_names: List[str] = CIFAR10_CLASSES,
        model_name:  str = "model",
    ) -> str:
        """Plot normalised confusion matrix heatmap. Returns saved path."""
        cm = confusion_matrix(all_labels, all_preds)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f",
            xticklabels=class_names,
            yticklabels=class_names,
            cmap="Blues", ax=ax,
            linewidths=0.5, linecolor="lightgray",
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label",      fontsize=12)
        ax.set_title(
            f"Normalised Confusion Matrix — {model_name}",
            fontsize=13, fontweight="bold", pad=15
        )
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = os.path.join(self.results_dir, f"confusion_matrix_{model_name}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved confusion matrix → {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # Sample image grid
    # ------------------------------------------------------------------

    def plot_sample_grid(
        self,
        images:      torch.Tensor,
        labels:      torch.Tensor,
        predictions: Optional[torch.Tensor] = None,
        class_names: List[str] = CIFAR10_CLASSES,
        n_cols:      int = 8,
        model_name:  str = "model",
    ) -> str:
        """
        Render a grid of CIFAR-10 images with true (and optionally predicted) labels.
        Correct predictions shown in green, wrong in red.
        """
        n      = min(len(images), 32)
        n_rows = (n + n_cols - 1) // n_cols

        fig = plt.figure(figsize=(n_cols * 1.6, n_rows * 1.9))
        gs  = gridspec.GridSpec(n_rows, n_cols, figure=fig,
                                hspace=0.45, wspace=0.1)

        imgs_denorm = denormalize(images[:n].cpu()).clamp(0, 1)

        for i in range(n):
            ax = fig.add_subplot(gs[i // n_cols, i % n_cols])
            img_np = imgs_denorm[i].permute(1, 2, 0).numpy()
            ax.imshow(img_np, interpolation="bilinear")
            ax.axis("off")

            true_lbl = class_names[labels[i].item()]
            if predictions is not None:
                pred_lbl = class_names[predictions[i].item()]
                correct  = (labels[i] == predictions[i]).item()
                color    = "#2ca02c" if correct else "#d62728"
                title    = f"{pred_lbl}\n({true_lbl})"
            else:
                color = "black"
                title = true_lbl

            ax.set_title(title, fontsize=7, color=color, pad=2)

        fig.suptitle(f"Sample Predictions — {model_name}", fontsize=12,
                     fontweight="bold", y=1.01)
        save_path = os.path.join(self.results_dir, f"sample_grid_{model_name}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved sample grid → {save_path}")
        return save_path

    # ------------------------------------------------------------------
    # Grad-CAM (implemented from scratch)
    # ------------------------------------------------------------------

    def grad_cam(
        self,
        model:       nn.Module,
        image:       torch.Tensor,
        target_class: Optional[int],
        device:      torch.device,
        target_layer: Optional[nn.Module] = None,
        model_name:  str = "model",
        image_idx:   int = 0,
    ) -> str:
        """
        Generate a Grad-CAM visualisation for a single image.

        Parameters
        ----------
        model        : trained model (CustomCNN or TransferResNet).
        image        : normalised input tensor of shape (1, C, H, W).
        target_class : class index to explain; if None, uses the predicted class.
        device       : torch.device.
        target_layer : the conv layer to hook; if None, tries model.block4.
        model_name   : name prefix for the saved file.
        image_idx    : numeric suffix for the saved filename.

        Returns the path of the saved image.
        """
        model.eval()
        image = image.to(device)

        # ---- Hook setup ----
        activations: List[torch.Tensor] = []
        gradients:   List[torch.Tensor] = []

        def _fwd_hook(module, inp, out):
            activations.append(out.detach())

        def _bwd_hook(module, grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        # Determine which layer to hook
        if target_layer is None:
            # Try common attribute names
            if hasattr(model, "block4"):
                target_layer = model.block4
            elif hasattr(model, "backbone"):
                target_layer = model.backbone.layer4
            else:
                raise ValueError(
                    "Cannot auto-detect target layer. "
                    "Pass `target_layer` explicitly."
                )

        fwd_handle = target_layer.register_forward_hook(_fwd_hook)
        bwd_handle = target_layer.register_full_backward_hook(_bwd_hook)

        # ---- Forward pass ----
        logits = model(image)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        # ---- Backward pass for target class ----
        model.zero_grad()
        score = logits[0, target_class]
        score.backward()

        fwd_handle.remove()
        bwd_handle.remove()

        # ---- Compute Grad-CAM heat-map ----
        acts = activations[0].squeeze(0)   # (C, H, W)
        grds = gradients[0].squeeze(0)     # (C, H, W)

        # Global-average-pool the gradients → per-channel weights
        weights = grds.mean(dim=[1, 2])    # (C,)

        # Weighted combination of activation maps
        cam = torch.zeros(acts.shape[1:], device=device)
        for k, w in enumerate(weights):
            cam += w * acts[k]

        cam = F.relu(cam)                  # Keep only positive activations

        # Normalise to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        cam_np = cam.cpu().numpy()

        # Resize to 32×32 (or `image` spatial size)
        H, W = image.shape[2], image.shape[3]
        cam_resized = cv2.resize(cam_np, (W, H), interpolation=cv2.INTER_LINEAR)

        # ---- Overlay on original image ----
        orig_img = denormalize(image.cpu().squeeze(0))   # (3, H, W)
        orig_np  = orig_img.permute(1, 2, 0).numpy()     # (H, W, 3)
        orig_np  = np.clip(orig_np, 0, 1)

        # Apply colormap to heat-map
        heat_map  = cv2.applyColorMap(
            (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heat_map  = heat_map[:, :, ::-1] / 255.0          # BGR→RGB, [0,1]

        overlay   = 0.55 * orig_np + 0.45 * heat_map
        overlay   = np.clip(overlay, 0, 1)

        # ---- Plot ----
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        class_lbl = CIFAR10_CLASSES[target_class] if target_class < len(CIFAR10_CLASSES) else str(target_class)

        # Upscale for display
        disp_size = (128, 128)

        def _up(arr):
            return cv2.resize(arr, disp_size, interpolation=cv2.INTER_NEAREST)

        axes[0].imshow(_up(orig_np))
        axes[0].set_title("Original", fontsize=10)
        axes[0].axis("off")

        axes[1].imshow(_up(cam_resized), cmap="jet")
        axes[1].set_title("Grad-CAM Heat-map", fontsize=10)
        axes[1].axis("off")

        axes[2].imshow(_up(overlay))
        axes[2].set_title(f"Overlay  (class: {class_lbl})", fontsize=10)
        axes[2].axis("off")

        fig.suptitle(f"Grad-CAM — {model_name}", fontsize=12, fontweight="bold")
        plt.tight_layout()

        save_path = os.path.join(
            self.results_dir,
            f"gradcam_{model_name}_{image_idx:03d}.png"
        )
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved Grad-CAM → {save_path}")
        return save_path
