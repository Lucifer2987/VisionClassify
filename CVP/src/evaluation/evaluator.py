"""
evaluator.py
------------
Comprehensive evaluation of a trained classification model.

Computes:
  - Overall test accuracy
  - Per-class accuracy
  - Macro-averaged Precision, Recall, F1
  - Confusion matrix (saved as an image via Visualizer)
  - Classification report (printed to console & saved as .txt)
"""

import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.dataset import CIFAR10_CLASSES


class Evaluator:
    """
    Evaluates a trained model on a given DataLoader.

    Parameters
    ----------
    model      : trained nn.Module
    device     : torch.device
    results_dir: directory where output files are written
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        results_dir: str = "./results",
    ):
        self.model       = model.to(device)
        self.device      = device
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def _collect_predictions(
        self, loader: DataLoader
    ) -> Tuple[List[int], List[int]]:
        """Run inference and collect all ground-truth and predicted labels."""
        self.model.eval()
        all_labels: List[int] = []
        all_preds:  List[int] = []

        for images, labels in tqdm(loader, desc="Evaluating", unit="batch"):
            images = images.to(self.device, non_blocking=True)
            logits = self.model(images)
            preds  = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

        return all_labels, all_preds

    # ------------------------------------------------------------------

    def evaluate(
        self,
        loader: DataLoader,
        class_names: List[str] = CIFAR10_CLASSES,
        model_name: str = "model",
    ) -> Dict[str, float]:
        """
        Full evaluation pipeline.

        Returns
        -------
        metrics : dict with keys accuracy, precision, recall, f1
        """
        all_labels, all_preds = self._collect_predictions(loader)

        # Scalar metrics
        accuracy  = 100.0 * sum(
            p == l for p, l in zip(all_preds, all_labels)
        ) / len(all_labels)
        precision = 100.0 * precision_score(
            all_labels, all_preds, average="macro", zero_division=0
        )
        recall    = 100.0 * recall_score(
            all_labels, all_preds, average="macro", zero_division=0
        )
        f1        = 100.0 * f1_score(
            all_labels, all_preds, average="macro", zero_division=0
        )

        # Per-class accuracy
        per_class_acc = self._per_class_accuracy(all_labels, all_preds, class_names)

        # Console output
        print("\n" + "=" * 60)
        print(f"  Evaluation Results — {model_name}")
        print("=" * 60)
        print(f"  Overall Accuracy  : {accuracy:.2f}%")
        print(f"  Macro Precision   : {precision:.2f}%")
        print(f"  Macro Recall      : {recall:.2f}%")
        print(f"  Macro F1 Score    : {f1:.2f}%")
        print("-" * 60)
        print("  Per-Class Accuracy:")
        for cls, acc in per_class_acc.items():
            bar = "█" * int(acc / 5)
            print(f"    {cls:<12} {acc:6.2f}%  {bar}")
        print("=" * 60)

        # Sklearn classification report → saved to file
        report = classification_report(
            all_labels, all_preds,
            target_names=class_names, digits=4
        )
        report_path = os.path.join(
            self.results_dir, f"classification_report_{model_name}.txt"
        )
        with open(report_path, "w") as f:
            f.write(f"Evaluation Report — {model_name}\n\n")
            f.write(report)
        print(f"  Full report saved  → {report_path}")

        metrics = {
            "accuracy":  accuracy,
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
        }
        return metrics, all_labels, all_preds

    # ------------------------------------------------------------------

    @staticmethod
    def _per_class_accuracy(
        labels: List[int],
        preds:  List[int],
        class_names: List[str],
    ) -> Dict[str, float]:
        """Compute per-class accuracy from flat label/pred lists."""
        n_classes = len(class_names)
        correct   = [0] * n_classes
        total_cls = [0] * n_classes

        for lbl, pred in zip(labels, preds):
            total_cls[lbl] += 1
            if lbl == pred:
                correct[lbl] += 1

        return {
            class_names[i]: (
                100.0 * correct[i] / total_cls[i] if total_cls[i] > 0 else 0.0
            )
            for i in range(n_classes)
        }
