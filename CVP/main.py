"""
main.py
-------
VisionClassify — Command-line interface for CIFAR-10 image classification.

Usage examples
--------------
# Train the custom CNN from scratch
python main.py train --model custom_cnn --epochs 30

# Train using transfer learning (ResNet-18)
python main.py train --model resnet18 --epochs 15 --lr 0.0005

# Evaluate a saved checkpoint on the test set
python main.py evaluate --model custom_cnn --checkpoint results/best_custom_cnn.pth

# Predict the class of a single image
python main.py predict --image path/to/image.jpg --checkpoint results/best_custom_cnn.pth

# Generate Grad-CAM visualisations from the test set
python main.py visualize --model custom_cnn --checkpoint results/best_custom_cnn.pth --num-images 8
"""

import argparse
import os
import sys

import torch
import yaml

# ── Local imports ────────────────────────────────────────────────────────────
from src.data.dataset    import get_cifar10_loaders, CIFAR10_CLASSES
from src.models          import CustomCNN, TransferResNet
from src.training        import Trainer
from src.evaluation      import Evaluator
from src.visualization   import Visualizer


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_config(path: str = "configs/config.yaml") -> dict:
    """Load YAML config, returning an empty dict if file is missing."""
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _get_device() -> torch.device:
    """Return GPU device if available, otherwise CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[Device] CUDA not available — using CPU.")
    return device


def _build_model(model_name: str, cfg: dict) -> torch.nn.Module:
    """Instantiate the requested model."""
    name = model_name.lower()
    if name == "custom_cnn":
        model = CustomCNN(
            num_classes=cfg.get("num_classes", 10),
            dropout_rate=cfg.get("dropout_rate", 0.5),
        )
    elif name in ("resnet18", "resnet_18", "transfer"):
        model = TransferResNet(
            num_classes=cfg.get("num_classes", 10),
            fine_tune=cfg.get("fine_tune", True),
        )
    else:
        print(f"[Error] Unknown model '{model_name}'. "
              f"Choose from: custom_cnn, resnet18")
        sys.exit(1)

    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {model_name} | Parameters: {train:,} trainable / {total:,} total")
    return model


# ── Sub-commands ──────────────────────────────────────────────────────────────

def cmd_train(args, cfg: dict):
    """Train a model from scratch (or resume from checkpoint)."""
    train_cfg   = cfg.get("training", {})
    data_cfg    = cfg.get("data",     {})
    model_cfg   = cfg.get("model",    {})
    paths_cfg   = cfg.get("paths",    {})

    device      = _get_device()
    model_name  = args.model or model_cfg.get("name", "custom_cnn")
    epochs      = args.epochs      or train_cfg.get("epochs",       30)
    batch_size  = args.batch_size  or data_cfg.get("batch_size",    64)
    lr          = args.lr          or train_cfg.get("lr",           1e-3)
    optimizer   = args.optimizer   or train_cfg.get("optimizer",    "adam")
    weight_decay= train_cfg.get("weight_decay", 1e-4)
    patience    = train_cfg.get("patience",     10)
    results_dir = args.results_dir or paths_cfg.get("results_dir",  "./results")
    data_dir    = data_cfg.get("dir", "./data")
    num_workers = data_cfg.get("num_workers", 2)

    # Data
    train_loader, val_loader, _ = get_cifar10_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # Model
    model = _build_model(model_name, model_cfg)

    # Trainer
    trainer = Trainer(
        model=model, device=device,
        optimizer=optimizer, lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        results_dir=results_dir,
    )

    # Optional: resume from checkpoint
    checkpoint = args.checkpoint or paths_cfg.get("checkpoint")
    if checkpoint:
        trainer.load_checkpoint(checkpoint)

    # Train
    history = trainer.fit(train_loader, val_loader, epochs=epochs,
                          model_name=model_name)

    # Plot training curves
    viz = Visualizer(results_dir=results_dir)
    viz.plot_training_curves(history, model_name=model_name)

    print("\nTraining complete. Run `python main.py evaluate` to test the model.")


# ─────────────────────────────────────────────────────────────────────────────

def cmd_evaluate(args, cfg: dict):
    """Evaluate a saved checkpoint on the CIFAR-10 test set."""
    data_cfg    = cfg.get("data",  {})
    model_cfg   = cfg.get("model", {})
    paths_cfg   = cfg.get("paths", {})

    device      = _get_device()
    model_name  = args.model or model_cfg.get("name", "custom_cnn")
    results_dir = args.results_dir or paths_cfg.get("results_dir", "./results")
    data_dir    = data_cfg.get("dir", "./data")
    batch_size  = data_cfg.get("batch_size", 64)

    checkpoint = args.checkpoint or paths_cfg.get("checkpoint")
    if not checkpoint:
        checkpoint = os.path.join(results_dir, f"best_{model_name}.pth")
    if not os.path.exists(checkpoint):
        print(f"[Error] Checkpoint not found: {checkpoint}")
        sys.exit(1)

    # Data (only need test loader)
    _, _, test_loader = get_cifar10_loaders(
        data_dir=data_dir, batch_size=batch_size
    )

    # Model + load weights
    model = _build_model(model_name, model_cfg)
    ckpt  = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[Evaluate] Loaded checkpoint: {checkpoint}")

    # Evaluate
    evaluator = Evaluator(model=model, device=device, results_dir=results_dir)
    metrics, all_labels, all_preds = evaluator.evaluate(
        test_loader, model_name=model_name
    )

    # Confusion matrix
    viz = Visualizer(results_dir=results_dir)
    viz.plot_confusion_matrix(all_labels, all_preds, model_name=model_name)

    # Sample grid (first batch)
    sample_imgs, sample_labels = next(iter(test_loader))
    model.eval()
    with torch.no_grad():
        preds = model(sample_imgs.to(device)).argmax(dim=1).cpu()
    viz.plot_sample_grid(sample_imgs, sample_labels, preds, model_name=model_name)


# ─────────────────────────────────────────────────────────────────────────────

def cmd_predict(args, cfg: dict):
    """Predict the class of a single image file."""
    import cv2
    import numpy as np
    from torchvision import transforms

    model_cfg   = cfg.get("model", {})
    paths_cfg   = cfg.get("paths", {})

    device      = _get_device()
    model_name  = args.model or model_cfg.get("name", "custom_cnn")
    results_dir = args.results_dir or paths_cfg.get("results_dir", "./results")

    # Load checkpoint
    checkpoint = args.checkpoint or paths_cfg.get("checkpoint")
    if not checkpoint:
        checkpoint = os.path.join(results_dir, f"best_{model_name}.pth")
    if not os.path.exists(checkpoint):
        print(f"[Error] Checkpoint not found: {checkpoint}")
        sys.exit(1)

    model = _build_model(model_name, model_cfg)
    ckpt  = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    # Load and preprocess image
    if not os.path.exists(args.image):
        print(f"[Error] Image not found: {args.image}")
        sys.exit(1)

    img_bgr  = cv2.imread(args.image)
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (32, 32))

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    from PIL import Image as PILImage
    tensor = preprocess(PILImage.fromarray(img_resized)).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze()

    top5_probs, top5_idx = probs.topk(5)
    print("\n" + "=" * 40)
    print(f"  Prediction for: {args.image}")
    print("=" * 40)
    for rank, (idx, prob) in enumerate(zip(top5_idx, top5_probs), 1):
        bar = "█" * int(prob.item() * 30)
        print(f"  #{rank}  {CIFAR10_CLASSES[idx]:12s}  {prob.item()*100:5.2f}%  {bar}")
    print("=" * 40)


# ─────────────────────────────────────────────────────────────────────────────

def cmd_visualize(args, cfg: dict):
    """Generate Grad-CAM visualisations for random test-set images."""
    data_cfg    = cfg.get("data",  {})
    model_cfg   = cfg.get("model", {})
    paths_cfg   = cfg.get("paths", {})

    device      = _get_device()
    model_name  = args.model or model_cfg.get("name", "custom_cnn")
    results_dir = args.results_dir or paths_cfg.get("results_dir", "./results")
    data_dir    = data_cfg.get("dir", "./data")
    num_images  = args.num_images or 5

    checkpoint = args.checkpoint or paths_cfg.get("checkpoint")
    if not checkpoint:
        checkpoint = os.path.join(results_dir, f"best_{model_name}.pth")
    if not os.path.exists(checkpoint):
        print(f"[Error] Checkpoint not found: {checkpoint}")
        sys.exit(1)

    # Model
    model = _build_model(model_name, model_cfg)
    ckpt  = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # Test images
    _, _, test_loader = get_cifar10_loaders(
        data_dir=data_dir, batch_size=num_images
    )
    images, labels = next(iter(test_loader))

    viz = Visualizer(results_dir=results_dir)

    for i in range(min(num_images, len(images))):
        img   = images[i].unsqueeze(0)
        label = labels[i].item()
        viz.grad_cam(
            model=model,
            image=img,
            target_class=label,
            device=device,
            model_name=model_name,
            image_idx=i,
        )
    print(f"\nGrad-CAM outputs saved to: {results_dir}/")


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="VisionClassify",
        description="CIFAR-10 Image Classification — Computer Vision Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- Shared arguments ----
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model",       type=str, help="custom_cnn | resnet18")
    shared.add_argument("--checkpoint",  type=str, help="Path to .pth checkpoint")
    shared.add_argument("--results-dir", type=str, help="Directory for outputs")
    shared.add_argument("--config",      type=str,
                        default="configs/config.yaml",
                        help="YAML config file path")

    # ---- train ----
    p_train = sub.add_parser("train", parents=[shared],
                              help="Train a model on CIFAR-10")
    p_train.add_argument("--epochs",     type=int,   help="Number of training epochs")
    p_train.add_argument("--batch-size", type=int,   help="Mini-batch size")
    p_train.add_argument("--lr",         type=float, help="Initial learning rate")
    p_train.add_argument("--optimizer",  type=str,   choices=["adam", "sgd"])

    # ---- evaluate ----
    sub.add_parser("evaluate", parents=[shared],
                   help="Evaluate a checkpoint on the test set")

    # ---- predict ----
    p_pred = sub.add_parser("predict", parents=[shared],
                             help="Classify a single image")
    p_pred.add_argument("--image", type=str, required=True,
                        help="Path to the image file to classify")

    # ---- visualize ----
    p_viz = sub.add_parser("visualize", parents=[shared],
                            help="Generate Grad-CAM visualisations")
    p_viz.add_argument("--num-images", type=int, default=5,
                       help="Number of test images to visualise")

    return parser


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args   = parser.parse_args()

    cfg = _load_config(args.config)

    dispatch = {
        "train":     cmd_train,
        "evaluate":  cmd_evaluate,
        "predict":   cmd_predict,
        "visualize": cmd_visualize,
    }
    dispatch[args.command](args, cfg)


if __name__ == "__main__":
    main()
