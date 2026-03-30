# VisionClassify
# VisionClassify — CIFAR-10 Image Classification

A Computer Vision project that classifies images from the **CIFAR-10** dataset using two approaches:

1. **CustomCNN** — an original convolutional neural network with a Channel Attention module, built entirely from scratch.
2. **TransferResNet** — a ResNet-18 backbone pre-trained on ImageNet, adapted and fine-tuned for CIFAR-10.

The project includes a complete training pipeline, evaluation metrics, Grad-CAM interpretability visualisations, and a clean command-line interface.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Environment Setup](#environment-setup)
- [Running the Project](#running-the-project)
  - [1. Train a Model](#1-train-a-model)
  - [2. Evaluate a Model](#2-evaluate-a-model)
  - [3. Predict a Single Image](#3-predict-a-single-image)
  - [4. Generate Grad-CAM Visualisations](#4-generate-grad-cam-visualisations)
- [Configuration](#configuration)
- [Model Architectures](#model-architectures)
- [Results & Outputs](#results--outputs)
- [Course Concepts Demonstrated](#course-concepts-demonstrated)

---

## Project Structure

```
CVP/
├── main.py                        # CLI entry point
├── requirements.txt               # Python dependencies
├── configs/
│   └── config.yaml                # Default hyperparameters
├── src/
│   ├── models/
│   │   ├── custom_cnn.py          # Custom CNN with Channel Attention
│   │   └── transfer_model.py      # Transfer learning (ResNet-18)
│   ├── data/
│   │   └── dataset.py             # CIFAR-10 loader + augmentation
│   ├── training/
│   │   └── trainer.py             # Training loop, LR scheduler, checkpointing
│   ├── evaluation/
│   │   └── evaluator.py           # Accuracy, F1, confusion matrix
│   └── visualization/
│       └── visualizer.py          # Training curves, Grad-CAM, sample grids
├── data/                          # Auto-created: CIFAR-10 downloaded here
└── results/                       # Auto-created: checkpoints, plots, reports
```

---

## Requirements

- Python **3.9 or higher**
- pip
- (Optional but recommended) A CUDA-capable GPU

All Python packages are listed in `requirements.txt`.

---

## Environment Setup

### Step 1 — Clone / download this repository

```bash
git clone (https://github.com/Lucifer2987/VisionClassify.git)
cd CVP
```

### Step 2 — Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU note:** The above installs the CPU build of PyTorch. For GPU support, visit [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) and install the appropriate CUDA build before running the commands above.

### Step 4 — Verify the installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

---

## Running the Project

> CIFAR-10 (~170 MB) is **automatically downloaded** the first time you run a command that needs data. No manual download is required.

The project is entirely command-line driven through `main.py`:

```
python main.py <command> [options]
```

Available commands: `train`, `evaluate`, `predict`, `visualize`

---

### 1. Train a Model

**Train the custom CNN** (default, recommended for first run):

```bash
python main.py train --model custom_cnn --epochs 30 --batch-size 64 --lr 0.001
```

**Train the ResNet-18 transfer learning model:**

```bash
python main.py train --model resnet18 --epochs 15 --batch-size 64 --lr 0.0005
```

**Quick smoke-test (2 epochs):**

```bash
python main.py train --model custom_cnn --epochs 2
```

**Resume training from a checkpoint:**

```bash
python main.py train --model custom_cnn --epochs 30 --checkpoint results/best_custom_cnn.pth
```

#### Training options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `custom_cnn` | Model architecture: `custom_cnn` or `resnet18` |
| `--epochs` | `30` | Number of training epochs |
| `--batch-size` | `64` | Mini-batch size |
| `--lr` | `0.001` | Initial learning rate |
| `--optimizer` | `adam` | Optimiser: `adam` or `sgd` |
| `--checkpoint` | — | Path to a `.pth` checkpoint to resume from |
| `--results-dir` | `./results` | Directory where outputs are saved |

---

### 2. Evaluate a Model

Evaluate the best saved checkpoint on the CIFAR-10 **test set** (10,000 images):

```bash
python main.py evaluate --model custom_cnn --checkpoint results/best_custom_cnn.pth
```

**Outputs:**
- Overall accuracy, precision, recall, F1 (printed to console)
- Per-class accuracy table (console)
- `results/classification_report_custom_cnn.txt` — full sklearn report
- `results/confusion_matrix_custom_cnn.png` — normalised heatmap
- `results/sample_grid_custom_cnn.png` — sample predictions (green=correct, red=wrong)

---

### 3. Predict a Single Image

Classify any image file (JPEG, PNG, etc.):

```bash
python main.py predict --image path/to/your/image.jpg --checkpoint results/best_custom_cnn.pth
```

**Output:**
```
========================================
  Prediction for: path/to/your/image.jpg
========================================
  #1  cat          87.43%  ██████████████████████████
  #2  dog           7.12%  ██
  #3  deer          2.30%  
  ...
========================================
```

---

### 4. Generate Grad-CAM Visualisations

Produce Grad-CAM heat-maps for test images to show *where* the model is looking:

```bash
python main.py visualize --model custom_cnn --checkpoint results/best_custom_cnn.pth --num-images 8
```

Each visualisation is saved as `results/gradcam_custom_cnn_NNN.png` showing:
- Original image
- Grad-CAM heat-map
- Overlay (heat-map blended over original)

---

## Configuration

Default hyperparameters live in `configs/config.yaml`. CLI flags override config values:

```yaml
data:
  batch_size: 64
  val_fraction: 0.1       # 10% of training data used for validation

training:
  epochs: 30
  optimizer: "adam"        # adam | sgd
  lr: 0.001
  weight_decay: 0.0001
  patience: 10             # early-stopping patience (epochs)

model:
  name: "custom_cnn"       # custom_cnn | resnet18
  dropout_rate: 0.5
  fine_tune: true          # for resnet18: fine-tune all layers
```

---

## Model Architectures

### CustomCNN

An original feedforward CNN with a **Channel Attention Module** between the 3rd and 4th convolutional blocks. Channel attention allows the network to selectively weight feature channels, suppressing uninformative ones.

```
Input (3×32×32)
   │
ConvBlock1:  Conv(3→32, 3×3)  + BN + ReLU + MaxPool  →  (32×16×16)
ConvBlock2:  Conv(32→64, 3×3) + BN + ReLU + MaxPool  →  (64×8×8)
ConvBlock3:  Conv(64→128, 3×3)+ BN + ReLU            →  (128×8×8)
   │
ChannelAttention(128) — avg-pool + max-pool + MLP + sigmoid gate
   │
ConvBlock4:  Conv(128→256,3×3)+ BN + ReLU + MaxPool  →  (256×4×4)
   │
GlobalAvgPool → (256,)
FC(256→128) + ReLU + Dropout(0.5)
FC(128→10)
```

### TransferResNet (ResNet-18)

Standard ResNet-18 pre-trained on ImageNet with two modifications for CIFAR-10's 32×32 inputs:
- First conv layer replaced: 7×7-stride-2 → 3×3-stride-1 (preserves resolution)
- First MaxPool removed (replaced with Identity)
- Final FC head replaced: 1000 classes → 10 classes + Dropout(0.3)

---

## Results & Outputs

After training and evaluation, the `results/` directory contains:

| File | Description |
|------|-------------|
| `best_<model>.pth` | Best checkpoint (by validation accuracy) |
| `last_<model>.pth` | Final epoch checkpoint |
| `training_curves_<model>.png` | Loss, accuracy, LR curves |
| `confusion_matrix_<model>.png` | Normalised confusion matrix |
| `sample_grid_<model>.png` | Sample test predictions |
| `gradcam_<model>_NNN.png` | Grad-CAM visualisations |
| `classification_report_<model>.txt` | Per-class sklearn report |

---

## Course Concepts Demonstrated

| Concept | Where |
|---------|-------|
| Convolutional Neural Networks | `src/models/custom_cnn.py` |
| Batch Normalisation | `ConvBlock` in `custom_cnn.py` |
| Dropout Regularisation | `CustomCNN`, `TransferResNet` |
| Data Augmentation | `src/data/dataset.py` |
| Transfer Learning & Fine-tuning | `src/models/transfer_model.py` |
| Learning Rate Scheduling (Cosine) | `src/training/trainer.py` |
| Early Stopping | `EarlyStopping` in `trainer.py` |
| Gradient Clipping | `trainer.py` (`clip_grad_norm_`) |
| Grad-CAM Interpretability | `src/visualization/visualizer.py` |
| Confusion Matrix & F1 | `src/evaluation/evaluator.py` |
| Channel Attention Mechanism | `ChannelAttention` in `custom_cnn.py` |
