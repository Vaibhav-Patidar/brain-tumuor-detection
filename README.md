# Brain MRI Tumor Classification — Level 2 Submission
### CODEAI Hackathon 2024-25 | Team: Syntax Terror | JIIT

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Approach & Architecture](#approach--architecture)
3. [Dataset](#dataset)
4. [Training Pipeline](#training-pipeline)
5. [Performance Metrics (Table 1)](#performance-metrics-table-1)
6. [Explainable AI — Grad-CAM](#explainable-ai--grad-cam)
7. [How Predictions Work](#how-predictions-work)
8. [GUI — How It Works](#gui--how-it-works)
9. [Submission Files](#submission-files)
10. [How to Run](#how-to-run)
11. [Dependencies](#dependencies)

---

## Problem Statement

Multi-class classification of brain MRI scans into four tumor categories with improved robustness and accuracy on a noisy dataset:

| Class | Description |
|-------|-------------|
| **Glioma** | Tumor arising from glial cells |
| **Meningioma** | Tumor arising from meninges |
| **No Tumor** | Healthy brain scan |
| **Pituitary** | Tumor in the pituitary gland |

---

## Approach & Architecture

### Model: ResNet-50 with Custom Classification Head

We use **Transfer Learning** on a ResNet-50 backbone pretrained on ImageNet. The final fully-connected layer is replaced with a custom classification head:

```
ResNet-50 Backbone (pretrained)
        ↓
Linear(2048 → 512)
        ↓
BatchNorm1d(512)
        ↓
ReLU Activation
        ↓
Dropout(0.5)
        ↓
Linear(512 → 4)
        ↓
Softmax → [glioma, meningioma, notumor, pituitary]
```

### Why ResNet-50?
- Pretrained on 1M+ images — strong feature extraction even with small medical datasets
- Skip connections prevent vanishing gradients — critical for deep networks
- Well-studied architecture with strong performance on medical imaging benchmarks

---

## Dataset

- **Source:** College-provided Brain MRI dataset
- **Total Images:** 5,615
- **Split:** 80% Train / 20% Validation (as per rules)
- **Split Seed:** 42 (reproducible)

| Split | Images |
|-------|--------|
| Train | 4,492 |
| Validation | 1,123 |

---

## Training Pipeline

### Two-Phase Training Strategy

**Phase 1 — Head Only (Epochs 1–5)**
- Backbone is frozen, only the classifier head trains
- Prevents destroying pretrained features early on
- Learning rate: 1e-4

**Phase 2 — Full Fine-tuning (Epochs 6–25)**
- Entire network unfreezes
- Backbone trains at a much lower LR to preserve learned features
- Learning rate: 1e-5

### Noise-Robust Data Augmentation

| Augmentation | Purpose |
|-------------|---------|
| Random Crop (224×224 from 256×256) | Spatial invariance |
| Horizontal + Vertical Flip | Orientation invariance |
| Random Rotation ±20° | Rotational robustness |
| Color Jitter (brightness, contrast) | Lighting/scanner variation |
| Gaussian Blur | Handles blurry/low-quality scans |
| Random Grayscale (10%) | Handles grayscale MRI inputs |
| Random Erasing (20%) | Occlusion robustness |

### Optimizer & Scheduler

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Weight Decay | 1e-4 |
| Loss Function | CrossEntropyLoss (label smoothing=0.1) |
| Scheduler | Cosine Annealing |
| Batch Size | 32 |
| Image Size | 224 × 224 |
| Total Epochs | 25 |

---

## Performance Metrics (Table 1)

All metrics evaluated on the **Validation Set (20%)**:

| # | Metric | Value |
|---|--------|-------|
| 1 | Overall Accuracy | **87.71%** |
| 2 | Precision (weighted) | **0.8773** |
| 3 | Recall / Sensitivity | **0.8771** |
| 4 | F1-Score (weighted) | **0.8770** |
| 5 | Per-Class Accuracy | See below |
| 6 | ROC-AUC (weighted) | **0.9711** |
| 7 | Confusion Matrix | `confusion_matrix.png` |
| 8 | Inference Time | **0.84 ms/image** |

### Per-Class Accuracy (Metric 5)

| Class | Accuracy |
|-------|----------|
| Glioma | 89.46% |
| Meningioma | 81.49% |
| No Tumor | 94.83% |
| Pituitary | 85.20% |

> **Note:** Meningioma is the hardest class — a known challenge in brain MRI literature due to visual similarity with other tumor types. ROC-AUC of 0.9711 demonstrates strong discriminative ability across all classes.

---

## Explainable AI — Grad-CAM

We implement **Gradient-weighted Class Activation Mapping (Grad-CAM)** as the explainable AI technique (satisfying the CAMs requirement from the rules).

### How Grad-CAM Works:
1. A forward pass is done through the model
2. Gradients of the target class score flow back to the last convolutional layer (`layer4`)
3. Gradients are averaged spatially to get importance weights per feature map
4. A weighted sum of feature maps produces a heatmap showing which brain region drove the prediction

### Output:
The file `Grad_Cam.png` shows 4 sample MRI scans with their Grad-CAM overlays — red/orange regions are what the model focuses on when making its prediction.

---

## How Predictions Work

### Training Phase (`train.py`)
1. Loads Train Data from Google Drive
2. Splits 80/20 into train and validation
3. Trains ResNet-50 for 25 epochs with two-phase strategy
4. Saves best model as `best_model.pth` based on highest validation accuracy
5. Computes all 8 metrics and saves `metrics.json`
6. Generates Grad-CAM, confusion matrix, ROC-AUC, and training history plots

### Inference / Prediction Phase
For each test image:
1. Image is resized to 224×224 and normalized with ImageNet stats
2. Passed through the trained ResNet-50 model
3. Softmax converts raw logits to probabilities across 4 classes
4. The class with highest probability is the prediction
5. All results saved to `predictions.csv`

### predictions.csv Format

| Column | Description |
|--------|-------------|
| `image_name` | Filename of the MRI scan |
| `predicted_class` | One of: glioma, meningioma, notumor, pituitary |
| `confidence` | Model confidence in prediction (0–1) |
| `glioma` | Raw probability for glioma |
| `meningioma` | Raw probability for meningioma |
| `notumor` | Raw probability for notumor |
| `pituitary` | Raw probability for pituitary |
| `inference_ms` | Time taken to predict this image (ms) |

---

## GUI — How It Works

The file `gui.py` implements a **Gradio web interface** for real-time MRI classification.

### Running the GUI:
```bash
pip install gradio
python gui.py
```
Or in Google Colab — launches a public shareable link automatically.

### What it does:
1. User uploads a brain MRI scan (JPG/PNG)
2. Image is preprocessed (resize, normalize)
3. Loaded `best_model.pth` runs inference
4. Results displayed as a probability bar chart for all 4 classes
5. Highest bar = predicted diagnosis

### GUI Features:
- Drag and drop image upload
- Real-time prediction (under 1 second)
- Shows confidence % for all 4 classes
- No installation needed on Colab — runs in browser via public link

The `testing video.mp4` in this submission demonstrates the GUI running live predictions on test MRI images.

---

## Submission Files

| File | Description |
|------|-------------|
| `train.py` | Full training script |
| `gui.py` | Gradio web interface |
| `predictions.csv` | Test set predictions |
| `metrics.json` | All 8 Table 1 metrics as JSON |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `ROC_AUC curve.png` | ROC curves for all 4 classes |
| `Grad_Cam.png` | Explainable AI heatmaps |
| `training_history.png` | Loss and accuracy curves over 25 epochs |
| `prediction_dashboard.png` | 8-panel prediction analysis visualization |
| `testing video.mp4` | Demo of GUI running live predictions |
| `README.md` | This file |

---

## How to Run

### 1. Training (Google Colab — T4 GPU recommended)

```python
exec(open('train.py').read())
```

Ensure your Train Data folder is at:
```
/content/drive/MyDrive/Train Data/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

### 2. GUI

```bash
pip install gradio torch torchvision pillow
python gui.py
# Opens at http://localhost:7860 or gives a public Gradio link
```

### 3. Generate Predictions on New Test Data

Update `TEST_DIR` in `train.py` to point to your test folder — predictions CSV is auto-generated at the end of training.

---

## Dependencies

```
torch>=1.10
torchvision
matplotlib
scikit-learn
seaborn
tqdm
pillow
pandas
gradio
numpy
```

Install with:
```bash
pip install torch torchvision matplotlib scikit-learn seaborn tqdm pillow pandas gradio
```

All packages are pre-installed on Google Colab.

---

## Environment

| Setting | Value |
|---------|-------|
| Platform | Google Colab |
| GPU | NVIDIA T4 |
| Framework | PyTorch 2.x |
| Python | 3.10+ |
| Training Time | ~45 minutes (T4 GPU) |
