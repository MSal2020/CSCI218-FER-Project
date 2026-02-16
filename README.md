# Facial Expression Recognition Using Deep Learning

A comparative study of MLP, CNN, and ResNet-18 on the AffectNet dataset for 8-class emotion classification.

**CSCI218 — Foundations of Artificial Intelligence**
University of Wollongong | SIM Session 1, 2026

---

## Overview

This project compares three deep learning architectures of increasing complexity to investigate how model design impacts facial expression recognition performance:

| Model | Parameters | Test Accuracy | Macro F1 |
|-------|-----------|--------------|----------|
| MLP (Baseline) | ~25.5M | 25.5% | 0.157 |
| Custom CNN | ~3.1M | 65.0% | 0.636 |
| ResNet-18 (Pre-trained) | ~11.2M | **66.9%** | **0.658** |

**Key Finding:** Spatial feature extraction (CNN) provides a +39.5% accuracy jump over flat representations (MLP), while transfer learning (ResNet-18) adds a further ~2% improvement with faster convergence.

## Dataset

We use the [AffectNet](http://mohammadmahoor.com/affectnet/) dataset with 8 emotion classes:

- **Total images:** ~25,000 (128×128 RGB)
- **Split:** 17,101 train / 5,406 validation / 2,755 test
- **Classes:** Anger, Contempt, Disgust, Fear, Happy, Neutral, Sad, Surprise

## Results

### Model Comparison

![Training Curves](figures/training_curves.png)

MLP plateaus at ~25% by epoch 5. CNN converges to ~66% over 35 epochs. ResNet-18 reaches the same accuracy by epoch 20, converging ~2× faster due to pre-trained weights.

### Confusion Matrices

![Confusion Matrices](figures/confusion_matrices.png)

MLP is heavily biased toward predicting Surprise for all inputs. CNN and ResNet-18 show strong diagonal patterns with primary confusion between Sad↔Neutral and Fear↔Surprise.

### Grad-CAM Attention Maps

![Grad-CAM](figures/gradcam.png)

CNN focuses on localised facial regions (eyes, mouth), while ResNet-18 distributes attention more broadly across the face.

### t-SNE Feature Embeddings

![t-SNE](figures/tsne.png)

MLP features collapse into overlapping blobs. CNN and ResNet-18 produce distinct, well-separated clusters for each emotion class.

## Project Structure

```
├── notebooks/
│   └── FER_Training_Evaluation.ipynb   # Full training & evaluation pipeline
├── models/                              # Trained model weights (.pth) — see note below
├── figures/                             # All generated visualisations
│   ├── training_curves.png
│   ├── confusion_matrices.png
│   ├── gradcam.png
│   ├── tsne.png
│   ├── class_distribution.png
│   └── failures_*.png                  # Misclassification examples
├── results/
│   ├── comparison.csv                  # Model accuracy comparison
│   ├── per_class_metrics.csv           # Per-class precision, recall, F1
│   └── histories.json                  # Training history data
├── demo/
│   └── webcam_demo.py                  # Real-time webcam emotion classifier
├── docs/
│   ├── CSCI218_FER_Presentation.pptx   # Presentation slides
│   └── CSCI218_Speaker_Script.docx     # Speaker notes
└── README.md
```

## Real-Time Demo

The `demo/webcam_demo.py` script runs a live webcam demo that classifies emotions in real time.

### Requirements

```
pip install torch torchvision opencv-python numpy
```

### Usage

```bash
python demo/webcam_demo.py
```

**Controls:**
- **M** — Cycle between ResNet-18 → CNN → MLP
- **S** — Save screenshot
- **Q / ESC** — Quit

> **Note:** Model weights (`.pth` files) must be placed in the `models/` directory. They are excluded from the repository due to size (~145MB total). Download them from [link to your shared drive or release] or retrain using the notebook.

## Tech Stack

- **Framework:** PyTorch
- **Training:** Kaggle T4 GPU
- **Visualisation:** Matplotlib, Seaborn, scikit-learn
- **Real-time Demo:** OpenCV (Haar cascade face detection)
- **Explainability:** Grad-CAM, t-SNE

## Team

| Member | Contribution |
|--------|-------------|
| Member 1 | Problem Definition, Introduction, Conclusion |
| Member 2 | Methodology Design, Literature Review |
| Member 3 | Experimental Setup, Evaluation Metrics |
| Member 4 | Results Analysis, Visualisation, Model Training |
| Member 5 | Limitations, Error Analysis, Future Work |

---

*Built for CSCI218 — Foundations of Artificial Intelligence, University of Wollongong (SIM), Session 1 2026.*
