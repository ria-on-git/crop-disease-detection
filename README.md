# Crop Disease Detection using Deep Learning

Image-based classification of plant diseases in **bell pepper (Capsicum)** and **orange (Citrus)** using transfer learning.

## Overview

Manual disease inspection in crops is slow, requires expertise, and often catches disease too late. This project uses a deep learning image classifier to automatically detect:

- **Bacterial spot** in bell pepper
- **Huanglongbing (citrus greening)** in orange

as a proof-of-concept for scalable, image-based crop disease detection.

## Results

- **94% accuracy** on a held-out test set of 1,150 leaf images
- Evaluated across 5 classes: bell pepper (bacterial spot, healthy), orange (Huanglongbing), strawberry (leaf scorch, healthy) — included as an additional exploratory crop

## Approach

- **Architecture:** Transfer learning on **MobileNetV2** (pretrained on ImageNet), with the base frozen and a custom classification head (`GlobalAveragePooling2D` → `Dense`) trained on top
- **Why MobileNetV2:** Lightweight and fast to train, well-suited for eventual deployment on mobile/edge devices for field use
- **Input:** 128×128 RGB leaf images
- **Framework:** TensorFlow / Keras

## Repository Structure

```
.
├── train-plant-disease.ipynb   # Main notebook: data loading, model training, evaluation
├── .gitignore
└── README.md
```

> **Note:** The dataset and trained model weights are not included in this repository due to file size. See [Dataset](#dataset) below to reproduce.

## Dataset

Trained on a labeled leaf-image dataset covering:
- Bell pepper — bacterial spot, healthy
- Orange — Huanglongbing (citrus greening)
- Strawberry — leaf scorch, healthy

Sourced from the publicly available PlantVillage dataset (Kaggle). To reproduce, download the relevant crop subsets and organize into `dataset/train`, `dataset/valid`, and `dataset/test` folders, each containing one subfolder per class.

## Setup

```bash
pip install tensorflow matplotlib numpy scikit-learn seaborn
jupyter notebook train-plant-disease.ipynb
```

Run the notebook top to bottom. Key steps:
1. Load training/validation/test sets from `dataset/`
2. Build MobileNetV2-based transfer learning model
3. Train for 10 epochs
4. Evaluate on the test set (accuracy, classification report, confusion matrix)

## Current Limitations

- No "healthy" class currently available for citrus — the model detects Huanglongbing but cannot yet distinguish it from a healthy citrus leaf
- Trained on lab-condition images (clean backgrounds); performance on real field photos (variable lighting, angles, backgrounds) has not yet been validated

## Planned Extensions

- Add a citrus-healthy class to the dataset
- Benchmark additional architectures (e.g. EfficientNet, ResNet) for comparison
- Validate on field-collected images with expert feedback
- Build a deployment-ready inference pipeline (e.g. TensorFlow Lite) for mobile/edge use
