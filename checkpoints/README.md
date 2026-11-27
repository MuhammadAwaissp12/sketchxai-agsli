# Evaluating Attention-Guided Stroke Location Inversion for Explainable Sketch Recognition: A Paired Multi-Seed Study

## Overview

This repository contains the implementation and experimental evaluation of **Attention-Guided Stroke Location Inversion (AG-SLI)** for explainable sketch recognition.

The study investigates whether incorporating Vision Transformer (ViT) attention into Stroke Location Inversion (SLI) can improve stroke-level explanations through attention-guided optimization.

A paired multi-seed experimental design is employed to evaluate the consistency and effectiveness of attention-guided stroke inversion across different random seeds and experimental conditions.

## Research Highlights

- Attention-guided stroke-level explanation for sketch recognition.
- Vision Transformer (ViT)-based attention extraction.
- Attention-guided gradient optimization for Stroke Location Inversion.
- Evaluation of continuous and rank-based attention-guidance strategies.
- Paired multi-seed experimental evaluation.
- Experiments using the QuickDraw Category 30 dataset.

## Model and Experimental Setup

- **Model Architecture:** Vision Transformer (ViT)
- **Deep Learning Framework:** PyTorch
- **Dataset:** QuickDraw Category 30
- **Number of Categories:** 30
- **Validation Accuracy:** 86.13%

## Dataset and Pretrained Checkpoints

The QuickDraw Category 30 dataset and pretrained model checkpoints are publicly hosted on Kaggle.

**Kaggle Dataset:**  
https://www.kaggle.com/datasets/sardarmuhammadawais/quickdraw-category30

The checkpoint files include:

- `best_model` — Best-performing trained model weights.
- `training_state.pt` — Training state for resuming model training.

Due to their large file sizes, pretrained checkpoints are hosted on Kaggle rather than directly in this GitHub repository.

## Author

**Muhammad Awais**

GitHub: https://github.com/MuhammadAwaissp12

ResearchGate: https://www.researchgate.net/profile/Muhammad-Awais-212
