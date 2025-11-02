# PRIF: Interpretable Fusion-Based Prototypical Rectification for Semi-Supervised Industrial Defect Segmentation

[![Python](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 📄 Paper Information

**Title:** Interpretable Fusion-Based Prototypical Rectification for Semi-Supervised Industrial Defect Segmentation

**Authors:** Chuanning Wang, Zhiyong He, Guo Yi, Yanzhao Zhou, Zhenxiong Gu, Song Lin

## 📋 Abstract

Surface defect segmentation is crucial in industrial manufacturing for ensuring product quality. However, challenges such as visual ambiguity and data scarcity hinder traditional methods. This paper introduces **PRIF**, a novel semi-supervised framework leveraging prototypical rectification with interpretable fusion. 

PRIF dynamically focuses on ambiguous regions through a **multi-source uncertainty mechanism**, integrating:
- **Epistemic uncertainty** - model uncertainty
- **Structural uncertainty** - defect structure ambiguity
- **Divergence-based uncertainty** - prediction divergence

Our architecture features:
- **PRIF Block** with Path-Aggregation Nexus for long-range dependency modeling
- **Bilateral Cross-Attention Fusion module** for superior feature integration

**Key Results:** State-of-the-art performance on five diverse benchmarks with **110 FPS on NVIDIA RTX4060 GPU**

## 🏗️ Architecture Overview

![PRIF Architecture](overview.png)

The framework consists of two main components:

### (A) Semi-Supervised Learning
- **Student Encoder/Decoder**: Learns from both strong and weak inputs
- **Teacher Encoder/Decoder**: Provides pseudo-labels via EMA
- **EMA (Exponential Moving Average)**: Maintains teacher model consistency
- **MSE Loss**: Ensures student-teacher prediction alignment

### (B) Self-Rectifying Module
- **Uncertainty Estimation**: Combines structural, epistemic, and divergence uncertainties
- **Rectifier Decoder**: Refines ambiguous regions using uncertainty guidance
- **Prototype Learning**: Maintains prototypes of defect classes
- **Interpretable Fusion**: Combines multi-source information through cross-attention

## 📊 Key Features

✨ **Semi-Supervised Learning** - Leverages unlabeled data efficiently  
🎯 **Uncertainty-Aware** - Focuses on ambiguous regions through multi-source uncertainty  
🔍 **Interpretable** - Provides explainable predictions and well-calibrated uncertainty  
⚡ **Efficient** - Achieves 110 FPS inference speed  
🏆 **State-of-the-Art** - SOTA results on multiple industrial defect datasets  

## 📁 Project Structure

```
PRIF/
├── PRIF.py                 # Main PRIF model implementation
├── train.py                # Training script
├── transform.py            # Data transformations and augmentations
├── dataloder/              # Data loading modules
│   ├── dataloder.py        # Base data loader
│   ├── ISICdataloder.py    # ISIC skin lesion dataset
│   ├── crack500_dataloder.py  # Crack500 dataset
│   ├── gapsdataloder.py    # GAPS dataset
│   ├── keloktordataloder.py    # Kelokted dataset
│   ├── mt_dataloder.py     # MT dataset
│   └── mvtecdataloder.py   # MVTec AD dataset
├── misc/                   # Utility modules
│   ├── losses.py           # Loss functions (EMA, MSE, etc.)
│   ├── metric.py           # Evaluation metrics
│   └── utils.py            # General utilities
└── README.md               # This file
```

## 🚀 Quick Start

### Requirements
- Python 3.7+
- PyTorch
- torchvision
- numpy
- PIL

### Training

```bash
# Train on your dataset
python train.py 
```

