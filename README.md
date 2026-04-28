# 🌿 Crop Disease Detection using Deep Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-97.8%25-brightgreen.svg)
![Dataset](https://img.shields.io/badge/Dataset-PlantVillage-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

> A deep learning-based system for automated crop disease classification using CNN architectures (ResNet50, VGG16, InceptionV3) trained on the PlantVillage dataset.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Model Architectures](#model-architectures)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Future Work](#future-work)
- [References](#references)

---

## 🔍 Overview

Crop diseases cause **20–40% annual crop loss** globally, resulting in over **$220 billion** in economic damage and affecting **800 million+** people facing food insecurity. Traditional manual inspection is time-consuming, expensive, and not scalable.

This project builds an AI-powered system that:
- Detects and classifies **38 crop disease categories** from leaf images
- Uses **Transfer Learning** with pre-trained CNN models
- Achieves up to **97.8% accuracy** on the PlantVillage dataset
- Can be deployed on **mobile devices** for real-time field diagnosis

---

## 📦 Dataset

**PlantVillage Dataset**
| Property | Value |
|----------|-------|
| Total Images | 54,306 |
| Disease Classes | 38 |
| Crop Species | 14 |
| Image Types | Color, Grayscale, Segmented |

**Data Split:**
- Training: 70%
- Validation: 15%
- Test: 15%

**Augmentation Techniques:**
- Random horizontal/vertical flipping
- Rotation (±30°)
- Brightness & contrast adjustment
- Zoom and color jitter

---

## 🧠 Model Architectures

| Model | Layers | Parameters | Accuracy | F1-Score |
|-------|--------|------------|----------|----------|
| **ResNet-50** ⭐ | 50 | 25.6M | **97.8%** | **97.7%** |
| InceptionV3 | 48 | 23.8M | 96.2% | 96.2% |
| VGG-16 | 16 | 138M | 95.4% | 95.3% |

> ⭐ ResNet-50 is the best performer thanks to its deep residual connections that prevent vanishing gradient issues.

---

## 📊 Results

- ✅ All models exceeded **95% accuracy**
- ✅ Transfer learning from ImageNet significantly reduced training time
- ✅ Data augmentation reduced overfitting substantially
- ✅ ResNet-50 achieved the highest accuracy at **97.8%**

---

## 📁 Project Structure

```
crop-disease-detection/
│
├── data/                        # Dataset loading & preprocessing
│   └── dataset_loader.py
│
├── models/                      # Model definitions
│   ├── resnet50_model.py
│   ├── vgg16_model.py
│   └── inceptionv3_model.py
│
├── utils/                       # Helper utilities
│   ├── data_augmentation.py
│   ├── plot_results.py
│   └── grad_cam.py
│
├── notebooks/                   # Jupyter notebooks
│   └── crop_disease_detection.ipynb
│
├── results/                     # Saved model weights & plots
│
├── train.py                     # Training script
├── predict.py                   # Single image inference
├── evaluate.py                  # Model evaluation
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/crop-disease-detection.git
cd crop-disease-detection

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Train the Model
```bash
python train.py --model resnet50 --epochs 30 --batch_size 32
```

### Evaluate the Model
```bash
python evaluate.py --model resnet50 --weights results/resnet50_best.h5
```

### Predict on a Single Image
```bash
python predict.py --image path/to/leaf_image.jpg --model resnet50
```

---

## 🔮 Future Work

- 🔬 Expand to 100+ disease classes with more crop varieties
- 🤖 Develop lightweight MobileNet/EfficientNet versions for low-end devices
- 🌍 Real-world field validation with farmers across diverse agro-climatic zones
- 📡 Integrate satellite imagery for large-scale monitoring

---

## 📚 References

- Hughes & Salathé (2015) – PlantVillage Dataset
- Mohanty et al. (2016) – Deep Learning for Plant Disease Recognition
- He et al. (2016) – ResNet: Deep Residual Learning for Image Recognition
- Simonyan & Zisserman (2015) – VGGNet
- Szegedy et al. (2016) – InceptionV3
- Ferentinos (2018) – Deep Learning Models for Plant Diagnosis
- Too et al. (2019) – Comparative Study of CNNs for Plant Disease Detection

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**Your Name**  
B.Tech Computer Science | Capstone Project 2024  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)
