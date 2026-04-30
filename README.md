# Multimodal Emotion & Stress Detection System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.0+-green.svg)](https://opencv.org/)

A hybrid deep learning application that synchronizes and analyzes **facial micro-expressions** and **vocal prosody** to predict emotional states and calculate real-time human stress levels.

## 🚀 Overview
Traditional emotion detection often relies on a single modality, which can be easily fooled. This project implements a **Late Fusion Hybrid Architecture** to achieve higher reliability by processing both visual and auditory features simultaneously.

## 🧠 Technical Architecture
The system consists of two specialized neural networks that converge into a final classification layer:

*   **Vision Branch (CNN):** Utilizes a fine-tuned **MobileNetV2** architecture to extract spatial features from 224x224 facial crops.
*   **Audio Branch (MLP):** A 4-layer Multi-Layer Perceptron (MLP) designed to process 40-dimensional **MFCCs** (Mel-frequency cepstral coefficients) for vocal tension analysis.
*   **Fusion Layer:** Concatenates the 128-bit feature vectors from both branches, feeding into a dense classifier for 8-class emotion detection.

## 📊 Performance & Dataset
- **Dataset:** RAVDESS (1,440 synchronized audio-visual samples).
- **Validation Accuracy:** **82.64%** 
- **Inference Speed:** Optimized for real-time performance on CPU.

## 📂 Project Structure
```text
├── models/
│   └── hybrid_model.py       # PyTorch Model Class
├── scripts/
│   ├── preprocess_video.py   # Face extraction & normalization
│   ├── align_dataset.py      # Audio-Visual synchronization logic
│   ├── train.py              # Training & Validation pipeline
│   └── realtime_demo.py      # Live webcam/mic inference script
├── data/
│   ├── raw/                  # Source RAVDESS folders
│   └── processed/            # Synchronized .npy and .jpg files
└── requirements.txt          # Environment dependencies

🛠️ Installation & Usage


Environment: pip install -r requirements.txt

Run Live Demo: python -m scripts.realtime_demo

🔮 Future Scope
Integration with VR: Deploying the model within Virtual Reality environments to create adaptive educational tools.

LSTM Integration: Moving from MFCC mean-pooling to LSTMs for temporal audio analysis.

Stress Dashboard: Developing a Streamlit-based analytics dashboard for long-term stress tracking.
