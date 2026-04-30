# Multimodal Emotion & Stress Detection (Hybrid AI)

This project implements a hybrid deep learning system that analyzes synchronized **video (facial micro-expressions)** and **audio (vocal prosody)** to predict emotional states and calculate a real-time Stress Score.

## 🧠 System Architecture
The system utilizes a **Late Fusion** approach:
1. **Vision Branch:** A 2D/3D CNN (or Pre-trained ResNet) extracts spatial features from cropped facial frames.
2. **Audio Branch:** An LSTM or Wav2Vec2 model processes MFCCs (Mel-frequency cepstral coefficients) to detect vocal tension.
3. **Fusion Layer:** A concatenation layer that merges the outputs of both branches to provide a final classification.



## 🛠 Project Roadmap
- [x] Project Scaffolding & Environment Setup
- [ ] Data Preprocessing (RAVDESS/CREMA-D)
- [ ] Feature Extraction (MFCCs & Face Cropping)
- [ ] Model Training (Vision & Audio Branches)
- [ ] Integration & Late Fusion Implementation
- [ ] Streamlit Dashboard Development

## 📂 Installation
1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate environment: 
   - Windows: `.\venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`

## 📊 Data Source
Currently configured for the **RAVDESS** dataset. Ensure the `data/raw` folder contains the Actor folders (Actor_01 to Actor_24).