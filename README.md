# 🫁 PneumoScan AI

A deep learning-powered web application that detects **Pneumonia from Chest X-rays** using a fine-tuned **MobileNetV2** model with **GradCAM explainability visualization** and **local multimodal LLM analysis using Ollama + LLaVA**.

Built with:
- TensorFlow / Keras
- Flask
- OpenCV
- Ollama
- LLaVA
- HTML/CSS/JavaScript

---

# ✨ Features

- 🩻 Upload chest X-ray images
- 🤖 AI-powered pneumonia detection
- 🔥 GradCAM heatmap visualization
- 🧠 Local multimodal LLM analysis
- 📊 Confidence score prediction
- 🌌 Modern futuristic frontend UI
- ⚡ Real-time Flask inference pipeline
- 🔍 Radiology-style AI explanations

---

# 🧠 Model Architecture

The classifier uses:

- **MobileNetV2** (transfer learning backbone)
- Binary classification:
  - NORMAL
  - PNEUMONIA

### Training Details

- Image size: `224x224`
- Loss: `binary_crossentropy`
- Optimizer: `Adam`
- Transfer Learning with partial fine-tuning
- GradCAM for interpretability

---

# 🧠 Local LLM Integration (Ollama + LLaVA)

This project integrates a local multimodal LLM using Ollama.

The Vision-Language Model provides:
- chest X-ray reasoning
- radiology-style explanations
- CNN prediction verification

---

## Install Ollama

Download Ollama from:

https://ollama.com/download

---

## Run LLaVA

```bash
ollama run llava
```

Keep the Ollama terminal running while using the Flask application.

---

## AI Pipeline

```text
Chest X-ray
    ↓
CNN Classification
    ↓
GradCAM Visualization
    ↓
LLaVA Analysis
    ↓
Medical Explanation
```

---

## Example Output

```text
Prediction = PNEUMONIA (91%)

LLaVA Analysis:
Patchy bilateral lower-lobe opacities with diffuse infiltrates
may be consistent with infectious pneumonia. Findings generally
align with the CNN prediction.
```

---

# 📂 Project Structure

```bash
chest-proj/
│
├── data/
├── models/
│
├── src/
│   ├── model.py
│   ├── train.py
│   ├── gradcam.py
│   └── evaluate.py
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
└── README.md
```

---

# 🚀 Installation

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/pneumoscan-ai.git
cd pneumoscan-ai
```

---

## 2. Create virtual environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📊 Dataset

This project uses the Kaggle Chest X-ray Pneumonia dataset:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Place the dataset inside:

```bash
data/
    train/
    val/
    test/
```

---

# 🏋️ Train the Model

```bash
python src/train.py
```

The trained model will be saved to:

```bash
models/pneumonia_model.h5
```

---

# 🌐 Run the Web App

## Terminal 1

```bash
ollama run llava
```

---

## Terminal 2

```bash
python app.py
```

Open in browser:

```bash
http://127.0.0.1:5000
```

---

# 🔥 GradCAM Visualization

GradCAM heatmaps are generated to highlight the lung regions that most influenced the model prediction.

This helps improve interpretability and transparency of the AI model.

---

# ⚠️ Disclaimer

This project is intended for:
- educational purposes
- AI experimentation
- research demonstrations

It is NOT intended for clinical diagnosis or medical use.

---

# 📸 Screenshots

Add screenshots here later:
- Upload UI
- Prediction Results
- GradCAM Output
- LLaVA Analysis Panel

---

# 🛠 Future Improvements

- Better model accuracy
- Multi-disease classification
- DICOM support
- Deployment on Render/HuggingFace
- Faster multimodal inference
- Improved GradCAM overlays
- Medical report PDF generation

---

# 👩‍💻 Author

Built by Rhea