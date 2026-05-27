# 🫁 PneumoScan AI

A deep learning-powered web application that detects **Pneumonia from Chest X-rays** using a fine-tuned **MobileNetV2** model with **GradCAM explainability visualization**.

Built with:
- TensorFlow / Keras
- Flask
- OpenCV
- HTML/CSS/JavaScript

---

# ✨ Features

- 🩻 Upload chest X-ray images
- 🤖 AI-powered pneumonia detection
- 🔥 GradCAM heatmap visualization
- 📊 Confidence score prediction
- 🌌 Modern futuristic frontend UI
- ⚡ Real-time Flask inference pipeline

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

:contentReference[oaicite:0]{index=0}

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

It is **NOT** intended for clinical diagnosis or medical use.

---

# 📸 Screenshots

Add screenshots here later:

- Upload UI
- Prediction Results
- GradCAM Output

---

# 🛠 Future Improvements

- Better model accuracy
- Multi-disease classification
- DICOM support
- Deployment on Render/HuggingFace
- Patient history tracking
- Improved GradCAM overlays

---

# 👩‍💻 Author

Built by Rhea
