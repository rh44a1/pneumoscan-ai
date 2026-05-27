# 🫁 Chest X-Ray AI Diagnosis

A deep learning web app that classifies chest X-rays into **14 pathological conditions** using a fine-tuned **DenseNet121** model trained on the NIH ChestX-ray14 dataset.

## 📋 Pathologies Detected
| # | Condition |
|---|-----------|
| 1 | Cardiomegaly |
| 2 | Emphysema |
| 3 | Effusion |
| 4 | Hernia |
| 5 | Infiltration |
| 6 | Mass |
| 7 | Nodule |
| 8 | Atelectasis |
| 9 | Pneumothorax |
| 10 | Pleural Thickening |
| 11 | Pneumonia |
| 12 | Fibrosis |
| 13 | Edema |
| 14 | Consolidation |

---

## 🗂️ Project Structure

```
chest-xray-ai/
├── src/
│   ├── data_utils.py        # Data loading, leakage check, generators
│   ├── model.py             # DenseNet121 model definition
│   ├── loss.py              # Weighted binary cross-entropy loss
│   ├── train.py             # Training script
│   ├── evaluate.py          # AUC/ROC evaluation
│   └── gradcam.py           # GradCAM visualization
├── app.py                   # Flask web server
├── templates/
│   └── index.html           # Frontend UI
├── static/                  # CSS / JS assets
├── models/nih/              # Place pretrained_model.h5 here
├── data/nih/                # Place CSVs and images here
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone & open in VS Code
```bash
git clone https://github.com/YOUR_USERNAME/chest-xray-ai.git
cd chest-xray-ai
code .
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add data & model weights
Place these in the correct folders:
- `data/nih/train-small.csv`
- `data/nih/valid-small.csv`
- `data/nih/test.csv`
- `data/nih/images-small/` ← your X-ray images
- `models/nih/pretrained_model.h5` ← pretrained weights
- `models/nih/densenet.hdf5` ← DenseNet base weights

### 5. Run the app
```bash
python app.py
```

Visit **http://localhost:5000** in your browser.

---

## 🧠 Model Architecture
- **Base**: DenseNet121 (pretrained on ImageNet)
- **Head**: GlobalAveragePooling2D → Dense(14, sigmoid)
- **Loss**: Weighted binary cross-entropy (handles class imbalance)
- **Input**: 320×320 RGB (gray-scale X-ray repeated across 3 channels)

---

## 📊 Evaluation
The model is evaluated using **AUC-ROC** per class. Run:
```bash
python src/evaluate.py
```

---

## 🔥 GradCAM Visualization
Heatmaps showing which regions influenced the model's prediction are generated automatically in the web UI.

---

## 🚀 Git Workflow
```bash
git add .
git commit -m "your message"
git push origin main
```
