---

# 🧠 Local LLM Integration (Ollama + LLaVA)

This project also integrates a local multimodal LLM using Ollama.

The Vision-Language Model analyzes uploaded chest X-rays and provides:
- independent image reasoning
- radiology-style explanations
- CNN prediction verification

## Install Ollama

Download Ollama:

:contentReference[oaicite:0]{index=0}

---

## Run LLaVA

```bash
ollama run llava
```

Keep the Ollama terminal running while using the Flask application.

---

## Example Workflow

```text
Chest X-ray
    ↓

CNN Classification
(MobileNetV2)

    ↓

GradCAM Visualization

    ↓

LLaVA Multimodal Analysis

    ↓

Medical Explanation
```

---

## Example Output

```text
Prediction:
PNEUMONIA (91%)

LLaVA Analysis:
Patchy bilateral lower-lobe opacities are present with diffuse
parenchymal infiltrates, findings that may be consistent with
infectious pneumonia. The visual features generally align with
the CNN prediction.
```

---