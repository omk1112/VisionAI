# VisionAI — AI-Powered Chest X-ray Classification

<p align="center">
  <strong>A deep learning research application for exploring chest X-ray image classification.</strong>
</p>

<p align="center">
  <a href="https://visionai11.streamlit.app/"><strong>🚀 Launch VisionAI</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/omk1112/VisionAI">GitHub Repository</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Architecture-MobileNetV2-2E8B57" alt="MobileNetV2">
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Status-Live-brightgreen" alt="Live">
</p>

---

## Live application

**Try it here:** [https://visionai11.streamlit.app/](https://visionai11.streamlit.app/)

VisionAI is an academic computer-vision project that uses a trained MobileNetV2-based model to classify chest X-ray images into four dataset categories. The Streamlit interface lets users upload an image, run inference, inspect the predicted class and review the model's class-wise output scores.

## What it does

- **Four-category classification** — COVID, Normal, Lung Opacity and Viral Pneumonia.
- **Image upload and preview** — accepts JPG, JPEG and PNG files, with a 10 MB upload limit.
- **Model inference** — preprocesses the uploaded image and passes it to the trained Keras model.
- **Result visualization** — presents the predicted category, class-wise scores and a comparison chart.
- **Model insights** — provides an overview of the model architecture and output categories.
- **Methodology** — explains the image-preprocessing and inference workflow.
- **Session history** — displays recent analyses during the current app session.

## Application preview

Open the [live VisionAI application](https://visionai11.streamlit.app/) to explore the current interface.

<!-- Add screenshots to a screenshots/ directory and replace this note with:
![VisionAI image analysis interface](screenshots/analysis.png)
-->

## Classification categories

The model returns scores for these four classes. The class order is important and matches the model's training configuration.

| Output index | Class |
|---:|---|
| 0 | COVID |
| 1 | Normal |
| 2 | Lung Opacity |
| 3 | Viral Pneumonia |

## Model architecture

VisionAI uses **MobileNetV2** as a transfer-learning feature extractor, followed by a compact classification head.

| Component | Configuration |
|---|---|
| Input | 224 × 224 × 3 |
| Feature extractor | MobileNetV2 |
| Pooling | Global Average Pooling |
| Regularization | Dropout |
| Output layer | Dense, 4 units |
| Model format | Keras `.keras` |
| Total parameters | 2,263,108 |
| Trainable parameters | 5,124 |
| Non-trainable parameters | 2,257,984 |

### Inference preprocessing

To keep inference consistent with the training pipeline, uploaded images are processed as follows:

1. Decode the image as a single grayscale channel.
2. Resize it to 224 × 224 pixels using bilinear interpolation.
3. Convert the grayscale image to three-channel RGB.
4. Apply the MobileNetV2 `preprocess_input` transformation.
5. Add a batch dimension and run model inference.

## Dataset

The project uses the [COVID-19 Radiography Database on Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

| Category | Images |
|---|---:|
| COVID | 3,616 |
| Normal | 10,192 |
| Lung Opacity | 6,012 |
| Viral Pneumonia | 1,345 |
| **Total** | **21,165** |

These are dataset image counts, not a claim about the number of independent patients.

## Evaluation results

The model achieved the following results on the project's held-out test set:

| Metric | Result |
|---|---:|
| Test accuracy | 86.96% |
| Macro ROC-AUC | 0.9754 |
| Weighted ROC-AUC | 0.9663 |

These figures describe performance on the project's evaluation split only. They do not establish clinical validity or guarantee performance on images from other hospitals, devices or populations.

## Technology stack

- **Python** — application and model-inference code
- **TensorFlow / Keras** — model loading and inference
- **MobileNetV2** — transfer-learning architecture
- **Streamlit** — interactive web application
- **NumPy** — numerical operations
- **Pandas** — results and history tables
- **Pillow** — image loading and preview
- **Git and GitHub** — version control and source hosting

## Repository structure

```text
VisionAI/
├── app.py
│   └── Streamlit application
├── best_model.keras
│   └── Trained four-class classification model
├── requirements.txt
│   └── Python dependencies
├── COVID19_Computer_Vision_Project.ipynb
│   └── Model development and experiments
├── .gitignore
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/omk1112/VisionAI.git
cd VisionAI
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the application

```bash
python -m streamlit run app.py
```

Then open the local address printed in the terminal, usually [http://localhost:8501](http://localhost:8501).

## Deployment

The live application is hosted on **Streamlit Community Cloud** and connected to this GitHub repository.

- **Repository:** [omk1112/VisionAI](https://github.com/omk1112/VisionAI)
- **Entrypoint:** `app.py`
- **Dependencies:** `requirements.txt`
- **Live URL:** [visionai11.streamlit.app](https://visionai11.streamlit.app/)

Streamlit Community Cloud installs the Python packages declared in the repository's `requirements.txt`. Changes pushed to the connected GitHub branch are used to update the deployed app.

## Possible future improvements

- Add Grad-CAM visual explanations to help explore which image regions influence model outputs.
- Evaluate the model on independent external datasets.
- Add per-class precision, recall, F1-score and confusion-matrix reporting.
- Compare additional model architectures and training strategies.
- Improve robustness testing across image sources and acquisition conditions.

## Medical and research disclaimer

**VisionAI is an academic research and educational prototype. It is not a clinically validated medical device and must not be used to diagnose, rule out, monitor or treat any medical condition.**

The displayed class scores are model outputs, not calibrated clinical probabilities or measures of disease certainty. Predictions can be wrong, and performance on real-world clinical images may differ from the reported test results. Do not use this application to make medical decisions. Always seek advice from a qualified healthcare professional.

## Author

**Omshree Kumar**

- GitHub: [@omk1112](https://github.com/omk1112)
- Project: [VisionAI](https://github.com/omk1112/VisionAI)
- Live demo: [visionai11.streamlit.app](https://visionai11.streamlit.app/)

---

<p align="center">
  Built with Python, TensorFlow, MobileNetV2 and Streamlit.
  <br>
  If you find this project interesting, consider giving the repository a ⭐.
</p>
