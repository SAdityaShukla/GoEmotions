# 🎭 GoEmotions — Multi-Label Emotion Classifier

A multi-label emotion classification system trained on Google's **GoEmotions** dataset. The model detects 7 grouped emotion categories from short English text (Reddit comments) using a TF-IDF + Logistic Regression pipeline, deployed via a Streamlit web application.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Running the Streamlit App](#running-the-streamlit-app)
- [Running the Notebook](#running-the-notebook)
- [Emotion Classes](#emotion-classes)
- [File Descriptions](#file-descriptions)

---

## Overview

This project builds a **multi-label emotion classifier** — meaning a single text can be assigned multiple emotion labels simultaneously. The pipeline groups Google's original 27 fine-grained emotion labels into 7 semantically coherent macro-classes, dramatically improving model performance by reducing label sparsity.

**Key contributions:**
- Label consolidation: 27 → 7 grouped emotion classes
- Enhanced TF-IDF features: 50,000 features, bigrams, sublinear scaling
- Per-class threshold tuning on a validation split
- Interactive Streamlit GUI with probability charts and sensitivity analysis

---

## Project Structure

```
go_emotions/
│
├── app.py                        # Streamlit web application
├── GoEmotions_Optimised.ipynb    # Training notebook (Google Colab)
├── go_emotions_model.pkl         # Trained model bundle (pipeline + thresholds)
├── go_emotions_dataset.csv       # GoEmotions dataset (211k Reddit comments)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Dataset

| Attribute | Detail |
|---|---|
| Name | GoEmotions |
| Source | Google Research (2020) |
| Total samples | 211,225 Reddit comments |
| Language | English |
| Original labels | 27 fine-grained emotions + Neutral |
| Grouped labels | 7 macro-classes (used in this project) |
| Training set | ~165,000 samples (80%) |
| Test set | ~41,000 samples (20%) |
| Avg. comment length | ~15 words |

> **Citation:** Demszky et al. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL 2020.

---

## Model Architecture

```
Raw Text
    │
    ▼
Text Cleaning
    (lowercase → remove URLs → filter special chars → collapse whitespace)
    │
    ▼
TF-IDF Vectoriser
    (max_features=50,000 · ngram_range=(1,2) · sublinear_tf=True · min_df=3)
    │
    ▼
OneVsRest Classifier
    (7 independent binary Logistic Regression models)
    (C=5.0 · class_weight='balanced' · solver='lbfgs' · max_iter=1000)
    │
    ▼
Per-Class Threshold Tuning
    (grid search over [0.20, 0.70] · step 0.02 · maximise F1 on validation set)
    │
    ▼
Multi-Label Prediction  [0 or 1 per class]
```

**Why not deep learning (BiLSTM / BERT)?**

Reddit comments average ~15 words. TF-IDF + Logistic Regression handles short text extremely efficiently, trains in under 3 minutes on CPU, and achieves competitive Micro-F1 without requiring a GPU. BERT adds ~0.05–0.10 Micro-F1 at the cost of 60+ minutes of GPU training.

---

## Results

| Metric | Baseline (28 classes) | Optimised (7 classes) |
|---|---|---|
| Micro-F1 | 0.1324 | **0.5454** |
| Macro-F1 | 0.0892 | **0.5045** |
| Exact-Match Accuracy | 0.0815 | **0.3065** |
| Per-Label Accuracy | 0.7210 | **0.8265** |
| Training Time | ~5 min | ~3 min |

### Per-Class F1 (Optimised Model)

| Emotion Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Positive_All | 0.67 | 0.69 | **0.68** |
| Joy_All | 0.48 | 0.64 | 0.55 |
| Anger_Disgust | 0.42 | 0.65 | 0.51 |
| Neutral | 0.41 | 0.72 | 0.52 |
| Ambiguous | 0.42 | 0.55 | 0.47 |
| Sadness_All | 0.36 | 0.57 | 0.44 |
| Fear_Nervous | 0.26 | 0.54 | 0.35 |

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone or download the project
git clone https://github.com/your-username/go-emotions-classifier.git
cd go-emotions-classifier

# 2. Create a virtual environment (recommended)
python -m venv venv

# Activate — Mac/Linux
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Streamlit App

Make sure `go_emotions_model.pkl` is in the same folder as `app.py`, then:

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

### App Features

| Feature | Description |
|---|---|
| Text input | Enter any sentence or paste text |
| Quick examples | 8 one-click example sentences |
| Emotion chips | Detected emotions shown with confidence % |
| Probability chart | Bar chart of all 7 class probabilities |
| Threshold slider | Adjust detection sensitivity in real time |
| Dominant emotion | Summary of the strongest detected signal |
| Cleaned text view | Shows exactly what the model receives |

---

## Running the Notebook

The training notebook `GoEmotions_Optimised.ipynb` is designed for **Google Colab**.

1. Upload the notebook to [colab.research.google.com](https://colab.research.google.com)
2. Upload `go_emotions_dataset.csv` to your Google Drive
3. Update the `path` variable in Cell 1 to point to your CSV location:
   ```python
   path = "/content/drive/MyDrive/your_folder/go_emotions_dataset.csv"
   ```
4. Run all cells top to bottom
5. The trained model will be saved as `go_emotions_model.pkl` and downloaded automatically

**Expected runtime:** ~3 minutes on Colab CPU (no GPU needed)

---

## Emotion Classes

| Class | Sub-emotions | Emoji |
|---|---|---|
| `Positive_All` | admiration, approval, gratitude, love, optimism, relief, pride, caring, desire | 😊 |
| `Joy_All` | amusement, excitement, joy | 😄 |
| `Ambiguous` | realization, surprise, curiosity, confusion | 🤔 |
| `Sadness_All` | disappointment, grief, remorse, sadness | 😢 |
| `Anger_Disgust` | anger, annoyance, disapproval, disgust | 😠 |
| `Fear_Nervous` | fear, nervousness | 😨 |
| `neutral` | no strong emotion | 😐 |

---

## File Descriptions

| File | Description |
|---|---|
| `app.py` | Streamlit GUI — loads the pickle, accepts user input, shows predictions and charts |
| `GoEmotions_Optimised.ipynb` | Full training pipeline — data loading, cleaning, training, threshold tuning, evaluation, saving |
| `go_emotions_model.pkl` | Serialised bundle containing: trained pipeline (TF-IDF + OneVsRest LR), per-class thresholds, class names |
| `go_emotions_dataset.csv` | Raw GoEmotions dataset — 211k Reddit comments with 28 emotion columns |
| `requirements.txt` | All Python package dependencies with pinned versions |

### What's inside `go_emotions_model.pkl`

```python
import pickle

with open("go_emotions_model.pkl", "rb") as f:
    bundle = pickle.load(f)

# bundle keys:
# 'pipeline'         → sklearn Pipeline (TfidfVectorizer + OneVsRestClassifier)
# 'best_thresholds'  → numpy array of shape (7,) — per-class decision thresholds
# 'major_classes'    → list of 7 class name strings
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| ML framework | scikit-learn 1.6.1 |
| Feature extraction | TF-IDF (50k features, bigrams) |
| Classifier | OneVsRest Logistic Regression |
| Data manipulation | pandas, numpy |
| Web app | Streamlit 1.35 |
| Charts | Plotly 5.22 |
| Serialisation | pickle (stdlib) |
| Training environment | Google Colab |

---

## Acknowledgements

- **GoEmotions Dataset** — Demszky et al., Google Research, 2020
- **scikit-learn** — Pedregosa et al., JMLR 12, 2011
- **Streamlit** — [streamlit.io](https://streamlit.io)
