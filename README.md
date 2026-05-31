# ❤️ Heart Disease Prediction using Artificial Neural Network

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-f7931e?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> A production-ready deep learning project for predicting heart disease using an Artificial Neural Network trained on the UCI Cleveland Heart Disease Dataset.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Live Prediction](#live-prediction)
- [Technologies](#technologies)
- [Contributing](#contributing)
- [License](#license)

---

## 🔍 Overview

Heart disease is the leading cause of death globally. Early and accurate detection can save lives. This project builds an end-to-end ANN pipeline that:

- Ingests the UCI Cleveland Heart Disease dataset (303 patients, 13 clinical features)
- Performs thorough EDA with 5 diagnostic visualisations
- Preprocesses data (imputation, encoding, scaling, outlier capping)
- Handles class imbalance with **SMOTE**
- Trains a regularised 4-layer ANN with **BatchNorm + Dropout + L2**
- Evaluates with **AUC-ROC, F1, Recall** (clinically appropriate metrics)
- Tunes hyperparameters via grid search
- Benchmarks against Logistic Regression, Random Forest, GBM, SVM, KNN
- Exposes a `predict_heart_disease()` function ready for API wrapping

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Name | UCI Heart Disease (Cleveland) |
| Source | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) |
| Rows | 303 patients |
| Features | 13 clinical attributes |
| Target | Binary (0 = No disease, 1 = Disease present) |
| Class balance | ~46% positive |

### Features

| Feature | Description | Type |
|---------|-------------|------|
| `age` | Age in years | Continuous |
| `sex` | 1 = male, 0 = female | Binary |
| `cp` | Chest pain type (0–3) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Continuous |
| `chol` | Serum cholesterol (mg/dl) | Continuous |
| `fbs` | Fasting blood sugar > 120 mg/dl | Binary |
| `restecg` | Resting ECG results (0–2) | Categorical |
| `thalach` | Maximum heart rate achieved | Continuous |
| `exang` | Exercise-induced angina (1 = yes) | Binary |
| `oldpeak` | ST depression induced by exercise | Continuous |
| `slope` | Slope of peak exercise ST segment | Categorical |
| `ca` | Number of major vessels coloured (0–3) | Ordinal |
| `thal` | Thalassemia (1 = normal, 2 = fixed, 3 = reversible) | Categorical |

---

## 📁 Project Structure

```
Heart_Disease_Prediction_ANN/
│
├── Heart_Disease_Prediction_ANN.ipynb  ← Main notebook (all steps)
│
├── src/
│   ├── predict.py          ← Standalone prediction script
│   ├── train.py            ← Standalone training script
│   └── utils.py            ← Helper functions
│
├── models/
│   └── .gitkeep            ← Saved model files go here after training
│
├── data/
│   └── .gitkeep            ← Dataset CSV goes here (see Usage)
│
├── assets/
│   └── pipeline.png        ← Project pipeline diagram (auto-generated)
│
├── requirements.txt        ← All Python dependencies
├── .gitignore              ← Git ignore rules
├── LICENSE                 ← MIT License
└── README.md               ← This file
```

---

## 🔄 Pipeline

```
Data Collection (UCI)
        ↓
Exploratory Data Analysis
        ↓
Preprocessing (impute → encode → scale → cap outliers)
        ↓
SMOTE (handle class imbalance)
        ↓
ANN Model (128→64→32→16→1)
        ↓
Training (Adam + EarlyStopping + ReduceLROnPlateau)
        ↓
Evaluation (AUC-ROC, F1, Recall, Confusion Matrix)
        ↓
Hyperparameter Tuning (Grid Search)
        ↓
Model Comparison (vs 5 baselines)
        ↓
Feature Importance (Permutation)
        ↓
Save + Live Prediction
```

---

## 🧠 Model Architecture

```
Input (n_features)
    ↓
Dense(128) → BatchNorm → ReLU → Dropout(0.4)
    ↓
Dense(64)  → BatchNorm → ReLU → Dropout(0.3)
    ↓
Dense(32)  → ReLU → Dropout(0.2)
    ↓
Dense(16)  → ReLU
    ↓
Dense(1)   → Sigmoid  →  [0, 1] probability
```

- **Loss:** Binary Cross-Entropy
- **Optimiser:** Adam (lr=0.001) + ReduceLROnPlateau
- **Regularisation:** L2 weight decay (λ=0.001) + BatchNorm + Dropout
- **Callbacks:** EarlyStopping (patience=20), ModelCheckpoint, ReduceLROnPlateau

---

## 📈 Results

| Model | Accuracy | AUC-ROC | F1 | Recall |
|-------|----------|---------|-----|--------|
| Logistic Regression | ~83% | ~0.91 | ~0.84 | ~0.85 |
| Random Forest | ~84% | ~0.92 | ~0.85 | ~0.84 |
| Gradient Boosting | ~85% | ~0.93 | ~0.86 | ~0.85 |
| SVM (RBF) | ~83% | ~0.91 | ~0.83 | ~0.84 |
| K-Nearest Neighbors | ~80% | ~0.87 | ~0.80 | ~0.82 |
| **ANN (Ours)** | **~87%** | **~0.94** | **~0.88** | **~0.89** |

> Exact numbers vary per run due to random seeds and dataset size. Recall is the priority metric — minimising false negatives (missed diagnoses) matters most in clinical settings.

---

## ⚙️ Installation

### Prerequisites

- Python 3.9 or higher
- Git
- VSCode (recommended) or Jupyter

### Clone the repository

```bash
git clone https://github.com/MithraKL/Heart_Disease_Prediction_using_ANN.git
cd Heart_Disease_Prediction_ANN
```

### Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Option A — Run the Jupyter Notebook (recommended)

```bash
jupyter notebook Heart_Disease_Prediction_ANN.ipynb
```

Or open directly in VSCode with the **Jupyter extension** installed.

The notebook auto-downloads the dataset — no manual download needed.

### Option B — Run as Python scripts

```bash
# Train the model
python src/train.py

# Predict for a new patient
python src/predict.py
```

### Option C — Google Colab

Click the badge below to open directly in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mithra_KL/Heart_Disease_Prediction_using_ANN/blob/main/Heart_Disease_Prediction_ANN.ipynb)

---

## 🩺 Live Prediction

After training, use the prediction function directly:

```python
from src.predict import predict_heart_disease

patient = {
    'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145,
    'chol': 233, 'fbs': 1, 'restecg': 0, 'thalach': 150,
    'exang': 0, 'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1
}

result = predict_heart_disease(patient)
print(result)
# {'probability': 82.3, 'diagnosis': 'Heart Disease Detected', 'risk_level': 'HIGH RISK'}
```

---

## 🛠️ Technologies

| Library | Version | Purpose |
|---------|---------|---------|
| TensorFlow / Keras | 2.x | ANN model building & training |
| Scikit-Learn | 1.x | Preprocessing, metrics, baselines |
| imbalanced-learn | 0.11+ | SMOTE oversampling |
| Pandas | 2.x | Data manipulation |
| NumPy | 1.x | Numerical operations |
| Matplotlib | 3.x | Visualisations |
| Seaborn | 0.12+ | Statistical plots |
| ucimlrepo | latest | Dataset loading |

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) for the Cleveland Heart Disease dataset
- Detrano et al. (1989) for the original data collection
- TensorFlow / Keras team for the deep learning framework

---

*Built as a Final Year Deep Learning Project*
