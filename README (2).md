# 🎓 Student Performance Prediction — ML Project

A machine learning pipeline that predicts student academic outcomes from a 20K-record dataset. The project covers three prediction tasks: **final score** (regression), **pass/fail** (binary classification), and **final grade** (multi-class classification).

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Models](#models)
- [Evaluation](#evaluation)
- [Requirements](#requirements)
- [Usage](#usage)

---

## Overview

This project applies classical supervised learning techniques to predict student performance across three targets using a single unified preprocessing pipeline. Class imbalance is addressed with SMOTE, and all models are compared on a held-out test set.

---

## Dataset

| Property | Detail |
|---|---|
| File | `Term_Project_Dataset_20K.csv` |
| Records | ~20,000 students |
| Targets | `final_score` (continuous), `final_grade` (multi-class), `pass_fail` (binary) |

---

## Project Structure

```
ML_Project.ipynb       # Main notebook
Term_Project_Dataset_20K.csv
README.md
```

---

## Pipeline

### A. Data Understanding & Exploration
- Descriptive statistics and `df.info()` / `df.describe()`
- Distribution histogram of `final_score`
- Correlation heatmap (Seaborn)
- Identification of low-correlation (irrelevant) features — threshold: |r| < 0.05

### B. Data Preprocessing
- **Missing values** — mean imputation for numerical, most-frequent for categorical
- **Encoding** — `LabelEncoder` for target variables; `pd.get_dummies` (one-hot) for categorical features
- **Scaling** — `StandardScaler` fitted on training set only, applied to val/test
- **Split** — 60% train / 20% validation / 20% test (`train_test_split` with `random_state=42`)
- **Class imbalance** — SMOTE applied separately for binary and multi-class targets

### C. Model Development
Five models trained for binary classification, two for regression, and one for multi-class:

| Task | Models |
|---|---|
| Regression | Linear Regression, Random Forest Regressor |
| Binary Classification | Logistic Regression, KNN, Random Forest, SVM, Decision Tree |
| Multi-class Classification | Random Forest Classifier |

### D. Model Evaluation
- **Regression** — MSE, MAE, R² + residual error scatter plots
- **Binary classification** — Accuracy, Precision, Recall, F1, Confusion Matrix, ROC curve (all models overlaid)
- **Multi-class classification** — Weighted Precision, Recall, F1, Confusion Matrix
- **Feature importance** — Top 10 features from `RandomForestRegressor`

---

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

| Library | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Visualization |
| `scikit-learn` | ML models & metrics |
| `imbalanced-learn` | SMOTE / undersampling |

---

## Usage

1. Clone the repo and place `Term_Project_Dataset_20K.csv` in the root directory.
2. Open `ML_Project.ipynb` in Jupyter Notebook or JupyterLab.
3. Run all cells sequentially (A → B → C → D).

```bash
jupyter notebook ML_Project.ipynb
```

---

## Results Summary

Evaluation results are printed inline in the notebook for each model. Key outputs include:
- ROC curve comparison plot for all binary classifiers
- Feature importance bar chart (top 10 predictors of `final_score`)
- Confusion matrices for both binary and multi-class tasks
