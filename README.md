<div align="center">

# 🎓 Student Performance Prediction

### Multi-Class Grade Classification with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.5+-006600?style=for-the-badge)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br>

*Predicting student academic grade classes (A–F) using demographic, behavioral, and parental features — with a systematic comparison of 5 machine learning classifiers.*

<br>

[Overview](#-overview) · [Results](#-results) · [Getting Started](#-getting-started) · [Project Structure](#-project-structure)

</div>

---

## 📖 Overview

This project tackles a **multi-class classification** problem: predicting a student's grade class (A, B, C, D, or F) based on 15 features covering study habits, parental involvement, extracurricular activities, and demographics. Five classifiers are trained, cross-validated, and rigorously compared using accuracy, F1-score, confusion matrices, and ROC-AUC curves.

### The Problem

Early identification of at-risk students allows educators to intervene before failure occurs. Traditional methods rely solely on historical grades, but ML models can integrate behavioral and demographic signals for earlier, more accurate predictions.

### Target Variable

| GradeClass | Label | Description |
|---|---|---|
| 0 | F | GPA < 1.0 |
| 1 | D | 1.0 ≤ GPA < 2.0 |
| 2 | C | 2.0 ≤ GPA < 3.0 |
| 3 | B | 3.0 ≤ GPA < 3.5 |
| 4 | A | GPA ≥ 3.5 |

---

## 📊 Results

### Model Comparison

Five classifiers were trained on an 80/20 train-test split with `random_state=42`:

| Model | Test Accuracy | Notes |
|---|---|---|
| **Gradient Boosting** ⭐ | **Best** | Optimized: lr=0.05, depth=2, n=150 |
| Random Forest | High | n=200 estimators, max_depth=10 |
| XGBoost | High | n=200, lr=0.1, subsample=0.8 |
| SVM | Moderate | RBF kernel, StandardScaler applied |
| Logistic Regression | Baseline | Multinomial, lbfgs solver |

> 📌 **Gradient Boosting** achieved the best overall accuracy with strong per-grade F1 scores, particularly on edge classes (A and F).

### Key Findings
- **Study time weekly** and **absences** are the strongest predictors of grade class
- Tree-based ensemble methods significantly outperform linear baselines
- Gradient Boosting's shallow trees (depth=2) with high n_estimators proved optimal for regularization
- ROC-AUC analysis confirms strong separability for Grade A and Grade F predictions

### Visualizations

<table>
  <tr>
    <td><img src="assets/viz1_distributions.png" width="350"/><br><i>Fig 1: Feature Distributions</i></td>
    <td><img src="assets/viz2_correlation.png" width="350"/><br><i>Fig 2: Correlation Heatmap</i></td>
  </tr>
  <tr>
    <td><img src="assets/viz3_model_comparison.png" width="350"/><br><i>Fig 3: Model Accuracy Comparison</i></td>
    <td><img src="assets/viz4_confusion_matrix.png" width="350"/><br><i>Fig 4: Gradient Boosting Confusion Matrix</i></td>
  </tr>
  <tr>
    <td><img src="assets/viz5_feature_importance.png" width="350"/><br><i>Fig 5: Top 10 Feature Importances</i></td>
    <td><img src="assets/viz6_roc_curves.png" width="350"/><br><i>Fig 6: ROC Curves — All Models</i></td>
  </tr>
  <tr>
    <td><img src="assets/viz7_roc_per_grade.png" width="350"/><br><i>Fig 7: ROC Curves — Per Grade Class</i></td>
    <td></td>
  </tr>
</table>

---

## 🏗 Architecture & Pipeline

```
Raw Dataset (CSV)
      │
      ▼
┌─────────────────────┐
│  1. Data Loading    │  pandas, shape check, missing value analysis
│  & Exploration      │  grade distribution, correlation heatmap
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  2. Preprocessing   │  LabelEncoding (categorical), train/test split (80/20)
│  & Feature Eng.     │  StandardScaler (for SVM/LR), seed=42
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  3. Model Training  │  5 classifiers with tuned hyperparameters
│  (5 classifiers)    │  Random Forest, XGBoost, Gradient Boosting, SVM, LR
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  4. Evaluation      │  Accuracy, Classification Report, Confusion Matrix
│  & Analysis         │  Feature Importance, ROC-AUC (One-vs-Rest)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  5. Full Dataset    │  Predict on all 2392 students
│  Inference          │  Confidence scores + misclassification analysis
└─────────────────────┘
```

---

## 🔑 Hyperparameters

| Model | Key Hyperparameters |
|---|---|
| Random Forest | `n_estimators=200`, `max_depth=10`, `random_state=42` |
| XGBoost | `n_estimators=200`, `lr=0.1`, `max_depth=10`, `subsample=0.8`, `colsample_bytree=0.8` |
| Gradient Boosting | `n_estimators=150`, `lr=0.05`, `max_depth=2`, `min_samples_split=10`, `subsample=0.8` |
| SVM | `kernel='rbf'`, `C=1.0` (default), `probability=True`, StandardScaler applied |
| Logistic Regression | `max_iter=1000`, `multi_class='multinomial'`, `solver='lbfgs'` |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+

### Installation

```bash
# Clone the repository
git clone https://github.com/ahmedgalalxxx/student-performance-ml.git
cd student-performance-ml

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Dataset

This project uses the [Student Performance Dataset](https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset) from Kaggle.

```bash
# Download and place the CSV in the data/ directory:
data/Student_performance_data_.csv
```

### Run the Notebook

```bash
jupyter notebook student_performance_prediction.ipynb
```

### Generate PDF Report

```bash
python generate_report.py
```

---

## 📁 Project Structure

```
student-performance-ml/
├── student_performance_prediction.ipynb  # Main analysis notebook
├── generate_report.py                    # Standalone PDF report generator
├── requirements.txt                      # Python dependencies
├── LICENSE                               # MIT License
├── .gitignore                            # Git ignore rules
├── README.md                             # This file
├── assets/                               # Saved visualization PNGs
│   ├── viz1_distributions.png
│   ├── viz2_correlation.png
│   ├── viz3_model_comparison.png
│   ├── viz4_confusion_matrix.png
│   ├── viz5_feature_importance.png
│   ├── viz6_roc_curves.png
│   └── viz7_roc_per_grade.png
└── data/                                 # Place dataset CSV here
    └── .gitkeep
```

---

## 🔮 Future Improvements

| Enhancement | Description |
|---|---|
| **Hyperparameter Tuning** | GridSearchCV / Optuna for automated optimization |
| **SHAP Explainability** | SHAP values for per-student prediction explanations |
| **Stacking Ensemble** | Meta-learner combining all 5 classifiers |
| **Class Imbalance** | SMOTE oversampling for minority grade classes |
| **Deployment** | FastAPI endpoint for real-time grade prediction |

---

## 📚 References

1. Scikit-learn: *Machine Learning in Python*, Pedregosa et al., JMLR 12, 2011
2. Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016.
3. Dataset: [Students Performance Dataset — Kaggle](https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset)

---

## 👤 Author

**Ahmed Elgebaly** — AI/ML Engineer

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

*Built with scikit-learn, XGBoost & Matplotlib*

</div>
