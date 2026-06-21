# 🏦 Bank Loan Approval Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-green?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

> A complete end-to-end Machine Learning classification project to predict whether a bank customer will accept a personal loan offer — featuring full EDA, feature engineering, and multi-model comparison.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Feature Engineering](#-feature-engineering)
- [Machine Learning Models](#-machine-learning-models)
- [Results & Evaluation](#-results--evaluation)
- [Technologies Used](#-technologies-used)
- [Getting Started](#-getting-started)

---

## 🔍 Project Overview

This project tackles a binary classification problem: **predicting whether a liability customer will buy a personal loan** from a bank, based on demographic and financial attributes.

The goal is to help the retail banking department identify potential loan customers through targeted marketing campaigns, improving conversion rates and reducing campaign costs.

**Target Variable:** `Personal.Loan` — whether the customer accepted the personal loan offer (1 = Yes, 0 = No)

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | Kaggle — Bank Loan Approval (LR, DT, RF and AUC) |
| **Samples** | 5,000 customers |
| **Features** | 14 columns |
| **Target** | `Personal.Loan` (Binary: 0 / 1) |
| **Class Imbalance** | ~9% positive (loan accepted) |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| `ID` | int | Customer unique identifier |
| `Age` | int | Customer age in years |
| `Experience` | int | Years of professional experience |
| `Income` | int | Annual income (in $000s) |
| `ZIP.Code` | int | Customer's ZIP code |
| `Family` | int | Family size |
| `CCAvg` | float | Average monthly credit card spending (in $000s) |
| `Education` | int | Education level (1: Bachelor, 2: Master, 3: Advanced) |
| `Mortgage` | int | Value of house mortgage (in $000s) |
| `Personal.Loan` | int | **Target** — Did the customer accept the loan? |
| `Securities.Account` | int | Does the customer have a securities account? |
| `CD.Account` | int | Does the customer have a certificate of deposit account? |
| `Online` | int | Does the customer use internet banking? |
| `CreditCard` | int | Does the customer use a credit card issued by the bank? |

---

## 📁 Project Structure

```
Bank-Loan-Approval-ili/
│
├── bank-loan-approval-ili.ipynb   # Main Jupyter Notebook (Kaggle)
└── README.md                      # Project documentation
```

---

## 📈 Exploratory Data Analysis (EDA)

The EDA phase covered a thorough investigation of the dataset structure and distributions:

- **Data Inspection:** Shape, data types, null values check, and statistical summary via `df.info()` and `df.describe()`
- **Distribution Analysis:** Histograms with KDE for continuous features (Age, Experience, Income, Mortgage, CCAvg)
- **Correlation Heatmap:** Full feature correlation matrix to identify multicollinearity (notably: Age ↔ Experience = 0.99, Mortgage ↔ log_Mortgage = 0.89)
- **Target Distribution:** Analysis of class imbalance in the `Personal.Loan` variable

Key findings:
- Age and Experience are nearly perfectly correlated (r = 0.99)
- Income and CCAvg show moderate positive correlation (r = 0.65)
- Income has a strong positive relationship with Personal.Loan acceptance

---

## ⚙️ Feature Engineering

| Step | Description |
|---|---|
| Log Transform | Applied `log1p` to `Mortgage` → created `log_Mortgage` to handle right skew |
| Feature Removal | Dropped `Mortgage` (replaced by `log_Mortgage`) and `ID` (non-predictive) |
| Feature Scaling | Applied `StandardScaler` to normalize all numerical features |
| Train/Test Split | 80% training / 20% testing (`random_state=42`) |

---

## 🤖 Machine Learning Models

Two classification models were trained and evaluated:

| Model | Library |
|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` |
| Decision Tree | `sklearn.tree.DecisionTreeClassifier` |

Both models were evaluated on the held-out test set using:
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix (visualized with Seaborn heatmap)

---

## 📊 Results & Evaluation

### Logistic Regression

| Metric | Class 0 (No Loan) | Class 1 (Loan) | Overall |
|---|---|---|---|
| **Precision** | 0.97 | 0.81 | — |
| **Recall** | 0.99 | 0.64 | — |
| **F1-Score** | 0.98 | 0.72 | — |
| **Accuracy** | — | — | **95.56%** |

**Confusion Matrix:**
```
           Predicted 0   Predicted 1
Actual 0      890             13
Actual 1       31             56
```

---

### Decision Tree

| Metric | Class 0 (No Loan) | Class 1 (Loan) | Overall |
|---|---|---|---|
| **Precision** | 0.99 | 0.89 | — |
| **Recall** | 0.99 | 0.87 | — |
| **F1-Score** | 0.99 | 0.88 | — |
| **Accuracy** | — | — | **97.98%** |

**Confusion Matrix:**
```
           Predicted 0   Predicted 1
Actual 0      894              9
Actual 1       11             76
```

---

### Model Comparison Summary

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1 (Class 1) |
|---|---|---|---|---|
| Logistic Regression | 95.56% | 0.81 | 0.64 | 0.72 |
| **Decision Tree** | **97.98%** | **0.89** | **0.87** | **0.88** |

> **🏆 Best Model:** Decision Tree outperformed Logistic Regression across all metrics, particularly on the minority class (loan acceptance), achieving nearly 2.5x better recall for actual loan customers.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.10+** | Core programming language |
| **Pandas** | Data manipulation & analysis |
| **NumPy** | Numerical computations |
| **Matplotlib** | Data visualization |
| **Seaborn** | Statistical visualizations & heatmaps |
| **Scikit-learn** | ML models, preprocessing & evaluation |
| **Jupyter / Kaggle** | Interactive notebook environment |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Run the Notebook

1. Clone the repository:
```bash
git clone https://github.com/HashemIlI/Bank-Loan-Approval-ili.git
cd Bank-Loan-Approval-ili
```

2. Download the dataset from Kaggle:
   - [Bank Loan Approval — LR, DT, RF and AUC](https://www.kaggle.com/datasets/itsmesunil/bank-loan-modelling)
   - Place the CSV in the appropriate path: `/kaggle/input/bank-loan-approval-lr-dt-rf-and-auc/bankloan.csv`

3. Launch Jupyter Notebook:
```bash
jupyter notebook bank-loan-approval-ili.ipynb
```

4. Or run directly on Kaggle:
   [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/)

---

## 👤 Author

**Ahmed Fouad Hashem** — [@HashemIlI](https://github.com/HashemIlI)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  ⭐ If you found this project useful, please consider giving it a star!
</p>
