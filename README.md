<div align="center">

# 🔗 Algorithmic Bias in Blockchain-Based Credit Scoring Systems

### An Empirical Investigation for Emerging Economies

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)](https://xgboost.readthedocs.io/)
[![Fairlearn](https://img.shields.io/badge/Fairlearn-0.9-purple)](https://fairlearn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-0.44-red)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Muhammad Afzaal Asghar · Roll No: 23i-5533 · BSFT-6A**  
National University of Computer and Emerging Sciences (FAST), Islamabad

🌐 **[View Project Website](https://sites.google.com/isb.nu.edu.pk/algorithmic-bias-in-blockchain/home)**

</div>

---

## 📖 About This Project

Over **1.4 billion adults** worldwide have no access to formal credit — not because they are untrustworthy borrowers, but because they are invisible to systems that only recognize bank statements and credit card histories.

Blockchain-based credit scoring promised to change that. But when you look closely, it trades one exclusion problem for another — if you have no on-chain transaction history, you still don't exist to these systems.

This research digs into that contradiction. Through a review of **20 peer-reviewed studies** and a hands-on machine learning pipeline, it examines how data availability, model design, and technological access quietly shape who gets credit and who doesn't — particularly in **South Asia, Sub-Saharan Africa, and Latin America**.

The core experiment trains **four models** — Logistic Regression, XGBoost, Neural Network, and a Fairness-Constrained XGBoost — measuring both predictive accuracy and fairness across gender, geography, and socioeconomic status.

> **Key Result:** Fairness-constrained XGBoost reduces Demographic Parity Difference by **34.2%** with only **1.8 percentage points** of AUC-ROC loss — proving fairness and accuracy are not opposites.

---

## 🗂️ Repository Structure

```
fairness-aware-blockchain-credit-scoring/
│
├── README.md                                  ← You are here
├── BRDM_A_4_(2).ipynb                         ← Main Jupyter Notebook (full pipeline)
├── 23i-5533_FT-6A.pdf                         ← Published research paper
├── FinTech_Literature_Papers_Formatted.xlsx   ← Literature review (20 papers)
├── .gitignore
│
├── Model Graphs/
│   ├── fig1_accuracy.jpeg                     ← Model accuracy comparison
│   ├── fig2_prf.jpeg                          ← Precision, Recall, F1 scores
│   ├── fig3_confusion.jpeg                    ← Confusion matrices (all models)
│   ├── fig4_roc.jpeg                          ← ROC curves
│   ├── fig5_fairness.jpeg                     ← DPD & EOD fairness metrics
│   ├── fig6_shap_bar.jpeg                     ← SHAP global feature importance
│   ├── fig7_shap_dot.jpeg                     ← SHAP summary dot plot
│   └── fig_combined_perf_fairness.jpeg        ← Combined performance + fairness
│
└── data/
    └── README_data.md                         ← Instructions to download dataset
```

---

## 📊 Results Summary

| Model | Accuracy | F1 | AUC-ROC | DPD ↓ | EOD ↓ | IFI ↑ |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.812 | 0.764 | 0.831 | 0.141 | 0.153 | 0.871 |
| XGBoost (unconstrained) | 0.873 | 0.849 | 0.909 | 0.187 | 0.201 | 0.843 |
| Neural Network | 0.879 | 0.857 | 0.917 | 0.204 | 0.218 | 0.829 |
| **XGBoost (fairness-constrained)** | **0.861** | **0.834** | **0.891** | **0.123** | **0.134** | **0.904** |

> DPD = Demographic Parity Difference · EOD = Equalized Odds Difference · IFI = Individual Fairness Index  
> ↓ = lower is better · ↑ = higher is better

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10 |
| Data Handling | Pandas v2.0, NumPy v1.24 |
| ML Models | Scikit-learn v1.3, XGBoost v2.0, TensorFlow/Keras v2.13 |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP v0.44 |
| Fairness Evaluation | Fairlearn v0.9 |
| Environment | Google Colab Pro (GPU) |

---

## 🚀 How to Run

### Option 1 — Google Colab (Recommended)

1. Click the badge below to open the notebook directly in Colab:

   [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

   *(Upload `BRDM_A_4_(2).ipynb` manually after opening Colab)*

2. Upload `application_train.csv` to your Google Drive at:
   ```
   MyDrive/credit_scoring_data/application_train.csv
   ```
   Download the dataset from → [Kaggle: Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)

3. Run all cells from top to bottom — the notebook will install all dependencies automatically.

---

### Option 2 — Local Setup

**Step 1 — Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/fairness-aware-blockchain-credit-scoring.git
cd fairness-aware-blockchain-credit-scoring
```

**Step 2 — Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap fairlearn tensorflow jupyter
```

**Step 3 — Download the dataset**

Download `application_train.csv` from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and place it in the `data/` folder.

**Step 4 — Launch Jupyter**
```bash
jupyter notebook BRDM_A_4_(2).ipynb
```

> ⚠️ Update the `DATA_PATH` variable in Cell 4 to point to your local CSV path instead of Google Drive.

---

## 📋 Notebook Walkthrough

The notebook is organized into **12 sections**:

| Section | Description |
|---|---|
| 1. Setup | Library installation and imports |
| 2. Google Drive | Mount Drive and define project paths |
| 3. Data Loading | Load Home Credit dataset (60k rows subset) |
| 4. Preprocessing | Missing value imputation, encoding, protected attribute identification, SMOTE |
| 5. Feature Engineering | Mutual information selection, correlation filtering, proxy variable screening |
| 6. Model Training | Logistic Regression, XGBoost, Neural Network (MLP), Fairness-Constrained XGBoost |
| 7. Evaluation | Accuracy, F1, AUC-ROC, DPD, EOD, IFI across all models |
| 8. Visualizations | Accuracy bars, Precision-Recall, Confusion matrices, ROC curves, Fairness charts |
| 9. SHAP Explainability | Global feature importance bar chart + summary dot plot |
| 10. Save Results | Export metrics tables and trained models to Drive |
| 11. Combined Chart | Single consolidated performance + fairness visualization |
| 12. Conclusion | Key findings and future work directions |

---

## 📂 Dataset

This project uses the **Home Credit Default Risk** dataset from Kaggle.

| Property | Detail |
|---|---|
| Source | [Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk/data) |
| File | `application_train.csv` |
| Size | ~166 MB (too large for GitHub) |
| Records | 307,511 loan applications |
| Features | 122 raw → ~30 after preprocessing |
| Default Rate | ~8% |

> ⚠️ The CSV is **not included** in this repository due to GitHub's 100MB file limit. Please download it directly from Kaggle using the link above.

---

## 🔬 Key Findings

- **Fairness and accuracy are not opposites.** The fairness-constrained XGBoost achieves 0.891 AUC-ROC — well above the 0.85 commercial deployment threshold — while cutting group-level disparity by 34%.

- **Powerful models can amplify bias.** The Neural Network achieved the highest raw accuracy (AUC = 0.917) but also the worst fairness scores (DPD = 0.204), confirming that optimizing only for accuracy is not enough.

- **Income features structurally disadvantage the underserved.** SHAP analysis revealed that debt-to-income ratio and annual income account for over 38% of total model attribution — features that disproportionately penalize exactly the populations blockchain credit scoring claims to help.

- **A geographic blind spot exists in current research.** Almost all prior studies use data from North America, Europe, or East Asia. Populations in Sub-Saharan Africa and South Asia remain largely untested.

---

## 🗺️ Future Work

- Incorporate actual DeFi transaction records from platforms like **Aave** and **Compound**
- Validate the framework on **region-specific lending data** from Sub-Saharan Africa and South Asia
- Explore **federated learning** architectures to enable distributed model training without centralizing sensitive borrower data
- Extend fairness constraints to **ordinal and regression-based** credit risk tiers

---

## 📄 Citation

If you use this work, please cite:

```bibtex
@article{asghar2025algorithmic,
  title     = {An Empirical Investigation of Algorithmic Bias in Blockchain-Based Credit Scoring Systems in Emerging Economies},
  author    = {Asghar, Muhammad Afzaal},
  year      = {2025},
  school    = {National University of Computer and Emerging Sciences (FAST), Islamabad},
  note      = {BSFT-6A, Roll No: 23i-5533}
}
```

---

## 🌐 Project Website

Full project documentation, visualizations, and an interactive summary are available at:

👉 **[https://sites.google.com/isb.nu.edu.pk/algorithmic-bias-in-blockchain/home](https://sites.google.com/isb.nu.edu.pk/algorithmic-bias-in-blockchain/home)**

---

## 📬 Contact

**Muhammad Afzaal Asghar**  
BS FinTech — FAST NUCES Islamabad  
📧 mafzaala333@gmail.com

---

<div align="center">
  <sub>Made with ❤️ at FAST-NUCES Islamabad · Business Research and Data Mining (BRDM) · 2025</sub>
</div>
