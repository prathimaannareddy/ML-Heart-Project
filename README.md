# ❤️ Heart Disease Prediction using Machine Learning

Predicts whether a patient has **heart disease** from 13 clinical measurements, such as age, chest pain type, cholesterol, maximum heart rate and ST depression. The project compares three classifiers and includes a **Streamlit web app** where you enter patient details and get an instant risk prediction.

*Course project: DSE2220, Manipal University Jaipur (Jan – May 2026)*

## 📌 Highlights

- Dataset: **UCI Heart Disease** (Cleveland), **303 patients** (302 after removing 1 duplicate) and 13 features
- Full pipeline: EDA → de-duplication → median imputation → one-hot encoding → stratified 80/20 split → **scikit-learn `Pipeline` (StandardScaler + model)**
- **Logistic Regression, Random Forest and SVM (RBF)**, tuned with GridSearchCV and checked with 5-fold stratified cross-validation
- **Leakage-free evaluation:** the scaler sits inside each Pipeline, so in every CV fold it is fit on the training part only
- **Interpretability:** Logistic Regression odds ratios plus Random Forest feature importance
- **9 plots** for EDA and evaluation, plus an interactive prediction app

## 📊 Results

Test set = 61 patients (28 no disease, 33 disease). CV = 5-fold stratified cross-validation on the 241 training patients.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV accuracy |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **82.0%** | **80.6%** | **87.9%** | **84.1%** | 0.868 | 83.0% ± 6.0 |
| Random Forest (50 trees, depth 5) | 73.8% | 71.8% | 84.8% | 77.8% | 0.881 | **83.8% ± 4.7** |
| SVM (RBF, C=1) | 78.7% | 77.8% | 84.8% | 81.2% | **0.883** | 82.2% ± 5.8 |

- **Logistic Regression** gives the best test accuracy, recall and F1. It misses only 4 of the 33 disease patients.
- The ROC-AUCs (0.87–0.88) and CV accuracies (82–84%) are very close. With 61 test patients, one patient is 1.6%, so the models are **statistically similar**.
- **Recommended model: Logistic Regression.** It's as good as the others and **fully interpretable**: every coefficient converts to an odds ratio a clinician can read.
- The most important Random Forest features are **thalassemia type (thal)**, **ST depression (oldpeak)**, **number of major vessels (ca)** and **max heart rate (thalach)**.

> **Data note:** this widely used Kaggle copy of the UCI data re-codes several columns compared with the original UCI file (e.g. `cp` is 0–3 instead of 1–4). Some relationships therefore point the opposite way from clinical expectation: in this file, the `target = 1` group has a *higher* max heart rate and *lower* ST depression. The original 920-patient UCI data would be the next step for validating the findings.

| ROC curves | Model comparison |
|---|---|
| ![ROC curves](plot_07_roc_curves.png) | ![Performance comparison](plot_09_performance_comparison.png) |

| Confusion matrices | Feature importance |
|---|---|
| ![Confusion matrices](plot_06_confusion_matrices.png) | ![Feature importance](plot_08_feature_importance.png) |

<details>
<summary>📈 Exploratory data analysis</summary>

| | |
|---|---|
| ![Target distribution](plot_01_target_distribution.png) | ![Age distribution](plot_02_age_distribution.png) |
| ![Chest pain vs target](plot_04_chest_pain_vs_target.png) | ![Max heart rate](plot_05_thalach_boxplot.png) |

![Correlation heatmap](plot_03_correlation_heatmap.png)
</details>

## 🛠️ Tech stack

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit

## 📁 Project structure

```
ML-Heart-Project/
├── heart_disease_prediction.py   # Full ML pipeline: EDA, training, evaluation, plots
├── app.py                        # Streamlit app for live predictions
├── heart.csv                     # Dataset
├── plot_*.png                    # Generated charts
├── docs/                         # Project report
└── requirements.txt
```

## 🚀 How to run

```bash
git clone https://github.com/prathimaannareddy/ML-Heart-Project.git
cd ML-Heart-Project
pip install -r requirements.txt

python heart_disease_prediction.py   # train, evaluate and regenerate the plots
streamlit run app.py                 # launch the prediction web app
```

## ⚠️ Disclaimer

This is an academic project and not a medical diagnostic tool.
