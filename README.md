# ❤️ Heart Disease Prediction using Machine Learning

Predicts whether a patient has **heart disease** from 13 clinical measurements, such as age, chest pain type, cholesterol, maximum heart rate and ST depression. The project compares three classifiers and includes a **Streamlit web app** where you enter patient details and get an instant risk prediction.

*Course project: DSE2220, Manipal University Jaipur (Jan – May 2026)*

## 📌 Highlights

- Dataset: **UCI Heart Disease** (Cleveland), **303 patients** and 13 features
- Full pipeline: EDA → median imputation → one-hot encoding → scaling → stratified 80/20 split
- **Logistic Regression, Random Forest and SVM (RBF)**, tuned with GridSearchCV and checked with 5-fold stratified cross-validation
- **9 plots** for EDA and evaluation, plus an interactive prediction app

## 📊 Results (test set, 61 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **83.6%** | **81.1%** | **90.9%** | **85.7%** | 0.881 |
| Random Forest | 77.0% | 74.4% | 87.9% | 80.6% | **0.917** |
| SVM (RBF kernel) | 82.0% | 79.0% | 90.9% | 84.5% | 0.895 |

- **Logistic Regression** gives the best accuracy and F1.
- **Random Forest** gives the best ROC-AUC, so it ranks patients by risk most reliably.
- The most important features are **thalassemia type**, **ST depression (oldpeak)**, **number of major vessels (ca)** and **max heart rate (thalach)**.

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
