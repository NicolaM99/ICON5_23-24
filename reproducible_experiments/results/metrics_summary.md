# Leak-Free Reproducible Experiment Results

- **Dataset:** UCI Heart Disease Dataset (Cleveland subset) (`HeartDiseaseAnalysis/data/processed_cleveland.data`, DOI `10.24432/C52P4X`, CC BY 4.0)
- **Rows:** 303 total (6 with `?` missing values imputed inside CV) | Train: 242 | Holdout Test: 61
- **Class Balance:** 164 negative (`0`), 139 positive (`1`)
- **Protocol:** Stratified 80/20 split (`seed=42`), 5-fold Stratified CV `GridSearchCV` (refit on `roc_auc`) strictly inside training set.

> **Disclaimer:** Educational benchmark only — NOT a medical device or clinically validated risk prediction model.

## Cross-Validation Performance (Training Set, Mean ± Std)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.847 ± 0.010 | 0.877 ± 0.054 | 0.783 ± 0.046 | 0.825 ± 0.007 | 0.904 ± 0.014 |
| Random Forest | 0.830 ± 0.021 | 0.847 ± 0.065 | 0.783 ± 0.079 | 0.808 ± 0.026 | 0.903 ± 0.025 |
| Gaussian Naive Bayes | 0.834 ± 0.046 | 0.843 ± 0.067 | 0.792 ± 0.069 | 0.814 ± 0.051 | 0.902 ± 0.021 |
| Discretized Bayesian Classifier (KBins + BernoulliNB) | 0.806 ± 0.023 | 0.804 ± 0.053 | 0.774 ± 0.096 | 0.783 ± 0.035 | 0.899 ± 0.019 |

## Uncontaminated Holdout Test Set Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion Matrix `[TN, FP; FN, TP]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.885 | 0.839 | 0.929 | 0.881 | 0.968 | `[28, 5; 2, 26]` |
| Random Forest | 0.902 | 0.867 | 0.929 | 0.897 | 0.949 | `[29, 4; 2, 26]` |
| Gaussian Naive Bayes | 0.885 | 0.839 | 0.929 | 0.881 | 0.976 | `[28, 5; 2, 26]` |
| Discretized Bayesian Classifier (KBins + BernoulliNB) | 0.885 | 0.818 | 0.964 | 0.885 | 0.962 | `[27, 6; 1, 27]` |

## Best Hyperparameters (Selected Inside Training CV)

- **Logistic Regression:** `classifier__C=1.0`
- **Random Forest:** `classifier__max_depth=None`, `classifier__min_samples_leaf=5`, `classifier__n_estimators=100`
- **Gaussian Naive Bayes:** `classifier__var_smoothing=0.1`
- **Discretized Bayesian Classifier (KBins + BernoulliNB):** `classifier__alpha=2.0`, `preprocess__continuous__discretizer__n_bins=5`
