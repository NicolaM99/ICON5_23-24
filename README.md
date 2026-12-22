![Heart Disease Analysis — Supervised classification and probabilistic modeling](docs/assets/cover.png)

# Heart Disease Machine Learning Analysis

Academic Machine Learning and Knowledge Engineering coursework project (*Ingegneria della Conoscenza*, Academic Year 2023–2024, University of Bari Aldo Moro) exploring tabular classification, unsupervised clustering, and Bayesian network modeling on the UCI Cleveland Heart Disease dataset.

[Experiment Notebook](HeartDiseaseAnalysis/HeartDiseaseAnalysis.ipynb) · [Original Report (PDF, Italian)](HeartDiseaseAnalysis/Documentazione.pdf) · [Detailed Notes (Italian)](HeartDiseaseAnalysis/documentazione.md) · [Recorded Figures](HeartDiseaseAnalysis/img)

---

## Overview

Developed by **Nicola Mastromarino**, this educational study investigates classical supervised learning, class-imbalance resampling, exploratory clustering, and probabilistic graphical models on clinical tabular attributes from the public **UCI Cleveland Heart Disease** dataset (`303` raw records; `297` complete cases after dropping `6` rows with missing `?` values: `160` negative, `137` positive).

---

## Methods Explored

- **Feature Preprocessing & Selection:** Z-score standardization (`StandardScaler`), degree-2 polynomial feature expansion (`13 -> 104` features), and Recursive Feature Elimination (`RFE` with a Random Forest estimator selecting `10` features).
- **Supervised Classifiers & Ensembles:** Gaussian Naive Bayes, k-Nearest Neighbors (`k-NN`), Decision Tree, Random Forest, XGBoost, `GridSearchCV` hyperparameter tuning, `SMOTE` oversampling (`imblearn.pipeline.Pipeline`), and a Soft Voting ensemble (`RF + k-NN + XGBoost`).
- **Unsupervised Clustering:** `K-Means` (`k = 3`, Elbow WCSS analysis) and `DBSCAN` (`eps = 0.5`, `min_samples = 5`) visualized over 2D PCA projections.
- **Probabilistic Graphical Modeling:** Directed Acyclic Graph (DAG) parameter estimation and `VariableElimination` inference via `pgmpy`.

---

## Reproduction

```bash
git clone https://github.com/NicolaM99/heart-disease-machine-learning.git
cd heart-disease-machine-learning/HeartDiseaseAnalysis
python -m venv .venv
# Activate the virtual environment, then install dependencies:
pip install -r requirements.txt
jupyter notebook HeartDiseaseAnalysis.ipynb
```

*Note: `jupyter` must be installed in the environment, and package names in [`HeartDiseaseAnalysis/requirements.txt`](HeartDiseaseAnalysis/requirements.txt) are unpinned (modern `pgmpy` and `imbalanced-learn` releases may require version alignment with `scikit-learn`).*

---

## Methodological Caveats & Responsible Use

A review of [`HeartDiseaseAnalysis.ipynb`](HeartDiseaseAnalysis/HeartDiseaseAnalysis.ipynb) highlights key educational caveats to consider before interpreting the recorded holdout accuracies (`0.717`–`0.867` on the 60-sample test split):

- **Pre-Split Feature Selection & Tuning Leakage:** `StandardScaler`, `PolynomialFeatures(degree=2)`, supervised `RFE`, and `GridSearchCV` are fit on the full `297`-row dataset prior to the `80/20` train/test evaluation split, introducing optimistic data-leakage bias into the reported test metrics (even though `SMOTE` itself is applied inside an `imblearn` pipeline during classification).
- **Continuous Variables in Discrete Bayesian Estimation:** In the Bayesian network section, `pgmpy`'s discrete `BayesianEstimator(prior_type="BDeu")` is fit on undiscretized continuous columns (`age`, `chol`, `trestbps`), resulting in a sparse state table and an uninformative `0.50 / 0.50` posterior on unseen continuous query combinations.
- **Educational Scope:** Coursework archive only — **not** a medical device or clinically validated cardiovascular risk prediction model. No standalone open-source `LICENSE` file is bundled in this repository.

---

## Leak-Free Reproducible Benchmark (`reproducible_experiments/`)

To address the methodological caveats above while keeping the original coursework archive in `HeartDiseaseAnalysis/` completely untouched, [`reproducible_experiments/`](reproducible_experiments/README.md) provides a clean, deterministic `scikit-learn` pipeline (`seed=42`, stratified `80/20` split before any preprocessing, `ColumnTransformer` + `Pipeline`, 5-fold Stratified CV `GridSearchCV` inside training only, and both `GaussianNB` and fold-discretized `KBinsDiscretizer + BernoulliNB` Bayesian baselines) with automated no-leakage tests (`pytest`).

- **Why metrics differ from the historical notebook:** Historical holdout accuracies reflected pre-split scaling/RFE/tuning leakage and dropped `6` rows globally; the leak-free pipeline evaluates 5-fold CV mean ± std strictly inside the `242`-row training split (`CV Accuracy 0.806–0.847`, `CV ROC-AUC 0.899–0.904`) before a single untouched evaluation on the `61`-row holdout split. See [`reproducible_experiments/results/metrics_summary.md`](reproducible_experiments/results/metrics_summary.md) for full tables and confusion matrices.
- **Not a medical device:** Both the archived notebook and `reproducible_experiments/` are strictly educational benchmarks and are **not** clinically validated.
