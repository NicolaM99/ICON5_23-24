# Reproducible Leak-Free Experiments (UCI Cleveland Heart Disease)

This directory contains a self-contained, deterministic, leak-free experimental pipeline built on top of the archived dataset (`HeartDiseaseAnalysis/data/processed_cleveland.data`, read-only).

> **Responsible Use Disclaimer:** This pipeline is an educational and methodological benchmark only. It is **not** a medical device and is **not** clinically validated for diagnosis, screening, or treatment decisions.

## Dataset Provenance

- **Dataset:** UCI Heart Disease Dataset — Cleveland subset (`processed_cleveland.data`)
- **Authors:** Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano (1988)
- **DOI:** `10.24432/C52P4X`
- **License:** CC BY 4.0
- **Records:** `303` rows, `13` clinical features, binary target (`num > 0`: `164` negative, `139` positive). The `6` rows containing `?` missing values (`4` in `ca`, `2` in `thal`) are preserved as `NaN` and imputed strictly inside each training fold.

## Methodological Fixes vs. Historical Archive

1. **Zero Pre-Split Leakage:** A stratified `80/20` train/test split (`seed=42`, `242` train / `61` holdout test) is performed *before* any imputation, scaling, one-hot encoding, discretization, or hyperparameter tuning. All preprocessing lives inside `ColumnTransformer` + `Pipeline` and is tuned via 5-fold Stratified CV (`GridSearchCV`, refit on `roc_auc`) strictly within the training split.
2. **Valid Probabilistic / Bayesian Baselines:** Both `GaussianNB` (continuous Gaussian likelihood) and a **Discretized Bayesian Classifier** (`KBinsDiscretizer` + `OneHotEncoder` + `BernoulliNB`, fitted strictly inside CV folds) are evaluated, directly addressing the historical undiscretized-continuous `pgmpy` `BayesianEstimator` flaw that collapsed to an uninformative `0.50 / 0.50` posterior on unseen continuous queries.
3. **Variance-Aware Reporting:** Because the holdout test split contains only `61` patients (where 1–2 misclassifications shift accuracy by ~1.6–3.3 percentage points), primary model comparison uses **5-fold training CV mean ± std** alongside the single untouched holdout evaluation.

## Running the Pipeline & No-Leakage Tests

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r reproducible_experiments/requirements.txt

# Run the deterministic experiment suite and regenerate results/metrics.{json,md}
python -m reproducible_experiments.pipeline

# Run data integrity, no-leakage, reproducibility, and Bayesian sanity tests
pytest -v reproducible_experiments/tests/test_no_leakage.py
```

## Recorded Artifacts

- [`results/metrics.json`](results/metrics.json) — machine-readable provenance, hyperparameters, CV mean ± std, holdout metrics, confusion matrices, and probability diagnostics.
- [`results/metrics_summary.md`](results/metrics_summary.md) — formatted Markdown summary tables.
