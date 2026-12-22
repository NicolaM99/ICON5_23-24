"""Leak-free reproducible ML pipeline for the UCI Cleveland Heart Disease dataset.

This module provides a self-contained, deterministic experimental pipeline that
reads the original archived dataset (`HeartDiseaseAnalysis/data/processed_cleveland.data`)
read-only and resolves the methodological caveats identified in the historical coursework
notebook:

1. Strict stratified train/test split BEFORE any imputation, scaling, encoding,
   discretization, or hyperparameter tuning.
2. All preprocessing and hyperparameter search (`GridSearchCV`) executed strictly inside
   training-set Stratified K-Fold cross-validation.
3. Proper probabilistic baselines: Gaussian Naive Bayes for continuous features and a
   Discretized Bayesian classifier (`KBinsDiscretizer` + `OneHotEncoder` + `BernoulliNB`)
   fitted strictly inside the CV pipeline, addressing the historical undiscretized
   discrete-Bayesian-network flaw.

DISCLAIMER: Educational and methodological benchmark only. NOT a medical device or
clinically validated cardiovascular risk prediction system.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2
CV_SPLITS: int = 5

COLUMN_NAMES: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

CONTINUOUS_FEATURES: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY_FEATURES: list[str] = ["sex", "fbs", "exang"]
CATEGORICAL_FEATURES: list[str] = ["cp", "restecg", "slope", "ca", "thal"]
FEATURE_COLUMNS: list[str] = CONTINUOUS_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "num"

DATASET_PROVENANCE: dict[str, str] = {
    "name": "UCI Heart Disease Dataset (Cleveland subset)",
    "source_file": "HeartDiseaseAnalysis/data/processed_cleveland.data",
    "authors": "Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano (1988)",
    "doi": "10.24432/C52P4X",
    "license": "CC BY 4.0",
    "disclaimer": (
        "Educational benchmark only. Not a medical device and not clinically validated "
        "for diagnosis, screening, or treatment decisions."
    ),
}

SCORING_METRICS: tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
)


def default_data_path() -> Path:
    """Resolve the read-only Cleveland dataset path relative to the repository root."""
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "HeartDiseaseAnalysis" / "data" / "processed_cleveland.data"


def default_results_dir() -> Path:
    """Resolve the default output directory for reproducible metrics artifacts."""
    return Path(__file__).resolve().parent / "results"


def load_cleveland_dataset(
    data_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the UCI Cleveland Heart Disease dataset.

    Missing values encoded as ``?`` are preserved as ``NaN`` so that imputation is
    performed strictly inside each training fold rather than globally before splitting.
    The multiclass angiographic diameter narrowing attribute ``num`` (0-4) is converted
    to a binary target: ``0`` (no disease) vs ``1`` (presence of disease, ``num > 0``).
    """
    path = Path(data_path) if data_path is not None else default_data_path()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(
        path,
        header=None,
        names=COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )

    if list(df.columns) != COLUMN_NAMES:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    for col in COLUMN_NAMES:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column 'num' contains missing values.")

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    y = (df[TARGET_COLUMN] > 0).astype(int)
    y.name = "target"
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a strict stratified train/test split before any preprocessing."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_standard_preprocessor() -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for continuous, binary, and categorical features."""
    continuous_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, CONTINUOUS_FEATURES),
            ("binary", binary_pipe, BINARY_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_discretized_bayesian_preprocessor(
    n_bins: int = 4,
    strategy: str = "quantile",
) -> ColumnTransformer:
    """Build a leak-free discretizing preprocessor for discrete Bayesian modeling.

    Continuous variables (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) are imputed
    and discretized into quantile bins strictly inside each training fold, avoiding
    both data leakage and the historical sparse-CPT collapse caused by fitting a
    discrete Bayesian estimator on raw continuous values.
    """
    continuous_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "discretizer",
                KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="onehot-dense",
                    strategy=strategy,
                    subsample=None,
                ),
            ),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipe, CONTINUOUS_FEATURES),
            ("binary", binary_pipe, BINARY_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_specs(random_state: int = RANDOM_SEED) -> dict[str, dict[str, Any]]:
    """Define baseline pipelines and hyperparameter grids tuned strictly inside CV."""
    return {
        "logistic_regression": {
            "label": "Logistic Regression",
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", build_standard_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1000,
                            solver="lbfgs",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
            },
        },
        "random_forest": {
            "label": "Random Forest",
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", build_standard_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            random_state=random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [4, 6, None],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        },
        "gaussian_nb": {
            "label": "Gaussian Naive Bayes",
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", build_standard_preprocessor()),
                    ("classifier", GaussianNB()),
                ]
            ),
            "param_grid": {
                "classifier__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1],
            },
        },
        "discretized_nb": {
            "label": "Discretized Bayesian Classifier (KBins + BernoulliNB)",
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", build_discretized_bayesian_preprocessor()),
                    ("classifier", BernoulliNB()),
                ]
            ),
            "param_grid": {
                "preprocess__continuous__discretizer__n_bins": [3, 4, 5],
                "classifier__alpha": [0.1, 0.5, 1.0, 2.0],
            },
        },
    }


def _evaluate_holdout(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a refitted pipeline once on the untouched holdout test set."""
    y_pred = estimator.predict(X_test)
    y_proba = estimator.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "probability_diagnostics": {
            "min": float(np.min(y_proba)),
            "max": float(np.max(y_proba)),
            "mean": float(np.mean(y_proba)),
            "std": float(np.std(y_proba)),
            "unique_rounded_2dp": int(len(np.unique(np.round(y_proba, 2)))),
        },
    }


def run_experiments(
    data_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    random_state: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
    cv_splits: int = CV_SPLITS,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run the full leak-free experimental suite and optionally persist artifacts."""
    X, y = load_cleveland_dataset(data_path=data_path)
    X_train, X_test, y_train, y_test = split_dataset(
        X, y, test_size=test_size, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    model_specs = build_model_specs(random_state=random_state)

    models_report: dict[str, Any] = {}
    for model_key, spec in model_specs.items():
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring=list(SCORING_METRICS),
            refit="roc_auc",
            cv=cv,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)

        best_idx = int(search.best_index_)
        cv_summary: dict[str, dict[str, float]] = {}
        for metric in SCORING_METRICS:
            cv_summary[metric] = {
                "mean": float(search.cv_results_[f"mean_test_{metric}"][best_idx]),
                "std": float(search.cv_results_[f"std_test_{metric}"][best_idx]),
            }

        holdout_metrics = _evaluate_holdout(search.best_estimator_, X_test, y_test)
        models_report[model_key] = {
            "label": spec["label"],
            "best_params": search.best_params_,
            "cv_metrics": cv_summary,
            "test_metrics": holdout_metrics,
        }

    results: dict[str, Any] = {
        "provenance": DATASET_PROVENANCE,
        "experiment_config": {
            "random_seed": random_state,
            "test_size": test_size,
            "cv_splits": cv_splits,
            "selection_metric": "roc_auc",
            "missing_value_strategy": (
                "Preserved as NaN and imputed strictly inside training folds "
                "(median for continuous, most_frequent for binary/categorical)"
            ),
        },
        "dataset_summary": {
            "total_rows": int(len(X)),
            "feature_count": int(X.shape[1]),
            "rows_with_missing_values": int(X.isna().any(axis=1).sum()),
            "missing_by_column": {
                col: int(cnt) for col, cnt in X.isna().sum().items() if cnt > 0
            },
            "class_balance": {
                "negative_0": int((y == 0).sum()),
                "positive_1": int((y == 1).sum()),
            },
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "models": models_report,
    }

    if save_artifacts:
        target_dir = Path(output_dir) if output_dir is not None else default_results_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        json_path = target_dir / "metrics.json"
        md_path = target_dir / "metrics_summary.md"
        json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(format_markdown_report(results), encoding="utf-8")

    return results


def format_markdown_report(results: dict[str, Any]) -> str:
    """Render a concise Markdown summary table from the experiment results dict."""
    cfg = results["experiment_config"]
    ds = results["dataset_summary"]
    prov = results["provenance"]

    lines = [
        "# Leak-Free Reproducible Experiment Results",
        "",
        f"- **Dataset:** {prov['name']} (`{prov['source_file']}`, DOI `{prov['doi']}`, {prov['license']})",
        f"- **Rows:** {ds['total_rows']} total ({ds['rows_with_missing_values']} with `?` missing values imputed inside CV) | Train: {ds['train_rows']} | Holdout Test: {ds['test_rows']}",
        f"- **Class Balance:** {ds['class_balance']['negative_0']} negative (`0`), {ds['class_balance']['positive_1']} positive (`1`)",
        f"- **Protocol:** Stratified {int((1 - cfg['test_size']) * 100)}/{int(cfg['test_size'] * 100)} split (`seed={cfg['random_seed']}`), {cfg['cv_splits']}-fold Stratified CV `GridSearchCV` (refit on `{cfg['selection_metric']}`) strictly inside training set.",
        "",
        "> **Disclaimer:** Educational benchmark only — NOT a medical device or clinically validated risk prediction model.",
        "",
        "## Cross-Validation Performance (Training Set, Mean ± Std)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for model_data in results["models"].values():
        cv = model_data["cv_metrics"]
        lines.append(
            f"| {model_data['label']} "
            f"| {cv['accuracy']['mean']:.3f} ± {cv['accuracy']['std']:.3f} "
            f"| {cv['precision']['mean']:.3f} ± {cv['precision']['std']:.3f} "
            f"| {cv['recall']['mean']:.3f} ± {cv['recall']['std']:.3f} "
            f"| {cv['f1']['mean']:.3f} ± {cv['f1']['std']:.3f} "
            f"| {cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Uncontaminated Holdout Test Set Performance",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion Matrix `[TN, FP; FN, TP]` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for model_data in results["models"].values():
        tm = model_data["test_metrics"]
        cm = tm["confusion_matrix"]
        cm_str = f"`[{cm['tn']}, {cm['fp']}; {cm['fn']}, {cm['tp']}]`"
        lines.append(
            f"| {model_data['label']} "
            f"| {tm['accuracy']:.3f} "
            f"| {tm['precision']:.3f} "
            f"| {tm['recall']:.3f} "
            f"| {tm['f1']:.3f} "
            f"| {tm['roc_auc']:.3f} "
            f"| {cm_str} |"
        )

    lines.extend(
        [
            "",
            "## Best Hyperparameters (Selected Inside Training CV)",
            "",
        ]
    )
    for model_data in results["models"].values():
        params = ", ".join(f"`{k}={v}`" for k, v in model_data["best_params"].items())
        lines.append(f"- **{model_data['label']}:** {params}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run leak-free UCI Cleveland Heart Disease experiments."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to processed_cleveland.data (defaults to HeartDiseaseAnalysis/data/processed_cleveland.data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write metrics.json and metrics_summary.md.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()

    results = run_experiments(
        data_path=args.data_path,
        output_dir=args.output_dir,
        random_state=args.seed,
        save_artifacts=True,
    )
    print(format_markdown_report(results))


if __name__ == "__main__":
    main()
