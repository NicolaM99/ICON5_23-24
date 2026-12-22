"""Data integrity, no-leakage, reproducibility, and sanity tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from reproducible_experiments.pipeline import (
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    RANDOM_SEED,
    build_discretized_bayesian_preprocessor,
    build_standard_preprocessor,
    default_data_path,
    load_cleveland_dataset,
    run_experiments,
    split_dataset,
)


def test_dataset_schema_and_integrity() -> None:
    X, y = load_cleveland_dataset()
    assert len(X) == 303
    assert X.shape[1] == 13
    assert len(y) == 303
    assert set(y.unique()) == {0, 1}
    # UCI Cleveland has 164 negative (num=0) and 139 positive (num in 1..4)
    assert int((y == 0).sum()) == 164
    assert int((y == 1).sum()) == 139
    # 6 rows have missing '?' values (4 in ca, 2 in thal)
    assert int(X.isna().any(axis=1).sum()) == 6
    assert int(X["ca"].isna().sum()) == 4
    assert int(X["thal"].isna().sum()) == 2


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_cleveland_dataset(Path("nonexistent_cleveland.data"))


def test_train_test_split_zero_overlap_and_stratified() -> None:
    X, y = load_cleveland_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(set(X_train.index).intersection(set(X_test.index))) == 0
    assert len(X_train) + len(X_test) == len(X)
    assert len(X_test) == 61  # 20% of 303

    full_pos_rate = float(y.mean())
    assert abs(float(y_train.mean()) - full_pos_rate) < 0.02
    assert abs(float(y_test.mean()) - full_pos_rate) < 0.02


def test_standard_preprocessor_fitted_strictly_on_train_no_leakage() -> None:
    X, y = load_cleveland_dataset()
    X_train, _, _, _ = split_dataset(X, y)

    pre = build_standard_preprocessor()
    pre.fit(X_train)

    fitted_scaler = pre.named_transformers_["continuous"].named_steps["scaler"]
    fitted_imputer = pre.named_transformers_["continuous"].named_steps["imputer"]

    expected_train_medians = X_train[CONTINUOUS_FEATURES].median().to_numpy()
    np.testing.assert_allclose(fitted_imputer.statistics_, expected_train_medians)

    train_imputed = X_train[CONTINUOUS_FEATURES].fillna(X_train[CONTINUOUS_FEATURES].median())
    expected_train_means = train_imputed.mean().to_numpy()
    expected_train_stds = train_imputed.std(ddof=0).to_numpy()
    np.testing.assert_allclose(fitted_scaler.mean_, expected_train_means)
    np.testing.assert_allclose(fitted_scaler.scale_, expected_train_stds)

    # Verify fitted statistics strictly differ from full-dataset statistics (no leakage)
    full_imputed = X[CONTINUOUS_FEATURES].fillna(X[CONTINUOUS_FEATURES].median())
    full_means = full_imputed.mean().to_numpy()
    assert not np.allclose(fitted_scaler.mean_, full_means)

    # Categorical imputer statistics must match training-set modes
    cat_imputer = pre.named_transformers_["categorical"].named_steps["imputer"]
    for idx, col in enumerate(CATEGORICAL_FEATURES):
        train_mode = X_train[col].mode().iloc[0]
        assert cat_imputer.statistics_[idx] == train_mode


def test_discretizer_fitted_strictly_on_train_no_leakage() -> None:
    X, y = load_cleveland_dataset()
    X_train, _, _, _ = split_dataset(X, y)

    pre_train = build_discretized_bayesian_preprocessor(n_bins=4)
    pre_train.fit(X_train)

    pre_full = build_discretized_bayesian_preprocessor(n_bins=4)
    pre_full.fit(X)

    edges_train = pre_train.named_transformers_["continuous"].named_steps["discretizer"].bin_edges_
    edges_full = pre_full.named_transformers_["continuous"].named_steps["discretizer"].bin_edges_

    # At least one continuous feature must have different bin edges when fitted on train vs full
    diffs = [
        not np.allclose(e_tr, e_fl)
        for e_tr, e_fl in zip(edges_train, edges_full)
    ]
    assert any(diffs), "Discretizer bin edges should reflect training set only."


def test_end_to_end_reproducibility_and_bayesian_non_degeneracy(tmp_path: Path) -> None:
    run1 = run_experiments(
        data_path=default_data_path(),
        output_dir=tmp_path / "run1",
        random_state=RANDOM_SEED,
        save_artifacts=True,
    )
    run2 = run_experiments(
        data_path=default_data_path(),
        output_dir=tmp_path / "run2",
        random_state=RANDOM_SEED,
        save_artifacts=False,
    )

    assert (tmp_path / "run1" / "metrics.json").is_file()
    assert (tmp_path / "run1" / "metrics_summary.md").is_file()

    assert run1["models"] == run2["models"]

    expected_models = {"logistic_regression", "random_forest", "gaussian_nb", "discretized_nb"}
    assert set(run1["models"].keys()) == expected_models

    for name, data in run1["models"].items():
        for metric_name, cv_val in data["cv_metrics"].items():
            assert math.isfinite(cv_val["mean"])
            assert 0.0 <= cv_val["mean"] <= 1.0
            assert math.isfinite(cv_val["std"])
            assert 0.0 <= cv_val["std"] <= 1.0

        tm = data["test_metrics"]
        for metric_name in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert math.isfinite(tm[metric_name])
            assert 0.0 <= tm[metric_name] <= 1.0

        cm = tm["confusion_matrix"]
        matrix = np.array(cm["matrix"])
        assert matrix.shape == (2, 2)
        assert int(matrix.sum()) == run1["dataset_summary"]["test_rows"]

        # Both Bayesian classifiers must produce informative, non-degenerate probabilities
        if name in {"gaussian_nb", "discretized_nb"}:
            diag = tm["probability_diagnostics"]
            assert diag["std"] > 0.05, f"{name} produced degenerate probabilities"
            assert diag["unique_rounded_2dp"] > 2, f"{name} collapsed to constant probability"
            assert tm["roc_auc"] > 0.70, f"{name} ROC-AUC unexpectedly low: {tm['roc_auc']}"
