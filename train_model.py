"""Evaluate and train the wine classifier without cross-partition duplicates.

Run from the repository root: python train_model.py
"""
from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import FixedThresholdClassifier, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
SEED = 42


def load_data(path=ROOT / "winequality-red.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns="quality")
    y = df["quality"].ge(7).astype(int)
    # Group by all predictor columns, never by quality/target or row number.
    groups = X.groupby(list(X.columns), sort=False, dropna=False).ngroup()
    return df, X, y, groups


def group_split(X, y, groups):
    # First fold is the fixed ~25% test partition; no search across test folds.
    split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train, test = next(split.split(X, y, groups))
    assert_no_overlap(groups, train, test)
    return train, test


def assert_no_overlap(groups, train, test):
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Identical feature profiles crossed a split")


def models():
    return {
        "SVM": (Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", random_state=SEED, class_weight="balanced")),
        ]), "decision_function", 0.0, np.round(np.arange(-0.8, 0.81, 0.1), 2)),
        "Random Forest": (Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(random_state=SEED, class_weight="balanced")),
        ]), "predict_proba", 0.5, np.round(np.arange(0.1, 0.91, 0.1), 2)),
    }


def metrics(y, pred, scores=None):
    report = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "support_good": int(np.sum(y)),
        "n": len(y),
    }
    if scores is not None:
        report["average_precision"] = float(average_precision_score(y, scores))
    return report


def positive_scores(estimator, X, method):
    score = getattr(estimator, method)(X)
    return score[:, 1] if method == "predict_proba" else score


def select_model(X, y, groups):
    """Compare predefined models and thresholds using training-only OOF scores."""
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    rows = []
    for name, (est, method, default, thresholds) in models().items():
        scores = np.empty(len(y))
        for fit_idx, val_idx in folds:
            assert_no_overlap(groups, fit_idx, val_idx)
            fitted = clone(est).fit(X.iloc[fit_idx], y.iloc[fit_idx])
            scores[val_idx] = positive_scores(fitted, X.iloc[val_idx], method)
        default_metrics = metrics(y, scores >= default, scores)
        # F1 is primary because neither false positives nor false negatives
        # have a specified business cost. Break ties with precision, then
        # closeness to the classifier's default threshold.
        candidates = [
            (float(t), metrics(y, scores >= t, scores)) for t in thresholds
        ]
        threshold, tuned = max(candidates, key=lambda pair: (
            pair[1]["f1"], pair[1]["precision"], -abs(pair[0] - default)
        ))
        rows.append({
            "model": name, "default_threshold": default,
            "default": default_metrics, "selected_threshold": threshold,
            "tuned": tuned,
        })
    chosen = max(rows, key=lambda row: (row["tuned"]["f1"], row["tuned"]["precision"]))
    return rows, chosen


def fit_selected(X, y, selected):
    estimator, method, _, _ = models()[selected["model"]]
    # A native sklearn wrapper stores the selected threshold with the model;
    # the API can continue calling .predict() without custom pickle classes.
    classifier = FixedThresholdClassifier(
        estimator=estimator, threshold=selected["selected_threshold"],
        response_method=method,
    )
    return classifier.fit(X, y)


def evaluate_partition(X, y, groups, train, test):
    assert_no_overlap(groups, train, test)
    rows, selected = select_model(X.iloc[train], y.iloc[train], groups.iloc[train])
    estimator = fit_selected(X.iloc[train], y.iloc[train], selected)
    test_X, test_y = X.iloc[test], y.iloc[test]
    method = models()[selected["model"]][1]
    test_report = metrics(test_y, estimator.predict(test_X),
                          positive_scores(estimator, test_X, method))
    baseline = DummyClassifier(strategy="most_frequent").fit(X.iloc[train], y.iloc[train])
    return {
        "train_rows": len(train), "test_rows": len(test),
        "train_good": int(y.iloc[train].sum()), "test_good": int(test_y.sum()),
        "train_profiles": int(groups.iloc[train].nunique()),
        "test_profiles": int(groups.iloc[test].nunique()),
        "cross_partition_profiles": 0,
        "cv": rows, "selected_model": selected["model"],
        "selected_threshold": selected["selected_threshold"],
        "test": test_report, "majority_baseline": metrics(test_y, baseline.predict(test_X)),
    }, estimator


def run():
    df, X, y, groups = load_data()
    original_train, original_test = train_test_split(
        np.arange(len(df)), test_size=0.25, random_state=SEED, stratify=y)
    legacy = models()["Random Forest"][0].fit(X.iloc[original_train], y.iloc[original_train])
    overlap = int(groups.iloc[original_test].isin(groups.iloc[original_train]).sum())
    train, test = group_split(X, y, groups)
    primary, estimator = evaluate_partition(X, y, groups, train, test)

    # Sensitivity check: keep the same group assignment but retain one row
    # per exact record in each partition. Re-select on training rows only.
    keep = ~df.duplicated()
    unique_train, unique_test = train[keep.iloc[train]], test[keep.iloc[test]]
    sensitivity, _ = evaluate_partition(X, y, groups, unique_train, unique_test)

    results = {
        "sklearn_version": sklearn.__version__, "seed": SEED,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "data": {
            "rows": len(df), "exact_duplicate_rows": int(df.duplicated().sum()),
            "unique_feature_profiles": int(groups.nunique()),
            "conflicting_quality_profiles": int(df["quality"].groupby(groups).nunique().gt(1).sum()),
            "positive_rows": int(y.sum()),
            "original_test_overlap_rows": overlap, "original_test_rows": len(original_test),
        },
        "legacy_row_split_random_forest": metrics(y.iloc[original_test], legacy.predict(X.iloc[original_test])),
        "grouped_primary": primary,
        "deduplicated_sensitivity": sensitivity,
    }
    joblib.dump(estimator, ROOT / "wine_quality_pipeline.pkl")
    (ROOT / "evaluation_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    results = run()
    print(json.dumps(results, indent=2))
