"""Regression checks for duplicate-safe splitting and exported model metadata."""
import json

import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from train_model import ROOT, SEED, assert_no_overlap, group_split, load_data


def test_exact_duplicate_profiles_share_one_group():
    df, X, y, groups = load_data()
    assert len(df) == 1599
    assert int(df.duplicated().sum()) == 240
    assert groups.nunique() == 1359
    assert groups.iloc[0] == groups.iloc[4]


def test_grouped_holdout_is_disjoint_and_complete():
    _, X, y, groups = load_data()
    train, test = group_split(X, y, groups)
    assert_no_overlap(groups, train, test)
    assert len(train) + len(test) == len(X)
    assert set(train).isdisjoint(test)
    assert 0.20 <= len(test) / len(X) <= 0.30
    assert y.iloc[train].nunique() == y.iloc[test].nunique() == 2


def test_training_cv_folds_are_group_disjoint():
    _, X, y, groups = load_data()
    train, _ = group_split(X, y, groups)
    X, y, groups = X.iloc[train], y.iloc[train], groups.iloc[train]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    checks = np.zeros(len(y), dtype=int)
    for fit, validation in splitter.split(X, y, groups):
        assert_no_overlap(groups, fit, validation)
        checks[validation] += 1
    assert np.all(checks == 1)


def test_saved_model_matches_evaluation_and_feature_schema():
    _, X, _, _ = load_data()
    model = joblib.load(ROOT / "wine_quality_pipeline.pkl")
    report = json.loads((ROOT / "evaluation_results.json").read_text())
    selected = report["grouped_primary"]
    assert list(model.feature_names_in_) == list(X.columns)
    assert model.threshold == selected["selected_threshold"]
    model_step = model.estimator_.steps[-1][1].__class__.__name__
    assert model_step == {"SVM": "SVC", "Random Forest": "RandomForestClassifier"}[
        selected["selected_model"]
    ]
    assert set(model.predict(X.head(10))).issubset({0, 1})
