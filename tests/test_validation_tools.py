"""Validation tooling: grouped CV, holdout splits, duplicate detection,
adversarial validation, multi-seed refits and the baseline floor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from agent.tools import adversarial as adv
from agent.tools import eda as eda_tools
from agent.tools import trainer as tr


# ----------------------------------------------------------------- grouped CV
def test_grouped_cv_never_splits_a_group():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, size=400)
    y = rng.integers(0, 2, size=400)
    for task in ("classification", "regression"):
        cv = tr.make_cv(task, False, 5, 42, groups=groups)
        assert isinstance(cv, tr.GroupedCV)
        for tr_idx, va_idx in cv.split(np.empty((400, 1)), y):
            assert not set(groups[tr_idx]) & set(groups[va_idx])


def test_grouped_cv_caches_folds():
    groups = np.repeat(np.arange(20), 5)
    y = np.tile([0, 1], 50)
    cv = tr.make_cv("classification", False, 5, 42, groups=groups)
    first = [va.tolist() for _, va in cv.split(np.empty((100, 1)), y)]
    second = [va.tolist() for _, va in cv.split(np.empty((100, 1)), y)]
    assert first == second


def test_grouped_cv_rejects_wrong_length():
    cv = tr.make_cv("regression", False, 3, 42, groups=np.arange(30))
    with pytest.raises(ValueError):
        list(cv.split(np.empty((10, 1))))


def test_too_few_groups_or_time_series_ignore_grouping():
    assert not isinstance(tr.make_cv("regression", False, 5, 42, groups=np.array([0, 1, 1])),
                          tr.GroupedCV)
    assert not isinstance(tr.make_cv("regression", True, 5, 42, groups=np.arange(50)),
                          tr.GroupedCV)


# ----------------------------------------------------------------- holdout
def test_holdout_mask_stratified_and_deterministic():
    y = pd.Series([0] * 80 + [1] * 20)
    a = tr.holdout_mask(y, 0.25, task_kind="classification", seed=1)
    b = tr.holdout_mask(y, 0.25, task_kind="classification", seed=1)
    assert (a == b).all()
    assert a.sum() == 25
    assert y[a].sum() == 5  # class balance preserved


def test_holdout_mask_keeps_groups_whole():
    groups = np.repeat(np.arange(20), 5)
    mask = tr.holdout_mask(pd.Series(np.zeros(100)), 0.2, task_kind="regression",
                           seed=0, groups=groups)
    for g in np.unique(groups):
        assert len(set(mask[groups == g])) == 1


def test_holdout_mask_time_series_takes_the_tail():
    mask = tr.holdout_mask(pd.Series(np.arange(10.0)), 0.3, task_kind="regression",
                           seed=0, is_time_series=True)
    assert mask.tolist() == [False] * 7 + [True] * 3


def test_holdout_mask_disabled():
    assert not tr.holdout_mask(pd.Series(range(5)), 0.0, task_kind="regression", seed=0).any()


# ----------------------------------------------------------------- duplicates
def test_feature_row_groups_and_duplicate_count():
    df = pd.DataFrame({"id": [1, 2, 3, 4], "a": [1, 1, 2, 1], "b": ["x", "x", "y", "x"],
                       "y": [0, 1, 0, 1]})
    groups = eda_tools.feature_row_groups(df, {"id", "y"})
    assert groups[0] == groups[1] == groups[3] != groups[2]
    assert eda_tools.count_duplicate_feature_rows(df, {"id", "y"}) == 2
    summary = eda_tools.build_eda_summary(df, ["y"], id_column="id")
    assert summary.duplicate_feature_rows == 2


# ----------------------------------------------------------------- label layout
def test_resolve_label_columns_class_probability_layout():
    targets, sub_cols = eda_tools.resolve_label_columns(
        ["Class_1", "Class_2", "Class_3"], ["id", "f1", "target"], ["id", "f1"], "id")
    assert targets == ["target"]
    assert sub_cols == ["Class_1", "Class_2", "Class_3"]


def test_resolve_label_columns_normal_and_multi_target():
    assert eda_tools.resolve_label_columns(["y"], ["id", "y"], ["id"], "id") == (["y"], [])
    assert eda_tools.resolve_label_columns(["a", "b"], ["id", "a", "b"], ["id"], "id") == (
        ["a", "b"], [])


@pytest.mark.parametrize("classes,columns,expected", [
    (["Class_2", "Class_1"], ["Class_1", "Class_2"], [1, 0]),
    ([1, 2, 10], ["Class_1", "Class_2", "Class_10"], [0, 1, 2]),
    (list(range(1, 20)), [f"Class_{i}" for i in range(1, 20)], list(range(19))),
    (["a", "b"], ["x", "y"], None),
])
def test_class_column_order(classes, columns, expected):
    assert eda_tools.class_column_order(classes, columns) == expected


# ----------------------------------------------------------------- adversarial
def test_adversarial_validation_detects_shift():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"stable": rng.normal(size=600), "drift": rng.normal(0, 1, 600)})
    test = pd.DataFrame({"stable": rng.normal(size=600), "drift": rng.normal(3, 1, 600)})
    res = adv.adversarial_validation(train, test)
    assert res.auc > 0.9
    assert res.top_features[0][0] == "drift"


def test_adversarial_validation_same_distribution():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    test = pd.DataFrame({"a": rng.normal(size=800), "b": rng.normal(size=800)})
    assert adv.adversarial_validation(train, test).auc < 0.6


def test_adversarial_validation_nothing_to_compare():
    assert adv.adversarial_validation(pd.DataFrame({"a": [1.0]}), pd.DataFrame({"b": [1.0]})) is None


# ----------------------------------------------------------------- trainer
def _clf_data(n=200):
    X_np, y_np = make_classification(n_samples=n, n_features=5, random_state=0)
    X = pd.DataFrame(X_np, columns=[f"f{i}" for i in range(5)])
    return X, pd.Series(y_np)


def test_seeds_for_only_stochastic_models():
    assert tr.seeds_for("LGBMClassifier", 3) == [42, 43, 44]
    assert tr.seeds_for("LogisticRegression", 3) == [42]
    assert tr.seeds_for("LGBMClassifier", 1) == [42]


def test_train_model_multi_seed_and_holdout(tmp_path):
    X, y = _clf_data()
    art = tr.train_model(
        name="LGBMClassifier", space={}, X=X.iloc[:160], y=y.iloc[:160],
        raw_train=X.iloc[:160], X_test=X.iloc[160:170], raw_test=X.iloc[160:170],
        X_holdout=X.iloc[170:], raw_holdout=X.iloc[170:], deferred_ops=[],
        task_kind="classification", metric=tr.resolve_metric("AUC", "classification"),
        cv=tr.make_cv("classification", False, 3, 0), models_dir=tmp_path,
        n_trials=1, timeout=None, n_seeds=2,
    )
    assert (tmp_path / "LGBMClassifier_fulltrain_s43.joblib").exists()
    assert (tmp_path / "LGBMClassifier_fold0_s43.joblib").exists()
    assert (tmp_path / "LGBMClassifier_holdout.npy").exists()
    assert (tmp_path / "LGBMClassifier_foldholdout.npy").exists()
    assert len(art.holdout_pred) == 30
    assert len(art.cv_result.fold_scores) == 3
    assert len(art.fold_test_preds) == 3


def test_baseline_score_and_fold_scores():
    X, y = _clf_data()
    metric = tr.resolve_metric("AUC", "classification")
    cv = tr.make_cv("classification", False, 4, 0)
    b = tr.baseline_score(X=X, y=y, raw_train=X, deferred_ops=[], task_kind="classification",
                          metric=metric, cv=cv)
    assert 0.8 < b <= 1.0
    scores = tr.fold_scores(metric, cv, y, np.full(len(y), 0.5))
    assert len(scores) == 4 and all(s == 0.5 for s in scores)
