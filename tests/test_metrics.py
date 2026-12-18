"""Metric resolution, scoring, task inference and the submission formats that
depend on the metric (top-k labels, inverse log transform)."""

from __future__ import annotations

import numpy as np
import pytest

from agent import metrics as m
from agent.tools import model_selector as ms
from agent.tools import submitter as sub


@pytest.mark.parametrize("name,expected", [
    ("RMSLE", "rmsle"),
    ("Root Mean Squared Logarithmic Error", "rmsle"),
    ("Mean Squared Log Error", "rmsle"),
    ("MSLE", "rmsle"),
    ("RMSE", "rmse"),
    ("Root Mean Squared Error", "rmse"),
    ("MSE", "mse"),
    ("Mean Squared Error", "mse"),
    ("MAPE", "mape"),
    ("Mean Absolute Percentage Error", "mape"),
    ("MAE", "mae"),
    ("R-squared", "r2"),
    ("Quadratic Weighted Kappa", "qwk"),
    ("Cohen Kappa", "qwk"),
    ("Matthews Correlation Coefficient", "mcc"),
    ("MCC", "mcc"),
    ("Normalized Gini", "auc"),
    ("Balanced Accuracy", "balanced_accuracy"),
    ("Categorization Accuracy", "accuracy"),
    ("Mean F1 Score", "f1"),
    ("LogLoss", "logloss"),
])
def test_metric_resolution(name, expected):
    assert m.lookup_metric(name).name == expected


@pytest.mark.parametrize("name,k", [
    ("MAP@3", 3), ("map@5", 5), ("Mean Average Precision @ 3", 3),
    ("MAP@K", 3), ("mapk", 3), ("MAP", 3),
])
def test_map_at_k_resolution(name, k):
    metric = m.lookup_metric(name)
    assert metric.name == "map" and metric.kind == "topk" and metric.k == k


def test_unknown_metric_defaults_by_task():
    assert m.lookup_metric("something exotic") is None
    assert m.resolve_metric("something exotic", "regression").name == "rmse"
    assert m.resolve_metric("something exotic", "classification").name == "auc"


def test_rmsle_is_log_target_value_metric():
    rmsle = m.resolve_metric("RMSLE", "regression")
    assert rmsle.log_target and rmsle.kind == "value" and not rmsle.higher_is_better
    # In log1p space the pipeline's RMSE equals the competition's RMSLE.
    y = np.array([0.0, 10.0, 100.0])
    p = np.array([1.0, 12.0, 90.0])
    expected = np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2))
    assert rmsle.score(np.log1p(y), np.log1p(p)) == pytest.approx(expected)


def test_map_at_k_scoring():
    proba = np.array([
        [0.6, 0.3, 0.1],  # true 0 at rank 1 -> 1
        [0.6, 0.3, 0.1],  # true 1 at rank 2 -> 1/2
        [0.6, 0.3, 0.1],  # true 2 at rank 3 -> 1/3
    ])
    assert m.map_at_k(np.array([0, 1, 2]), proba, 3) == pytest.approx((1 + 0.5 + 1 / 3) / 3)
    assert m.map_at_k(np.array([0, 1, 2]), proba, 1) == pytest.approx(1 / 3)


def test_qwk_and_mcc_scoring():
    y = np.array([0, 1, 2, 2, 1, 0])
    perfect = np.eye(3)[y]
    assert m.resolve_metric("QWK", "classification").score(y, perfect) == pytest.approx(1.0)
    mcc = m.resolve_metric("MCC", "classification")
    assert mcc.score(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.3])) == pytest.approx(1.0)


def test_tune_threshold_applies_to_mcc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=400)
    oof = np.clip(np.where(y == 1, 0.3, 0.1) + rng.normal(0, 0.05, 400), 0, 1)
    metric = m.resolve_metric("MCC", "classification")
    t, s = m.tune_threshold(metric, y, oof)
    assert t < 0.5 and s > metric.score(y, oof)


@pytest.mark.parametrize("pt,em,expected", [
    ("", "RMSLE", "regression"),
    ("", "Mean Squared Log Error", "regression"),
    ("", "MAP@3", "classification"),
    ("", "Quadratic Weighted Kappa", "classification"),
    ("tabular", "MAPE", "regression"),
    ("regression", "AUC", "regression"),  # explicit problem type wins
])
def test_infer_task_kind_from_metric(pt, em, expected):
    assert ms.infer_task_kind(pt, em) == expected


def test_postprocess_topk_labels():
    proba = np.array([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]])
    out = sub.postprocess(proba, metric_kind="topk", label_domain=["a", "b", "c"], k=2)
    assert out.tolist() == ["b c", "a c"]


def test_postprocess_topk_binary_probability():
    out = sub.postprocess(np.array([0.8, 0.1]), metric_kind="topk",
                          label_domain=["no", "yes"], k=2)
    assert out.tolist() == ["yes no", "no yes"]


def test_postprocess_inverse_log():
    out = sub.postprocess(np.log1p(np.array([0.0, 9.0, -0.5])), metric_kind="value",
                          inverse_log=True)
    assert out[1] == pytest.approx(9.0)
    assert (out >= 0).all()
