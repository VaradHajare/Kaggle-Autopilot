"""Competition metrics: resolution from Kaggle's free-text metric name, scoring,
and the per-metric facts the rest of the pipeline depends on.

Each `Metric` records:
  - `kind`: what the submission holds and how predictions are scored
      value -> raw regression values
      proba -> class probabilities (AUC, logloss)
      label -> class labels (accuracy, F1, MCC, QWK, ...); binary probabilities
               are cut at a decision threshold
      topk  -> space-separated top-k labels per row (MAP@k)
  - `task`: the task the metric implies, used to infer regression vs
    classification when the competition's problem type is silent.
  - `log_target`: RMSLE / MSLE. The pipeline trains on log1p(y) and scores RMSE
    in that space (RMSLE(y, p) == RMSE(log1p y, log1p p)); the submission is
    mapped back with expm1. Optimizing in log space is the standard approach and
    keeps every model, blend and threshold consistent with the real metric.

Resolution never maps a label metric to a proba metric or vice versa, which
would write the wrong kind of value into the submission and score ~0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class Metric:
    name: str
    higher_is_better: bool
    kind: str  # "value" | "proba" | "label" | "topk"
    task: str = "classification"  # "classification" | "regression"
    k: int = 0  # MAP@k only
    log_target: bool = False  # RMSLE: train/score in log1p space

    def score(
        self, y_true: np.ndarray, preds: np.ndarray, *, threshold: float = 0.5
    ) -> float:
        """Score predictions. `threshold` only affects binary label metrics,
        where 1D probabilities are cut into class labels."""
        n = self.name
        y_true = np.asarray(y_true)
        preds = np.asarray(preds)
        if n in ("rmse", "rmsle"):  # rmsle: y and preds are already log1p
            return float(np.sqrt(mean_squared_error(y_true, preds)))
        if n == "mse":
            return float(mean_squared_error(y_true, preds))
        if n == "mae":
            return float(mean_absolute_error(y_true, preds))
        if n == "mape":
            return float(mean_absolute_percentage_error(y_true, preds))
        if n == "r2":
            return float(r2_score(y_true, preds))
        if n == "auc":
            if preds.ndim == 1:
                return float(roc_auc_score(y_true, preds))
            return float(roc_auc_score(y_true, preds, multi_class="ovr"))
        if n == "logloss":
            return float(log_loss(y_true, preds))
        if n == "map":
            return map_at_k(y_true, preds, self.k)
        labels = to_labels(preds, threshold)
        if n == "f1":
            avg = "binary" if preds.ndim == 1 else "macro"
            return float(f1_score(y_true, labels, average=avg))
        if n == "mcc":
            return float(matthews_corrcoef(y_true, labels))
        if n == "qwk":
            return float(cohen_kappa_score(y_true, labels, weights="quadratic"))
        if n == "balanced_accuracy":
            return float(balanced_accuracy_score(y_true, labels))
        return float(accuracy_score(y_true, labels))  # accuracy default


def to_labels(preds: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    preds = np.asarray(preds)
    if preds.ndim == 1:
        return (preds > threshold).astype(int)
    return preds.argmax(axis=1)


def as_class_matrix(preds: np.ndarray) -> np.ndarray:
    """(n, K) class probabilities; a 1D binary P(class 1) becomes [1-p, p]."""
    preds = np.asarray(preds, dtype=float)
    if preds.ndim == 1:
        return np.column_stack([1.0 - preds, preds])
    return preds


def top_k_indices(preds: np.ndarray, k: int) -> np.ndarray:
    """(n, k) class indices ordered from most to least probable."""
    proba = as_class_matrix(preds)
    k = max(1, min(k, proba.shape[1]))
    # Stable sort on the negated scores keeps the lower class index on ties.
    return np.argsort(-proba, axis=1, kind="stable")[:, :k]


def map_at_k(y_true: np.ndarray, preds: np.ndarray, k: int) -> float:
    """Mean average precision at k with one true label per row: 1/rank of the
    true class if it is within the top k, else 0."""
    top = top_k_indices(preds, k)
    hits = top == np.asarray(y_true).reshape(-1, 1)
    ranks = np.arange(1, top.shape[1] + 1)
    return float((hits / ranks).sum(axis=1).mean())


_REG = "regression"
_CLS = "classification"
_METRICS: dict[str, Metric] = {
    "rmse": Metric("rmse", False, "value", _REG),
    "rmsle": Metric("rmsle", False, "value", _REG, log_target=True),
    "mse": Metric("mse", False, "value", _REG),
    "mae": Metric("mae", False, "value", _REG),
    "mape": Metric("mape", False, "value", _REG),
    "r2": Metric("r2", True, "value", _REG),
    "auc": Metric("auc", True, "proba", _CLS),
    "logloss": Metric("logloss", False, "proba", _CLS),
    "accuracy": Metric("accuracy", True, "label", _CLS),
    "balanced_accuracy": Metric("balanced_accuracy", True, "label", _CLS),
    "f1": Metric("f1", True, "label", _CLS),
    "mcc": Metric("mcc", True, "label", _CLS),
    "qwk": Metric("qwk", True, "label", _CLS),
}

_ALIASES = {
    "rootmeansquarederror": "rmse",
    "meansquarederror": "mse",
    "meanabsoluteerror": "mae",
    "logarithmicloss": "logloss",
    "areaunderthecurve": "auc",
    "rocauc": "auc",
    "msle": "rmsle",
    "kappa": "qwk",
}

# Checked in order, so more specific names come first ("rmsle" before "rmse",
# "meanabsolutepercentage" before "meanabsolute", "balancedaccuracy" before
# "accuracy"). MSLE ranks models identically to RMSLE, so it shares its pipeline.
_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("rmsle", "rmsle"), ("msle", "rmsle"),
    ("rootmeansquaredlog", "rmsle"), ("meansquaredlog", "rmsle"),
    ("rmse", "rmse"), ("rootmeansquared", "rmse"),
    ("mse", "mse"), ("meansquared", "mse"),
    ("mape", "mape"), ("meanabsolutepercentage", "mape"),
    ("mae", "mae"), ("meanabsolute", "mae"),
    ("r2", "r2"), ("rsquared", "r2"), ("coefficientofdetermination", "r2"),
    ("logloss", "logloss"), ("logarithmicloss", "logloss"),
    ("crossentropy", "logloss"),
    ("auc", "auc"), ("areaunder", "auc"),
    # Normalized Gini = 2*AUC - 1: same ranking, same probability submission.
    ("gini", "auc"),
    ("quadraticweightedkappa", "qwk"), ("qwk", "qwk"), ("kappa", "qwk"),
    ("matthews", "mcc"), ("mcc", "mcc"),
    ("f1", "f1"),
    ("balancedaccuracy", "balanced_accuracy"),
    ("accuracy", "accuracy"),
)

# MAP@k: "MAP@3", "MAP@ 5", "Mean Average Precision @ 3", "mapk" (k defaults
# to 3 when no number is given, Kaggle's most common choice).
_MAP_RE = re.compile(r"^(?:map|meanaverageprecision)(?:@|at)?k?(\d*)$")
_MAP_DEFAULT_K = 3


def _normalize(eval_metric: str) -> str:
    return re.sub(r"[\s_\-()]+", "", (eval_metric or "").strip().lower())


def lookup_metric(eval_metric: str) -> Metric | None:
    """Resolve a Kaggle metric name, or None when it is not recognized."""
    key = _normalize(eval_metric)
    if not key:
        return None
    key = _ALIASES.get(key, key)
    if key in _METRICS:
        return _METRICS[key]
    m = _MAP_RE.match(key)
    if m:
        k = int(m.group(1)) if m.group(1) else _MAP_DEFAULT_K
        return Metric("map", True, "topk", _CLS, k=k)
    for needle, name in _SUBSTRINGS:
        if needle in key:
            return _METRICS[name]
    return None


def resolve_metric(eval_metric: str, task_kind: str) -> Metric:
    """Resolve a metric, defaulting to RMSE (regression) or AUC (classification)
    when the name is not recognized."""
    found = lookup_metric(eval_metric)
    if found is not None:
        return found
    return _METRICS["rmse"] if task_kind == "regression" else _METRICS["auc"]


def metric_task(eval_metric: str) -> str | None:
    """The task a recognized metric implies, or None."""
    found = lookup_metric(eval_metric)
    return found.task if found is not None else None


# Candidate cut-offs for binary label metrics. 0.5 is included so tuning can
# never do worse than the default on the OOF predictions it is fit to.
THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 91), 4)


def tune_threshold(
    metric: Metric, y_true: np.ndarray, oof: np.ndarray
) -> tuple[float, float]:
    """Pick the probability cut-off that optimizes a binary label metric on OOF.

    Returns (threshold, score_at_threshold). For anything other than a 1D binary
    probability vector scored by a label metric this is a no-op that returns
    (0.5, score at 0.5). Ties keep the cut-off closest to 0.5, so the default is
    only abandoned for a real gain.
    """
    oof = np.asarray(oof)
    base = metric.score(y_true, oof)
    if metric.kind != "label" or oof.ndim != 1:
        return 0.5, base
    best_t, best_s = 0.5, base
    for t in sorted(THRESHOLD_GRID, key=lambda v: abs(v - 0.5)):
        s = metric.score(y_true, oof, threshold=float(t))
        if (s > best_s) if metric.higher_is_better else (s < best_s):
            best_t, best_s = float(t), s
    return best_t, best_s
