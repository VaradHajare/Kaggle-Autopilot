"""Phase 5b — Training & Cross-Validation.

Per model: an Optuna study (study-level timeout, not a manual clock) with an
early-stopping heuristic, CV with deferred target/group encoding fit IN-FOLD,
then a full-train refit. Artifacts written per model:

  <name>_oof.npy          OOF predictions (k-fold, averaged over seeds)
  <name>_test.npy         test predictions from the full-train model(s)
  <name>_foldtest.npy     fold-averaged test predictions (stacking input)
  <name>_holdout.npy / <name>_foldholdout.npy   same, for the holdout rows
  <name>_fold<k>.joblib   one model per fold (used for correct stacking)
  <name>_fulltrain.joblib (extra seeds add a _s<seed> suffix)

The in-fold encoding path is mandatory: deferred ops are fit on each fold's
training rows only — never on full train inside the CV loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from agent.memory import CVResult, FEOperation
from agent.metrics import (  # noqa: F401 — re-exported
    THRESHOLD_GRID,
    Metric,
    lookup_metric,
    metric_task,
    resolve_metric,
    to_labels,
    tune_threshold,
)
from agent.tools.feature_engineering import apply_deferred_op

optuna.logging.set_verbosity(optuna.logging.WARNING)

EARLY_STOP_MIN_TRIALS = 10
EARLY_STOP_REL = 0.15


# ----------------------------------------------------------------- metrics
# Metric resolution and scoring live in agent.metrics; re-exported here because
# the trainer is where callers have always found them.
_to_labels = to_labels


def encode_target(
    y: pd.Series, task_kind: str, *, log_target: bool = False
) -> tuple[pd.Series, list]:
    """Map a classification target to integer codes 0..K-1 in sorted label order.

    Returns (encoded, classes) where classes[code] is the original label. Kaggle
    targets are often strings or booleans ("yes"/"no", "Class_1", True/False).
    Several estimators (XGBoost) require integer labels, and the label metrics
    compare thresholded integer predictions against y — so the whole pipeline
    trains and scores on codes and decodes only when writing the submission.
    Regression targets are returned as float with an empty class list; with
    `log_target` (RMSLE) they are log1p-transformed, negatives clipped to 0 as
    the metric itself requires.
    """
    if task_kind != "classification":
        values = pd.to_numeric(y, errors="coerce").astype(float)
        if log_target:
            values = np.log1p(values.clip(lower=0))
        return values, []
    classes, codes = np.unique(y.to_numpy(), return_inverse=True)
    return pd.Series(codes.astype(int), index=y.index, name=y.name), classes.tolist()


# ----------------------------------------------------------------- estimators
def build_estimator(name: str, params: dict, *, seed: int = 42):
    p = dict(params)
    if name == "LGBMClassifier":
        from lightgbm import LGBMClassifier  # noqa: PLC0415
        return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, **p)
    if name == "LGBMRegressor":
        from lightgbm import LGBMRegressor  # noqa: PLC0415
        return LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1, **p)
    if name == "XGBClassifier":
        from xgboost import XGBClassifier  # noqa: PLC0415
        return XGBClassifier(random_state=seed, n_jobs=1, **p)
    if name == "XGBRegressor":
        from xgboost import XGBRegressor  # noqa: PLC0415
        return XGBRegressor(random_state=seed, n_jobs=1, **p)
    if name == "CatBoostClassifier":
        from catboost import CatBoostClassifier  # noqa: PLC0415
        # allow_writing_files=False stops CatBoost dumping a catboost_info/ dir
        # into the cwd (repo root) — all artifacts must stay under runs/<slug>/.
        return CatBoostClassifier(
            random_state=seed, verbose=0, allow_writing_files=False, **p
        )
    if name == "CatBoostRegressor":
        from catboost import CatBoostRegressor  # noqa: PLC0415
        return CatBoostRegressor(
            random_state=seed, verbose=0, allow_writing_files=False, **p
        )
    if name == "RandomForestClassifier":
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
        return RandomForestClassifier(random_state=seed, n_jobs=1, **p)
    if name == "RandomForestRegressor":
        from sklearn.ensemble import RandomForestRegressor  # noqa: PLC0415
        return RandomForestRegressor(random_state=seed, n_jobs=1, **p)
    if name == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
        return LogisticRegression(max_iter=1000, **p)
    if name == "Ridge":
        from sklearn.linear_model import Ridge  # noqa: PLC0415
        return Ridge(random_state=seed, **p)
    raise ValueError(f"Unknown estimator {name!r}")


def sample_params(trial: optuna.Trial, space: dict) -> dict:
    """Sample one parameter set from a configs/models.yaml search space."""
    params: dict = {}
    for pname, spec in space.items():
        t = spec["type"]
        if t == "int":
            params[pname] = trial.suggest_int(pname, spec["low"], spec["high"])
        elif t == "float":
            params[pname] = trial.suggest_float(
                pname, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif t == "categorical":
            params[pname] = trial.suggest_categorical(pname, spec["choices"])
    return params


# ----------------------------------------------------------------- CV
class GroupedCV:
    """A group-aware splitter that remembers its groups.

    Every consumer in the pipeline calls `cv.split(X, y)` without groups; this
    wrapper supplies the stored group labels so rows of one entity (or exact
    duplicates) always share a fold, without threading groups through every
    call site. Also accepted by sklearn's `cross_val_predict` as a splitter.
    """

    def __init__(self, base, groups: np.ndarray) -> None:
        self.base = base
        self.groups = np.asarray(groups)
        self._folds: list[tuple[np.ndarray, np.ndarray]] | None = None

    def split(self, X, y=None, groups=None):
        if len(self.groups) != len(X):
            raise ValueError(
                f"GroupedCV has {len(self.groups)} group labels but got {len(X)} rows."
            )
        # Folds are computed once and reused: every Optuna trial, refit and
        # scoring pass re-splits, and StratifiedGroupKFold loops over groups in
        # Python. Group validity doesn't depend on y, so a cached split stays
        # correct for every target.
        if self._folds is None:
            self._folds = list(self.base.split(X, y, self.groups))
        yield from self._folds

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.base.get_n_splits()


def make_cv(
    task_kind: str, is_time_series: bool, n_splits: int, seed: int,
    groups: np.ndarray | None = None,
):
    """The CV splitter. Time series -> forward-chaining; grouped data ->
    StratifiedGroupKFold (classification) / GroupKFold (regression); else
    shuffled (stratified) k-fold. Grouping is ignored for time series, and when
    there are fewer distinct groups than folds."""
    if is_time_series:
        return TimeSeriesSplit(n_splits=n_splits)
    if groups is not None and len(np.unique(groups)) >= n_splits:
        if task_kind == "classification":
            base = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        else:
            base = GroupKFold(n_splits=n_splits)
        return GroupedCV(base, groups)
    if task_kind == "classification":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def covered_mask(cv, y) -> np.ndarray:
    """Boolean mask of rows that land in some validation fold.

    All True for k-fold (every row is validated exactly once). For
    TimeSeriesSplit the initial block is never in any validation fold, so those
    OOF predictions stay at their init value (undefined) and must be excluded
    from scoring and blending — otherwise the metric is computed over rows the
    models never predicted. Fold assignment depends only on the sample count and
    (for stratification) y, so a placeholder X reproduces the training splits.
    """
    n = len(y)
    mask = np.zeros(n, dtype=bool)
    for _, va_idx in cv.split(np.empty((n, 1)), y):
        mask[va_idx] = True
    return mask


def fold_scores(metric: Metric, cv, y, preds, *, threshold: float = 0.5) -> list[float]:
    """Metric on each validation fold of `cv` — the fold-to-fold spread is the
    noise yardstick for the iteration gate and the Phase 9 thresholds."""
    y_np = np.asarray(y)
    preds = np.asarray(preds)
    out: list[float] = []
    for _, va_idx in cv.split(np.empty((len(y_np), 1)), y_np):
        try:
            out.append(metric.score(y_np[va_idx], preds[va_idx], threshold=threshold))
        except ValueError:  # e.g. a single class in a tiny fold for AUC
            continue
    return out


def holdout_mask(
    y: pd.Series, fraction: float, *, task_kind: str, seed: int,
    groups: np.ndarray | None = None, is_time_series: bool = False,
) -> np.ndarray:
    """Deterministic boolean mask of holdout rows (True = held out).

    Time series: the LAST rows (a random holdout would train on the future).
    Otherwise stratified for classification and group-aware when groups are
    given (an entity is either entirely held out or not at all). Recomputed
    from the same inputs wherever it is needed, so it is never stored.
    """
    n = len(y)
    mask = np.zeros(n, dtype=bool)
    if fraction <= 0:
        return mask
    if is_time_series:
        mask[n - max(1, int(round(n * fraction))):] = True
        return mask
    idx = np.arange(n)
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        _, hold = next(splitter.split(idx, y, groups))
    else:
        stratify = y if task_kind == "classification" else None
        _, hold = train_test_split(idx, test_size=fraction, random_state=seed,
                                   stratify=stratify)
    mask[hold] = True
    return mask


def _predict(est, X: pd.DataFrame, task_kind: str) -> np.ndarray:
    if task_kind == "regression":
        return np.asarray(est.predict(X))
    proba = np.asarray(est.predict_proba(X))
    return proba[:, 1] if proba.shape[1] == 2 else proba


def _augment(
    base: pd.DataFrame, raw: pd.DataFrame, fit_raw: pd.DataFrame,
    fit_y: pd.Series, deferred: list[FEOperation],
) -> pd.DataFrame:
    """Append in-fold deferred encodings to a base feature frame."""
    if not deferred:
        return base
    out = base.copy()
    for op in deferred:
        out[op.output_name] = apply_deferred_op(op, fit_raw, fit_y, raw).to_numpy()
    return out


def cross_validate(
    name: str, params: dict, X: pd.DataFrame, y: pd.Series, raw_train: pd.DataFrame,
    deferred_ops: list[FEOperation], task_kind: str, cv, *, seed: int = 42,
) -> tuple[np.ndarray, list, list[np.ndarray]]:
    """K-fold fit with in-fold deferred encodings.

    Returns (oof, fold_models, fold_train_indices). Deferred ops are fit on each
    fold's training rows only.
    """
    oof = _alloc_oof(y, X, task_kind)
    fold_models = []
    fold_tr_indices: list[np.ndarray] = []
    for tr_idx, va_idx in cv.split(X, y):
        Xtr = _augment(X.iloc[tr_idx], raw_train.iloc[tr_idx],
                       raw_train.iloc[tr_idx], y.iloc[tr_idx], deferred_ops)
        Xva = _augment(X.iloc[va_idx], raw_train.iloc[va_idx],
                       raw_train.iloc[tr_idx], y.iloc[tr_idx], deferred_ops)
        est = build_estimator(name, params, seed=seed)
        est.fit(Xtr, y.iloc[tr_idx])
        oof[va_idx] = _predict(est, Xva, task_kind)
        fold_models.append(est)
        fold_tr_indices.append(tr_idx)
    return oof, fold_models, fold_tr_indices


# Estimators whose fit depends on the seed; deterministic ones (linear models)
# gain nothing from seed averaging.
_STOCHASTIC = ("LGBM", "XGB", "CatBoost", "RandomForest")


def seeds_for(name: str, n_seeds: int, base_seed: int = 42) -> list[int]:
    if n_seeds > 1 and name.startswith(_STOCHASTIC):
        return [base_seed + j for j in range(n_seeds)]
    return [base_seed]


# ----------------------------------------------------------------- training
@dataclass
class TrainArtifacts:
    cv_result: CVResult
    oof: np.ndarray
    test_pred: np.ndarray | None
    fold_test_preds: list[np.ndarray] = field(default_factory=list)
    holdout_pred: np.ndarray | None = None


def train_model(
    *,
    name: str,
    space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    raw_train: pd.DataFrame,
    X_test: pd.DataFrame | None,
    raw_test: pd.DataFrame | None,
    deferred_ops: list[FEOperation],
    task_kind: str,
    metric: Metric,
    cv,
    models_dir: Path,
    n_trials: int = 50,
    timeout: int | None = 3600,
    best_prior_score: float | None = None,
    n_seeds: int = 1,
    X_holdout: pd.DataFrame | None = None,
    raw_holdout: pd.DataFrame | None = None,
    target: str | None = None,
    sampler_seed: int = 42,
) -> TrainArtifacts:
    """Optuna-tune `name`, refit on full train, persist artifacts, return results.

    After tuning, the CV and full-train refits are repeated for each seed in
    `seeds_for(name, n_seeds)` and averaged. Each evaluation set (test and,
    optionally, holdout) gets fold-averaged predictions (the stacking input,
    `<name>_fold<set>.npy`) and full-train predictions (`<name>_<set>.npy`).
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    direction = "maximize" if metric.higher_is_better else "minimize"

    # --- Optuna study with early-stopping callback.
    # Score only rows that were actually validated. For k-fold this is every row;
    # for TimeSeriesSplit it drops the never-validated initial block.
    y_np = y.to_numpy()
    covered = covered_mask(cv, y)
    trial_scores: list[float] = []
    pruned_early = {"flag": False}

    def objective(trial: optuna.Trial) -> float:
        params = sample_params(trial, space)
        oof, _, _ = cross_validate(name, params, X, y, raw_train, deferred_ops,
                                   task_kind, cv)
        s = metric.score(y_np[covered], oof[covered])
        trial_scores.append(s)
        return s

    def early_stop(study, trial) -> None:
        if best_prior_score is None or len(trial_scores) < EARLY_STOP_MIN_TRIALS:
            return
        median = float(np.median(trial_scores[:EARLY_STOP_MIN_TRIALS]))
        if metric.higher_is_better:
            worse = median < best_prior_score * (1 - EARLY_STOP_REL)
        else:
            worse = median > best_prior_score * (1 + EARLY_STOP_REL)
        if worse:
            pruned_early["flag"] = True
            study.stop()

    study = optuna.create_study(direction=direction,
                                sampler=optuna.samplers.TPESampler(seed=sampler_seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[early_stop])
    best_params = study.best_params

    eval_sets = {
        k: v for k, v in {"test": (X_test, raw_test),
                          "holdout": (X_holdout, raw_holdout)}.items()
        if v[0] is not None
    }
    seeds = seeds_for(name, n_seeds)
    oof_sum = None
    fold_sum: dict[str, list[np.ndarray]] = {k: [] for k in eval_sets}
    full_sum: dict[str, np.ndarray] = {}
    for j, seed in enumerate(seeds):
        # --- CV refit with best params: OOF + per-fold models + fold eval preds.
        oof, fold_models, fold_tr_indices = cross_validate(
            name, best_params, X, y, raw_train, deferred_ops, task_kind, cv, seed=seed)
        oof_sum = oof if oof_sum is None else oof_sum + oof
        suffix = "" if j == 0 else f"_s{seed}"
        for k, (est, tr_idx) in enumerate(zip(fold_models, fold_tr_indices)):
            joblib.dump(est, models_dir / f"{name}_fold{k}{suffix}.joblib")
            for set_name, (X_e, raw_e) in eval_sets.items():
                # Encode with THIS fold's training rows only, matching exactly
                # what the fold model saw at fit time; the full-train encoding
                # would feed it a distribution it was never trained on and
                # corrupt the stacking meta-test features.
                X_aug = _augment(X_e, raw_e, raw_train.iloc[tr_idx],
                                 y.iloc[tr_idx], deferred_ops)
                pred = _predict(est, X_aug, task_kind)
                if j == 0:
                    fold_sum[set_name].append(pred)
                else:
                    fold_sum[set_name][k] = fold_sum[set_name][k] + pred

        # --- Full-train refit (deferred ops fit on full train).
        Xfull = _augment(X, raw_train, raw_train, y, deferred_ops)
        full_est = build_estimator(name, best_params, seed=seed)
        full_est.fit(Xfull, y)
        joblib.dump(full_est, models_dir / f"{name}_fulltrain{suffix}.joblib")
        for set_name, (X_e, raw_e) in eval_sets.items():
            pred = _predict(full_est, _augment(X_e, raw_e, raw_train, y, deferred_ops),
                            task_kind)
            full_sum[set_name] = pred if set_name not in full_sum else full_sum[set_name] + pred

    n = len(seeds)
    oof = oof_sum / n
    fold_preds = {k: [p / n for p in v] for k, v in fold_sum.items()}
    full_preds = {k: v / n for k, v in full_sum.items()}
    for set_name in eval_sets:
        # Fold-averaged predictions — the correct stacking inference input.
        np.save(models_dir / f"{name}_fold{set_name}.npy",
                np.mean(fold_preds[set_name], axis=0))
        np.save(models_dir / f"{name}_{set_name}.npy", full_preds[set_name])
    np.save(models_dir / f"{name}_oof.npy", oof)

    final_score = metric.score(y_np[covered], oof[covered])
    result = CVResult(
        model=name,
        oof_score=final_score,
        status="PRUNED_EARLY" if pruned_early["flag"] else "COMPLETE",
        best_params=best_params,
        n_trials=len(study.trials),
        target=target,
        fold_scores=fold_scores(metric, cv, y_np, oof),
    )
    return TrainArtifacts(
        result, oof, full_preds.get("test"), fold_preds.get("test", []),
        full_preds.get("holdout"),
    )


def baseline_score(
    *, X: pd.DataFrame, y: pd.Series, raw_train: pd.DataFrame,
    deferred_ops: list[FEOperation], task_kind: str, metric: Metric, cv,
) -> float:
    """CV score of default-parameter LightGBM on the same folds and features:
    the floor that tuning, ensembling and iterations must beat."""
    name = "LGBMClassifier" if task_kind == "classification" else "LGBMRegressor"
    oof, _, _ = cross_validate(name, {}, X, y, raw_train, deferred_ops, task_kind, cv)
    covered = covered_mask(cv, y)
    return metric.score(y.to_numpy()[covered], oof[covered])


def _alloc_oof(y: pd.Series, X: pd.DataFrame, task_kind: str) -> np.ndarray:
    n_classes = y.nunique()
    if task_kind == "classification" and n_classes > 2:
        return np.zeros((len(y), n_classes))
    return np.zeros(len(y))


# ----------------------------------------------------------------- Phase 5a probe
def probe_feature_importance(
    name: str, X: pd.DataFrame, y: pd.Series, *, task_kind: str, seed: int = 42
) -> pd.Series:
    """Fast importance probe: fit the model with default params on a 3-fold split
    and return mean importances per feature (descending).

    Uses native feature_importances_ when available, else permutation importance.
    """
    from sklearn.inspection import permutation_importance  # noqa: PLC0415

    cv = make_cv(task_kind, is_time_series=False, n_splits=3, seed=seed)
    totals = np.zeros(X.shape[1])
    n = 0
    for tr_idx, va_idx in cv.split(X, y):
        est = build_estimator(name, {})
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        if hasattr(est, "feature_importances_"):
            totals += np.asarray(est.feature_importances_, dtype=float)
        else:
            r = permutation_importance(
                est, X.iloc[va_idx], y.iloc[va_idx], n_repeats=3, random_state=seed
            )
            totals += r.importances_mean
        n += 1
    importances = pd.Series(totals / max(n, 1), index=X.columns)
    return importances.sort_values(ascending=False)
