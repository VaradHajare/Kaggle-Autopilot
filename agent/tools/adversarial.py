"""Adversarial validation: can a classifier tell train rows from test rows?

A cross-validated AUC near 0.5 means the two sets look alike, so CV on train is
a fair stand-in for the leaderboard. A high AUC means distribution shift: CV can
be optimistic, and the features the classifier leans on are the ones drifting.
Run on the model-ready (preprocessed) feature matrices at the end of Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Rows sampled from each side: enough for a stable AUC, cheap on big data.
MAX_ROWS_PER_SIDE = 20_000


@dataclass
class AdversarialResult:
    auc: float
    # Feature -> mean importance, highest first (top 10).
    top_features: list[tuple[str, float]] = field(default_factory=list)


def adversarial_validation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    seed: int = 42,
    n_splits: int = 3,
    max_rows_per_side: int = MAX_ROWS_PER_SIDE,
) -> AdversarialResult | None:
    """Cross-validated train-vs-test AUC on the shared columns.

    Returns None when there is nothing to compare (no shared columns or too few
    rows on either side).
    """
    from lightgbm import LGBMClassifier  # noqa: PLC0415

    cols = [c for c in train.columns if c in test.columns]
    if not cols or len(train) < n_splits or len(test) < n_splits:
        return None
    tr = train[cols]
    te = test[cols]
    if len(tr) > max_rows_per_side:
        tr = tr.sample(max_rows_per_side, random_state=seed)
    if len(te) > max_rows_per_side:
        te = te.sample(max_rows_per_side, random_state=seed)

    X = pd.concat([tr, te], ignore_index=True)
    y = np.r_[np.zeros(len(tr), dtype=int), np.ones(len(te), dtype=int)]
    oof = np.zeros(len(X))
    importances = np.zeros(len(cols))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in cv.split(X, y):
        # Gain importance: split counts credit noise features the model keeps
        # splitting on after one drifting feature has already done the work.
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                             importance_type="gain", random_state=seed, n_jobs=1,
                             verbose=-1)
        clf.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
        importances += clf.feature_importances_
    auc = float(roc_auc_score(y, oof))
    ranked = sorted(zip(cols, importances / n_splits), key=lambda t: t[1], reverse=True)
    return AdversarialResult(auc=auc, top_features=[(c, float(v)) for c, v in ranked[:10]])
