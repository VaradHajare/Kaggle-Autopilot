"""Phase 7 — Submission generation: map predictions into the sample_submission
format, apply metric-appropriate post-processing, and validate before writing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agent.errors import SubmissionError
from agent.metrics import top_k_indices

PROBA_CLIP = (1e-6, 1.0 - 1e-6)


def postprocess(
    preds: np.ndarray,
    *,
    metric_kind: str,
    label_domain: list | None = None,
    threshold: float = 0.5,
    k: int = 0,
    inverse_log: bool = False,
) -> np.ndarray:
    """Apply metric-driven post-processing.

    proba  -> clip to [1e-6, 1-1e-6]
    value  -> raw floats; with `inverse_log` (RMSLE) mapped back from log1p
              space with expm1 and clipped at 0
    label  -> argmax (multiclass) or `threshold` cut (binary), mapped into
              label_domain
    topk   -> the k most probable labels per row, space-separated (MAP@k)
    """
    preds = np.asarray(preds)
    if metric_kind == "proba":
        return np.clip(preds, *PROBA_CLIP)
    if metric_kind == "value":
        if inverse_log:
            return np.clip(np.expm1(preds), 0.0, None)
        return preds
    domain = list(label_domain) if label_domain is not None else None

    def decode(i: int):
        if domain is None:
            return i
        return domain[i] if i < len(domain) else domain[-1]

    if metric_kind == "topk":
        top = top_k_indices(preds, k or 1)
        return np.array([" ".join(str(decode(int(i))) for i in row) for row in top])
    # label
    if preds.ndim == 2:
        idx = preds.argmax(axis=1)
    else:
        idx = (preds > threshold).astype(int)
    if domain is not None:
        return np.array([decode(int(i)) for i in idx])
    return idx


def build_submission(
    sample: pd.DataFrame,
    *,
    id_column: str,
    target_columns: list[str],
    preds: np.ndarray,
) -> pd.DataFrame:
    """Construct a submission DataFrame matching `sample`'s columns and row order."""
    out = pd.DataFrame()
    out[id_column] = sample[id_column].values
    preds = np.asarray(preds)

    if len(target_columns) == 1:
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds.ravel()
        if preds.ndim == 2:
            raise SubmissionError(
                "Single target column but 2D predictions — apply label/proba "
                "reduction before build_submission."
            )
        out[target_columns[0]] = preds
    else:
        if preds.ndim != 2 or preds.shape[1] != len(target_columns):
            raise SubmissionError(
                f"Expected predictions of shape (n, {len(target_columns)}), "
                f"got {preds.shape}."
            )
        for i, col in enumerate(target_columns):
            out[col] = preds[:, i]
    return out[sample.columns.tolist()]


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Raise SubmissionError if the submission doesn't match the sample format."""
    if list(submission.columns) != list(sample.columns):
        raise SubmissionError(
            f"Column mismatch: {list(submission.columns)} != {list(sample.columns)}"
        )
    if len(submission) != len(sample):
        raise SubmissionError(
            f"Row count {len(submission)} != expected {len(sample)}"
        )
    numeric = submission.select_dtypes(include=[np.number])
    if numeric.isna().any().any():
        raise SubmissionError("Submission contains NaN values.")
    if np.isinf(numeric.to_numpy()).any():
        raise SubmissionError("Submission contains infinite values.")


def submission_filename(timestamp: str, cv_score: float) -> str:
    """Filename encodes the CV score for easy identification."""
    return f"submission_{timestamp}_cv{cv_score:.5f}.csv"
