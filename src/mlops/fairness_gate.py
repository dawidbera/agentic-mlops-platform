"""Quality and Fairlearn fairness gate evaluation for candidate ML models."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from fairlearn.metrics import demographic_parity_difference
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from platform_api.config import QualityGatesConfig
from platform_api.errors import QualityGateError


@dataclass(frozen=True)
class EvaluationMetrics:
    """Computed performance and fairness metrics plus gate evaluation result."""

    f1: float
    roc_auc: float
    accuracy: float
    demographic_parity_diff: float
    passed: bool
    reasons: list[str]


def evaluate_quality_and_fairness(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_prob: ArrayLike,
    sensitive_features: ArrayLike,
    gates: QualityGatesConfig | None = None,
) -> EvaluationMetrics:
    """Evaluate classification metrics and Fairlearn demographic parity against gates."""
    cfg = gates or QualityGatesConfig()

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_prob_arr = np.asarray(y_prob)

    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    )
    dp_diff = float(
        abs(
            demographic_parity_difference(
                y_true=y_true_arr,
                y_pred=y_pred_arr,
                sensitive_features=sensitive_features,
            )
        )
    )

    reasons: list[str] = []
    if f1 < cfg.min_f1:
        reasons.append(f"F1 score {f1:.3f} is below threshold {cfg.min_f1:.3f}")
    if roc_auc < cfg.min_roc_auc:
        reasons.append(f"ROC-AUC {roc_auc:.3f} is below threshold {cfg.min_roc_auc:.3f}")
    if dp_diff > cfg.max_demographic_parity_diff:
        reasons.append(
            f"Fairness demographic parity difference {dp_diff:.3f} "
            f"exceeds threshold {cfg.max_demographic_parity_diff:.3f}"
        )

    return EvaluationMetrics(
        f1=round(f1, 4),
        roc_auc=round(roc_auc, 4),
        accuracy=round(accuracy, 4),
        demographic_parity_diff=round(dp_diff, 4),
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def enforce_quality_gate(metrics: EvaluationMetrics) -> None:
    """Raise QualityGateError when any quality or fairness threshold fails."""
    if not metrics.passed:
        raise QualityGateError("; ".join(metrics.reasons))


def format_top_drivers(
    feature_names: tuple[str, ...],
    contributions: np.ndarray[Any, Any],
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    """Format top feature attributions sorted by absolute impact."""
    flat = np.asarray(contributions, dtype=np.float64).reshape(-1)
    ranked_indices = np.argsort(np.abs(flat))[::-1][:top_k]
    return [
        {"feature": feature_names[int(idx)], "shap_value": round(float(flat[int(idx)]), 4)}
        for idx in ranked_indices
    ]
