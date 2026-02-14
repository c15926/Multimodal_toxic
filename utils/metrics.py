"""
Evaluation metrics for toxicity prediction.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
    confusion_matrix
)
from typing import Dict, List, Tuple, Optional
import warnings


def compute_masked_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_prob: Optional[np.ndarray] = None,
                           threshold: float = 0.5) -> Dict[str, float]:
    """
    Compute metrics while handling missing labels (NaN values).

    Args:
        y_true: Ground truth labels (may contain NaN)
        y_pred: Predicted labels (binary)
        y_prob: Predicted probabilities (for AUC)
        threshold: Threshold for converting probabilities to labels

    Returns:
        Dictionary of computed metrics
    """
    # Create mask for valid labels
    mask = ~np.isnan(y_true)

    if mask.sum() == 0:
        return {"auc": np.nan, "f1": np.nan, "precision": np.nan,
                "recall": np.nan, "specificity": np.nan, "balanced_acc": np.nan}

    y_true_valid = y_true[mask].astype(int)

    # Use probabilities if provided, else use predictions
    if y_prob is not None:
        y_prob_valid = y_prob[mask]
        y_pred_valid = (y_prob_valid >= threshold).astype(int)
    else:
        y_pred_valid = y_pred[mask].astype(int)
        y_prob_valid = None

    metrics = {}

    # AUC (requires probabilities and both classes present)
    if y_prob_valid is not None and len(np.unique(y_true_valid)) > 1:
        try:
            metrics["auc"] = roc_auc_score(y_true_valid, y_prob_valid)
        except ValueError:
            metrics["auc"] = np.nan
    else:
        metrics["auc"] = np.nan

    # Other metrics
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        try:
            metrics["f1"] = f1_score(y_true_valid, y_pred_valid, zero_division=0)
        except:
            metrics["f1"] = np.nan

        try:
            metrics["precision"] = precision_score(y_true_valid, y_pred_valid, zero_division=0)
        except:
            metrics["precision"] = np.nan

        try:
            metrics["recall"] = recall_score(y_true_valid, y_pred_valid, zero_division=0)
        except:
            metrics["recall"] = np.nan

        try:
            metrics["balanced_acc"] = balanced_accuracy_score(y_true_valid, y_pred_valid)
        except:
            metrics["balanced_acc"] = np.nan

        # Specificity (True Negative Rate)
        try:
            tn, fp, fn, tp = confusion_matrix(y_true_valid, y_pred_valid, labels=[0, 1]).ravel()
            metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        except:
            metrics["specificity"] = np.nan

    return metrics


def compute_multitask_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                              task_names: Optional[List[str]] = None,
                              threshold: float = 0.5) -> Tuple[Dict[str, Dict], Dict[str, float]]:
    """
    Compute metrics for all tasks in multitask setting.

    Args:
        y_true: Ground truth labels (n_samples, n_tasks)
        y_prob: Predicted probabilities (n_samples, n_tasks)
        task_names: Names of tasks
        threshold: Threshold for binary classification

    Returns:
        Tuple of (per-task metrics dict, macro-average metrics dict)
    """
    n_tasks = y_true.shape[1]

    if task_names is None:
        task_names = [f"Task_{i}" for i in range(n_tasks)]

    per_task_metrics = {}

    for i, task_name in enumerate(task_names):
        metrics = compute_masked_metrics(
            y_true[:, i],
            None,
            y_prob[:, i],
            threshold
        )
        per_task_metrics[task_name] = metrics

    # Compute macro averages
    macro_metrics = {}
    metric_names = ["auc", "f1", "precision", "recall", "specificity", "balanced_acc"]

    for metric_name in metric_names:
        values = [per_task_metrics[task][metric_name] for task in task_names]
        macro_metrics[metric_name] = np.nanmean(values)

    return per_task_metrics, macro_metrics


def print_metrics_table(per_task_metrics: Dict[str, Dict],
                        macro_metrics: Dict[str, float],
                        task_names: List[str]) -> None:
    """
    Print metrics in a formatted table.

    Args:
        per_task_metrics: Per-task metrics dictionary
        macro_metrics: Macro-average metrics dictionary
        task_names: List of task names
    """
    print("\n" + "=" * 80)
    print(f"{'Task':<15} {'AUC':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'Spec':>8} {'BalAcc':>8}")
    print("-" * 80)

    for task_name in task_names:
        m = per_task_metrics[task_name]
        print(f"{task_name:<15} {m['auc']:>8.4f} {m['f1']:>8.4f} {m['precision']:>8.4f} "
              f"{m['recall']:>8.4f} {m['specificity']:>8.4f} {m['balanced_acc']:>8.4f}")

    print("-" * 80)
    print(f"{'Macro Avg':<15} {macro_metrics['auc']:>8.4f} {macro_metrics['f1']:>8.4f} "
          f"{macro_metrics['precision']:>8.4f} {macro_metrics['recall']:>8.4f} "
          f"{macro_metrics['specificity']:>8.4f} {macro_metrics['balanced_acc']:>8.4f}")
    print("=" * 80 + "\n")
