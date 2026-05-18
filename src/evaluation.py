"""
Evaluation Module
Assesses performance of recommendation systems using:
- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Precision, Recall, F1-Score
- Confusion Matrix
"""

import numpy as np


def compute_rmse(y_true, y_pred):
    """Compute Root Mean Square Error."""
    return np.sqrt(np.mean((np.array(y_pred) - np.array(y_true)) ** 2))


def compute_mae(y_true, y_pred):
    """Compute Mean Absolute Error."""
    return np.mean(np.abs(np.array(y_pred) - np.array(y_true)))


def compute_classification_metrics(y_true, y_pred, threshold=3.5):
    """
    Compute Precision, Recall, F1-Score, and Confusion Matrix.
    Converts rating predictions to binary classification (like/dislike).

    Args:
        y_true: Array of actual ratings
        y_pred: Array of predicted ratings
        threshold: Rating threshold for positive classification (default 3.5)

    Returns:
        Dictionary with precision, recall, f1, accuracy, confusion_matrix
    """
    y_true_bin = np.array(y_true) >= threshold
    y_pred_bin = np.array(y_pred) >= threshold

    tp = np.sum(y_true_bin & y_pred_bin)
    fp = np.sum(~y_true_bin & y_pred_bin)
    fn = np.sum(y_true_bin & ~y_pred_bin)
    tn = np.sum(~y_true_bin & ~y_pred_bin)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    cm = np.array([[tn, fp], [fn, tp]])

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def evaluate_model(y_true, y_pred, model_name="Model", threshold=3.5):
    """
    Full evaluation of model predictions.

    Args:
        y_true: Array of actual ratings
        y_pred: Array of predicted ratings
        model_name: Name for display purposes
        threshold: Rating threshold for classification metrics

    Returns:
        Dictionary with all metrics
    """
    rmse = compute_rmse(y_true, y_pred)
    mae = compute_mae(y_true, y_pred)
    class_metrics = compute_classification_metrics(y_true, y_pred, threshold)

    results = {
        "model_name": model_name,
        "rmse": rmse,
        "mae": mae,
    }
    results.update(class_metrics)

    return results


def print_evaluation_report(results):
    """Print a formatted evaluation report."""
    print(f"\n{'=' * 50}")
    print(f"Evaluation Report: {results['model_name']}")
    print(f"{'=' * 50}")
    print(f"  RMSE:     {results['rmse']:.4f}")
    print(f"  MAE:      {results['mae']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1']:.4f}")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {results['confusion_matrix']}")
    print(f"{'=' * 50}\n")


def compare_models(model_results_list):
    """
    Compare multiple models side by side.

    Args:
        model_results_list: List of result dictionaries from evaluate_model()
    """
    print(f"\n{'=' * 70}")
    print(f"{'Model':<20} {'RMSE':<10} {'MAE':<10} {'Precision':<12} {'Recall':<10} {'F1':<10}")
    print(f"{'=' * 70}")
    for r in model_results_list:
        print(
            f"{r['model_name']:<20} {r['rmse']:<10.4f} {r['mae']:<10.4f} "
            f"{r['precision']:<12.4f} {r['recall']:<10.4f} {r['f1']:<10.4f}"
        )
    print(f"{'=' * 70}\n")
