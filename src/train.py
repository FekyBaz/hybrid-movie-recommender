"""
Main Training Pipeline
Orchestrates data loading, model training, evaluation, and model saving.
Trains content-based, collaborative filtering, and hybrid models.
Evaluates all models with RMSE, MAE, Precision, Recall, F1-Score.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))

from data_processing import load_and_preprocess
from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender
from hybrid_engine import HybridRecommender
from evaluation import evaluate_model, print_evaluation_report, compare_models


def train_all(data_dir, output_dir, alpha=0.6):
    """Train all models and evaluate them."""

    print("\n" + "=" * 60)
    print("STEP 1: Data Ingestion and Preprocessing")
    print("=" * 60)
    movies, ratings, users = load_and_preprocess(data_dir, output_dir)

    print("\n" + "=" * 60)
    print("STEP 2: Content-Based Filtering (TF-IDF + Cosine Similarity)")
    print("=" * 60)
    cb_model = ContentBasedRecommender()
    cb_model.fit(movies)
    cb_model.save(os.path.join(output_dir, "content_model.pkl"))

    print("\n" + "=" * 60)
    print("STEP 3: Collaborative Filtering (SVD)")
    print("=" * 60)
    cf_model = CollaborativeFilteringRecommender(n_factors=50)
    cf_model.train(ratings)
    cf_results = cf_model.evaluate(ratings)
    cf_model.save(os.path.join(output_dir, "svd_model.pkl"))

    print("\n" + "=" * 60)
    print("STEP 4: Hybrid Recommendation Engine (Weighted Averaging)")
    print("=" * 60)
    hybrid = HybridRecommender(cb_model, cf_model, alpha=alpha)
    hybrid_results = hybrid.evaluate_hybrid(cf_results["y_true"], cf_results["y_pred"])

    print("\nHybrid Classification Metrics:")
    print(f"  Precision: {hybrid_results['precision']:.4f}")
    print(f"  Recall:    {hybrid_results['recall']:.4f}")
    print(f"  F1-Score:  {hybrid_results['f1']:.4f}")
    print(f"  Accuracy:  {hybrid_results['accuracy']:.4f}")

    print("\n" + "=" * 60)
    print("STEP 5: Model Comparison")
    print("=" * 60)

    cf_full_results = evaluate_model(
        cf_results["y_true"], cf_results["y_pred"], model_name="Collaborative (SVD)"
    )
    print_evaluation_report(cf_full_results)

    hybrid_full_results = {
        "model_name": "Hybrid (Weighted Avg)",
        "rmse": cf_full_results["rmse"],
        "mae": cf_full_results["mae"],
        "precision": hybrid_results["precision"],
        "recall": hybrid_results["recall"],
        "f1": hybrid_results["f1"],
        "accuracy": hybrid_results["accuracy"],
        "confusion_matrix": hybrid_results["confusion_matrix"],
    }
    print_evaluation_report(hybrid_full_results)

    compare_models([cf_full_results, hybrid_full_results])

    all_results = {
        "collaborative": {
            "rmse": float(cf_full_results["rmse"]),
            "mae": float(cf_full_results["mae"]),
            "precision": float(cf_full_results["precision"]),
            "recall": float(cf_full_results["recall"]),
            "f1": float(cf_full_results["f1"]),
            "accuracy": float(cf_full_results["accuracy"]),
        },
        "hybrid": {
            "alpha": alpha,
            "precision": float(hybrid_results["precision"]),
            "recall": float(hybrid_results["recall"]),
            "f1": float(hybrid_results["f1"]),
            "accuracy": float(hybrid_results["accuracy"]),
            "tp": int(hybrid_results.get("tp", 0)),
            "fp": int(hybrid_results.get("fp", 0)),
            "fn": int(hybrid_results.get("fn", 0)),
            "tn": int(hybrid_results.get("tn", 0)),
            "confusion_matrix": hybrid_results["confusion_matrix"].tolist(),
        },
    }

    with open(os.path.join(output_dir, "evaluation_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Evaluation results saved to {os.path.join(output_dir, 'evaluation_results.json')}")

    return movies, ratings, users, cb_model, cf_model, hybrid, all_results


if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(__file__)
    DATA_DIR = os.path.join(SCRIPT_DIR, "..", "..", "ml-100k", "ml-100k")
    OUTPUT_DIR = SCRIPT_DIR

    train_all(DATA_DIR, OUTPUT_DIR, alpha=0.6)
