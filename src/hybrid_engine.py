"""
Hybrid Recommendation Engine
Combines outputs of content-based and collaborative filtering models.
Uses weighted averaging to integrate recommendations.
Weights are adjustable and can be optimized based on validation performance.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class HybridRecommender:
    """Hybrid recommender combining content-based and collaborative filtering."""

    def __init__(self, content_model, collaborative_model, alpha=0.6):
        """
        Args:
            content_model: ContentBasedRecommender instance
            collaborative_model: CollaborativeFilteringRecommender instance
            alpha: Weight for collaborative filtering (1-alpha for content-based)
        """
        self.content_model = content_model
        self.collaborative_model = collaborative_model
        self.alpha = alpha
        self.scaler = MinMaxScaler()

    def set_alpha(self, alpha):
        """Update the hybrid weight. Alpha is the weight for collaborative filtering."""
        self.alpha = max(0.0, min(1.0, alpha))

    def recommend(self, user_id, reference_movie_id, movies_df, ratings_df, top_n=10):
        """
        Generate hybrid recommendations for a user based on a reference movie.

        Args:
            user_id: The user ID
            reference_movie_id: Movie ID to base content similarity on
            movies_df: DataFrame of all movies
            ratings_df: DataFrame of all ratings
            top_n: Number of recommendations to return

        Returns:
            DataFrame with top-N hybrid recommendations
        """
        user_rated = ratings_df[ratings_df["userId"] == user_id]["movieId"].values
        candidate_movies = movies_df[~movies_df["movieId"].isin(user_rated)].copy()

        if len(candidate_movies) == 0:
            return pd.DataFrame()

        content_scores = self.content_model.get_scores_for_movies(
            candidate_movies["movieId"].values, reference_movie_id
        )

        collab_scores = np.array([
            self.collaborative_model.predict_rating(user_id, mid)
            for mid in candidate_movies["movieId"].values
        ])

        content_norm = self._normalize(content_scores)
        collab_norm = self._normalize(collab_scores)

        final_scores = self.alpha * collab_norm + (1 - self.alpha) * content_norm

        candidate_movies["content_score"] = content_norm
        candidate_movies["collab_score"] = collab_norm
        candidate_movies["final_score"] = final_scores

        return candidate_movies.sort_values("final_score", ascending=False).head(top_n)

    def recommend_by_title(self, user_id, movie_title, movies_df, ratings_df, top_n=10):
        """Generate hybrid recommendations using a movie title instead of ID."""
        movie_row = movies_df[movies_df["title"] == movie_title]
        if movie_row.empty:
            return pd.DataFrame()
        movie_id = movie_row.iloc[0]["movieId"]
        return self.recommend(user_id, movie_id, movies_df, ratings_df, top_n)

    def evaluate_hybrid(self, y_true, y_pred, threshold=3.5):
        """
        Evaluate hybrid model using classification metrics.
        Converts rating predictions to binary (like/dislike).

        Args:
            y_true: Array of actual ratings
            y_pred: Array of predicted ratings
            threshold: Rating threshold for positive classification

        Returns:
            Dictionary with precision, recall, f1, confusion matrix
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        y_true_bin = (y_true >= threshold).astype(int)
        y_pred_bin = (y_pred >= threshold).astype(int)

        tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
        fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
        fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
        tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        accuracy_score = (tp + tn) / (tp + tn + fp + fn + 1e-8)

        cm = np.array([[tn, fp], [fn, tp]])

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy_score,
            "confusion_matrix": cm,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    @staticmethod
    def _normalize(scores):
        """Min-max normalize scores to [0, 1] range."""
        scores = np.array(scores, dtype=float)
        min_val, max_val = scores.min(), scores.max()
        if max_val - min_val == 0:
            return np.zeros_like(scores)
        return (scores - min_val) / (max_val - min_val)
