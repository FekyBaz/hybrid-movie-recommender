"""
Collaborative Filtering Module
Implements collaborative filtering using Singular Value Decomposition (SVD).
Predicts user ratings for unseen movies based on user-item interaction patterns.
Uses 80/20 train/test split for evaluation.
"""

import os
import pickle
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split


class CollaborativeFilteringRecommender:
    """Collaborative filtering recommender using SVD matrix factorization."""

    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.user_ids = None
        self.movie_ids = None
        self.user_index = None
        self.movie_index = None
        self.global_mean = None
        self.user_bias = None
        self.movie_bias = None
        self.U = None
        self.sigma = None
        self.Vt = None
        self.predicted_ratings = None
        self.train_predictions = None
        self.test_predictions = None
        self.test_actual = None

    def prepare_data(self, ratings_df):
        """Create user-item matrix from ratings DataFrame."""
        self.user_ids = sorted(ratings_df["userId"].unique())
        self.movie_ids = sorted(ratings_df["movieId"].unique())
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_index = {mid: i for i, mid in enumerate(self.movie_ids)}

        rows = ratings_df["userId"].map(self.user_index)
        cols = ratings_df["movieId"].map(self.movie_index)
        values = ratings_df["rating"].values

        matrix = csr_matrix((values, (rows, cols)), shape=(len(self.user_ids), len(self.movie_ids)))
        return matrix

    def split_data(self, ratings_df, test_size=0.2, random_state=42):
        """Split ratings into training and testing sets (80/20 split)."""
        train_df, test_df = train_test_split(ratings_df, test_size=test_size, random_state=random_state)
        print(f"Training set: {len(train_df)} ratings")
        print(f"Test set: {len(test_df)} ratings")
        return train_df, test_df

    def train(self, ratings_df):
        """Train the SVD model on the training data."""
        train_df, test_df = self.split_data(ratings_df)

        self.global_mean = train_df["rating"].mean()

        train_matrix = self.prepare_data(train_df)

        U, sigma, Vt = svds(train_matrix.astype(float), k=self.n_factors)

        sigma = np.diag(sigma)

        self.U = U
        self.sigma = sigma
        self.Vt = Vt

        self.predicted_ratings = np.dot(np.dot(U, sigma), Vt) + self.global_mean

        self.user_bias = self.predicted_ratings.mean(axis=1) - self.global_mean
        self.movie_bias = self.predicted_ratings.mean(axis=0) - self.global_mean

        print(f"SVD model training complete. Factors: {self.n_factors}")
        return self

    def predict_rating(self, user_id, movie_id):
        """Predict a single user-movie rating."""
        if self.U is None:
            raise ValueError("Model must be trained before making predictions.")

        if user_id not in self.user_index or movie_id not in self.movie_index:
            return self.global_mean

        u_idx = self.user_index[user_id]
        m_idx = self.movie_index[movie_id]

        pred = self.predicted_ratings[u_idx, m_idx]
        return float(np.clip(pred, 0.5, 5.0))

    def evaluate(self, ratings_df=None):
        """Evaluate the model on test data and return metrics."""
        if self.U is None:
            raise ValueError("Model must be trained before evaluation.")

        if ratings_df is None:
            raise ValueError("ratings_df required for evaluation.")

        _, test_df = self.split_data(ratings_df)

        y_true = []
        y_pred = []

        for _, row in test_df.iterrows():
            actual = row["rating"]
            predicted = self.predict_rating(row["userId"], row["movieId"])
            y_true.append(actual)
            y_pred.append(predicted)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        errors = y_pred - y_true
        rmse = np.sqrt(np.mean(errors ** 2))
        mae = np.mean(np.abs(errors))

        self.test_predictions = y_pred
        self.test_actual = y_true

        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")

        return {
            "rmse": rmse,
            "mae": mae,
            "y_true": y_true,
            "y_pred": y_pred,
        }

    def get_user_predictions(self, user_id, movies_df, rated_movie_ids, top_n=10):
        """Get top-N movie predictions for a user who hasn't rated them."""
        if self.U is None:
            raise ValueError("Model must be trained before making predictions.")

        if user_id not in self.user_index:
            return pd.DataFrame()

        u_idx = self.user_index[user_id]
        unrated = movies_df[~movies_df["movieId"].isin(rated_movie_ids)]

        preds = []
        for _, row in unrated.iterrows():
            mid = row["movieId"]
            if mid in self.movie_index:
                m_idx = self.movie_index[mid]
                est = float(np.clip(self.predicted_ratings[u_idx, m_idx], 0.5, 5.0))
                preds.append({"movieId": mid, "title": row["title"], "predicted_rating": est})

        preds_df = pd.DataFrame(preds)
        if preds_df.empty:
            return preds_df
        return preds_df.sort_values("predicted_rating", ascending=False).head(top_n)

    def save(self, filepath):
        """Save the trained model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump({
                "n_factors": self.n_factors,
                "user_ids": self.user_ids,
                "movie_ids": self.movie_ids,
                "user_index": self.user_index,
                "movie_index": self.movie_index,
                "global_mean": self.global_mean,
                "U": self.U,
                "sigma": self.sigma,
                "Vt": self.Vt,
                "predicted_ratings": self.predicted_ratings,
            }, f)
        print(f"Collaborative filtering model saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load a trained model from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        model = cls(n_factors=data["n_factors"])
        model.user_ids = data["user_ids"]
        model.movie_ids = data["movie_ids"]
        model.user_index = data["user_index"]
        model.movie_index = data["movie_index"]
        model.global_mean = data["global_mean"]
        model.U = data["U"]
        model.sigma = data["sigma"]
        model.Vt = data["Vt"]
        model.predicted_ratings = data["predicted_ratings"]
        model.user_bias = model.predicted_ratings.mean(axis=1) - model.global_mean
        model.movie_bias = model.predicted_ratings.mean(axis=0) - model.global_mean
        return model


if __name__ == "__main__":
    from data_processing import load_and_preprocess

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "ml-100k", "ml-100k")
    _, ratings, _ = load_and_preprocess(DATA_DIR)

    cf = CollaborativeFilteringRecommender(n_factors=50)
    cf.train(ratings)
    metrics = cf.evaluate(ratings)

    cf.save(os.path.join(os.path.dirname(__file__), "svd_model.pkl"))
