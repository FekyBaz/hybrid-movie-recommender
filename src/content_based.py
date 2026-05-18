"""
Content-Based Filtering Module
Extracts features from movie metadata (genres, titles).
Computes similarity scores using TF-IDF and cosine similarity.
Generates recommendations based on item similarity.
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """Content-based movie recommender using TF-IDF + cosine similarity."""

    def __init__(self):
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = None
        self.movies = None

    def fit(self, movies_df):
        """Build TF-IDF matrix from movie genres."""
        self.movies = movies_df.copy()
        self.movies["genres_str"] = self.movies["genres"].str.replace("|", " ", regex=False)
        self.movies["genres_str"] = self.movies["genres_str"].fillna("")

        self.tfidf_matrix = self.tfidf.fit_transform(self.movies["genres_str"])
        print(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        return self

    def get_similar_movies(self, movie_id, top_n=10):
        """Get movies similar to the given movie_id based on genre similarity."""
        idx = self.movies[self.movies["movieId"] == movie_id].index
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]

        sim_scores = list(enumerate(cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]

        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]

        result = self.movies.iloc[movie_indices][["movieId", "title", "genres"]].copy()
        result["content_score"] = scores
        return result

    def get_scores_for_movies(self, movie_ids, reference_movie_id):
        """Get content similarity scores for a list of movie IDs relative to a reference movie."""
        idx = self.movies[self.movies["movieId"] == reference_movie_id].index
        if len(idx) == 0:
            return np.zeros(len(movie_ids))
        idx = idx[0]

        scores = []
        for mid in movie_ids:
            m_idx = self.movies[self.movies["movieId"] == mid].index
            if len(m_idx) == 0:
                scores.append(0.0)
            else:
                m_idx = m_idx[0]
                sim = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix[m_idx])[0][0]
                scores.append(sim)
        return np.array(scores)

    def get_all_similarities(self):
        """Return the full cosine similarity matrix."""
        return cosine_similarity(self.tfidf_matrix)

    def save(self, filepath):
        """Save the trained model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump({
                "tfidf": self.tfidf,
                "tfidf_matrix": self.tfidf_matrix,
                "movies": self.movies,
            }, f)
        print(f"Content-based model saved to {filepath}")

    @classmethod
    def load(cls, filepath):
        """Load a trained model from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.tfidf = data["tfidf"]
        model.tfidf_matrix = data["tfidf_matrix"]
        model.movies = data["movies"]
        return model


if __name__ == "__main__":
    from data_processing import load_and_preprocess

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "ml-100k", "ml-100k")
    movies, _, _ = load_and_preprocess(DATA_DIR)

    cb = ContentBasedRecommender()
    cb.fit(movies)

    similar = cb.get_similar_movies(1, top_n=5)
    print("\nMovies similar to Toy Story (1995):")
    print(similar)

    cb.save(os.path.join(os.path.dirname(__file__), "content_model.pkl"))
