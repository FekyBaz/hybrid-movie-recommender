"""
Data Ingestion and Preprocessing Module
Loads MovieLens 100K dataset: user ratings, movie details (genres), and user information.
Handles missing values and ensures data consistency.
"""

import os
import pandas as pd
import numpy as np


def load_ratings(data_dir):
    """Load user ratings from u.data file."""
    ratings_path = os.path.join(data_dir, "u.data")
    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        header=None,
        names=["userId", "movieId", "rating", "timestamp"],
        encoding="latin-1",
    )
    print(f"Loaded ratings: {ratings.shape[0]} rows, {ratings['userId'].nunique()} users, {ratings['movieId'].nunique()} movies")
    return ratings


def load_movies(data_dir):
    """Load movie details from u.item file."""
    movies_path = os.path.join(data_dir, "u.item")
    genre_path = os.path.join(data_dir, "u.genre")

    genres_df = pd.read_csv(genre_path, sep="|", header=None, names=["genre", "genre_id"])
    genre_names = genres_df["genre"].tolist()

    columns = ["movieId", "title", "release_date", "video_release_date", "imdb_url"] + genre_names
    movies = pd.read_csv(
        movies_path,
        sep="|",
        header=None,
        names=columns,
        encoding="latin-1",
    )

    movies["genres"] = movies[genre_names].apply(
        lambda row: "|".join([g for g in genre_names if row[g] == 1]), axis=1
    )
    movies = movies.drop(columns=genre_names)

    movies["title"] = movies["title"].fillna("Unknown")
    movies["genres"] = movies["genres"].replace("", "Unknown")
    movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")

    print(f"Loaded movies: {movies.shape[0]} movies")
    return movies


def load_users(data_dir):
    """Load user information from u.user file."""
    users_path = os.path.join(data_dir, "u.user")
    users = pd.read_csv(
        users_path,
        sep="|",
        header=None,
        names=["userId", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )

    users["age"] = pd.to_numeric(users["age"], errors="coerce")
    users["age"] = users["age"].fillna(users["age"].median())
    users["gender"] = users["gender"].fillna("U")
    users["occupation"] = users["occupation"].fillna("unknown")
    users["zip_code"] = users["zip_code"].fillna("00000")

    print(f"Loaded users: {users.shape[0]} users")
    return users


def preprocess_ratings(ratings):
    """Clean and preprocess ratings data."""
    ratings = ratings.drop_duplicates(subset=["userId", "movieId"])
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings["rating"] = ratings["rating"].clip(0.5, 5.0)
    print(f"Ratings after preprocessing: {ratings.shape[0]} rows")
    return ratings


def create_movie_genres_str(movies):
    """Create a string representation of genres for TF-IDF vectorization."""
    movies = movies.copy()
    movies["genres_str"] = movies["genres"].str.replace("|", " ", regex=False)
    movies["genres_str"] = movies["genres_str"].fillna("")
    return movies


def save_processed_data(movies, ratings, users, output_dir):
    """Save processed data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    movies.to_csv(os.path.join(output_dir, "movies.csv"), index=False)
    ratings.to_csv(os.path.join(output_dir, "ratings.csv"), index=False)
    users.to_csv(os.path.join(output_dir, "users.csv"), index=False)
    print(f"Processed data saved to {output_dir}")


def load_and_preprocess(data_dir, output_dir=None):
    """Main pipeline: load all data, preprocess, and optionally save."""
    print("=" * 50)
    print("Data Ingestion and Preprocessing")
    print("=" * 50)

    ratings = load_ratings(data_dir)
    movies = load_movies(data_dir)
    users = load_users(data_dir)

    ratings = preprocess_ratings(ratings)
    movies = create_movie_genres_str(movies)

    if output_dir:
        save_processed_data(movies, ratings, users, output_dir)

    return movies, ratings, users


if __name__ == "__main__":
    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "ml-100k", "ml-100k")
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__))
    movies, ratings, users = load_and_preprocess(DATA_DIR, OUTPUT_DIR)
