"""
Hybrid Movie Recommendation System - Streamlit Application
Interactive UI for receiving movie recommendations based on user preferences.
Displays evaluation metrics: RMSE, MAE, Precision, Recall, F1-Score.
"""

import os
import sys
import json
import pickle

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeFilteringRecommender
from hybrid_engine import HybridRecommender

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = BASE_DIR
DATA_DIR = os.path.join(BASE_DIR, "..", "ml-100k", "ml-100k")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_movies():
    return pd.read_csv(os.path.join(MODEL_DIR, "movies.csv"))

@st.cache_data
def load_ratings():
    return pd.read_csv(os.path.join(MODEL_DIR, "ratings.csv"))

@st.cache_data
def load_users():
    return pd.read_csv(os.path.join(MODEL_DIR, "users.csv"))

@st.cache_data
def load_eval_results():
    path = os.path.join(MODEL_DIR, "evaluation_results.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_content_model():
    path = os.path.join(MODEL_DIR, "content_model.pkl")
    return ContentBasedRecommender.load(path)

@st.cache_resource
def load_collaborative_model():
    path = os.path.join(MODEL_DIR, "svd_model.pkl")
    return CollaborativeFilteringRecommender.load(path)

# =========================
# INIT
# =========================
movies = load_movies()
ratings = load_ratings()
users = load_users()
eval_results = load_eval_results()

try:
    cb_model = load_content_model()
    cf_model = load_collaborative_model()
    models_loaded = True
except Exception as e:
    st.error(f"Models not found. Please run `python src/train.py` first. Error: {e}")
    models_loaded = False

# =========================
# SIDEBAR
# =========================
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Recommendations", "Evaluation Metrics", "About"])

# =========================
# RECOMMENDATIONS PAGE
# =========================
if page == "Recommendations":
    st.title("🎬 Hybrid Movie Recommendation System")
    st.caption("Combining Content-Based Filtering (TF-IDF + Cosine Similarity) and Collaborative Filtering (SVD)")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("User Preferences")

        user_id = st.number_input("User ID", min_value=1, max_value=int(users["userId"].max()), value=1)

        user_info = users[users["userId"] == user_id]
        if not user_info.empty:
            u = user_info.iloc[0]
            st.info(f"Age: {int(u['age'])} | Gender: {u['gender']} | Occupation: {u['occupation']}")

        movie_title = st.selectbox(
            "Select a movie you like:",
            sorted(movies["title"].unique()),
        )

        alpha = st.slider(
            "Collaborative Filtering Weight (α)",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help="Higher = more weight to collaborative filtering. Lower = more weight to content-based.",
        )

        top_n = st.slider("Number of Recommendations", min_value=5, max_value=30, value=10)

        recommend_btn = st.button("Get Recommendations", type="primary", use_container_width=True)

    with col2:
        if models_loaded and recommend_btn:
            hybrid = HybridRecommender(cb_model, cf_model, alpha=alpha)
            results = hybrid.recommend_by_title(user_id, movie_title, movies, ratings, top_n=top_n)

            if results.empty:
                st.warning("No recommendations found. Try a different movie or user.")
            else:
                st.subheader(f"Top {top_n} Recommendations")

                display_df = results[["title", "genres", "final_score", "collab_score", "content_score"]].copy()
                display_df.columns = ["Title", "Genres", "Hybrid Score", "Collaborative Score", "Content Score"]
                display_df = display_df.reset_index(drop=True)
                display_df.index += 1

                st.dataframe(display_df, use_container_width=True)

                st.subheader("Score Distribution")
                fig, ax = plt.subplots(figsize=(8, 4))
                x = np.arange(len(display_df))
                width = 0.25
                ax.bar(x - width, display_df["Content Score"], width, label="Content-Based", color="#4CAF50")
                ax.bar(x, display_df["Collaborative Score"], width, label="Collaborative", color="#2196F3")
                ax.bar(x + width, display_df["Hybrid Score"], width, label="Hybrid", color="#FF9800")
                ax.set_xticks(x)
                ax.set_xticklabels([f"{i+1}" for i in range(len(display_df))])
                ax.set_ylabel("Score")
                ax.set_xlabel("Recommendation Rank")
                ax.legend()
                ax.set_ylim(0, 1)
                st.pyplot(fig)

# =========================
# EVALUATION METRICS PAGE
# =========================
elif page == "Evaluation Metrics":
    st.title("📊 Model Evaluation")

    if eval_results:
        st.subheader("Train/Test Split: 80/20")

        st.subheader("Collaborative Filtering (SVD)")
        col1, col2, col3, col4, col5 = st.columns(5)
        cf = eval_results.get("collaborative", {})
        col1.metric("RMSE", f"{cf.get('rmse', 'N/A'):.4f}" if isinstance(cf.get('rmse'), (int, float)) else "N/A")
        col2.metric("MAE", f"{cf.get('mae', 'N/A'):.4f}" if isinstance(cf.get('mae'), (int, float)) else "N/A")
        col3.metric("Precision", f"{cf.get('precision', 'N/A'):.4f}" if isinstance(cf.get('precision'), (int, float)) else "N/A")
        col4.metric("Recall", f"{cf.get('recall', 'N/A'):.4f}" if isinstance(cf.get('recall'), (int, float)) else "N/A")
        col5.metric("F1-Score", f"{cf.get('f1', 'N/A'):.4f}" if isinstance(cf.get('f1'), (int, float)) else "N/A")

        st.divider()

        st.subheader("Hybrid Model (Weighted Averaging)")
        hyb = eval_results.get("hybrid", {})
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Alpha (CF Weight)", f"{hyb.get('alpha', 'N/A'):.2f}" if isinstance(hyb.get('alpha'), (int, float)) else "N/A")
        col2.metric("Precision", f"{hyb.get('precision', 'N/A'):.4f}" if isinstance(hyb.get('precision'), (int, float)) else "N/A")
        col3.metric("Recall", f"{hyb.get('recall', 'N/A'):.4f}" if isinstance(hyb.get('recall'), (int, float)) else "N/A")
        col4.metric("F1-Score", f"{hyb.get('f1', 'N/A'):.4f}" if isinstance(hyb.get('f1'), (int, float)) else "N/A")

        st.divider()

        st.subheader("Comparison")
        comparison_data = {
            "Metric": ["RMSE", "MAE", "Precision", "Recall", "F1-Score"],
            "Collaborative (SVD)": [
                cf.get("rmse", "-"),
                cf.get("mae", "-"),
                cf.get("precision", "-"),
                cf.get("recall", "-"),
                cf.get("f1", "-"),
            ],
            "Hybrid": [
                "N/A",
                "N/A",
                hyb.get("precision", "-"),
                hyb.get("recall", "-"),
                hyb.get("f1", "-"),
            ],
        }
        st.table(pd.DataFrame(comparison_data))

        st.divider()

        st.subheader("Confusion Matrix (Hybrid)")
        cm = np.array([[hyb.get("tn", 0), hyb.get("fp", 0)], [hyb.get("fn", 0), hyb.get("tp", 0)]])
        if "confusion_matrix" in hyb:
            cm = np.array(hyb["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        labels = ["Dislike (0)", "Like (1)"]
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for i in range(2):
            for j in range(2):
                val = cm[i, j] if isinstance(cm[i, j], (int, np.integer)) else int(cm[i, j])
                ax.text(j, i, val, ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

        st.pyplot(fig)

    else:
        st.warning("No evaluation results found. Please run `python src/train.py` to generate metrics.")

# =========================
# ABOUT PAGE
# =========================
else:
    st.title("About This Project")

    st.markdown("""
### Hybrid Movie Recommendation System

This project implements a **hybrid recommendation system** that combines two approaches:

#### 1. Content-Based Filtering
- Uses **TF-IDF vectorization** on movie genres to represent each movie as a feature vector
- Computes **cosine similarity** between movies to find similar items
- Recommends movies similar to ones the user has liked

#### 2. Collaborative Filtering
- Uses **Singular Value Decomposition (SVD)** matrix factorization
- Trained on user-item rating matrix using scipy.sparse SVD
- Predicts ratings for unseen movies based on similar users' behavior

#### 3. Hybrid Approach
- Combines both models using **weighted averaging**
- Adjustable weight parameter (α) to balance between the two approaches
- α = 1.0 → pure collaborative filtering
- α = 0.0 → pure content-based filtering

### Dataset
- **MovieLens 100K**: 100,000 ratings from 943 users on 1,682 movies
- Includes user demographics (age, gender, occupation) and movie metadata (genres)

### Evaluation Metrics
- **RMSE** (Root Mean Square Error)
- **MAE** (Mean Absolute Error)
- **Precision, Recall, F1-Score**
- **Confusion Matrix**

### How to Use
1. Navigate to **Recommendations** to get personalized movie suggestions
2. Adjust the **Collaborative Filtering Weight** slider to tune the hybrid balance
3. Visit **Evaluation Metrics** to see model performance
    """)
