---
title: Hybrid Movie Recommendation System
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8501
tags:
- streamlit
- machine-learning
- recommendation-system
pinned: false
short_description: Hybrid movie recommendation system combining content-based and collaborative filtering
---

# Hybrid Movie Recommendation System

A hybrid recommendation system that combines **Content-Based Filtering** (TF-IDF + Cosine Similarity) and **Collaborative Filtering** (SVD Matrix Factorization) to suggest movies tailored to individual user preferences.

## Features

- **Content-Based Filtering**: TF-IDF vectorization on movie genres with cosine similarity
- **Collaborative Filtering**: SVD matrix factorization using scipy.sparse
- **Hybrid Engine**: Weighted averaging of both model outputs with adjustable α parameter
- **Interactive UI**: Streamlit application for personalized recommendations
- **Comprehensive Evaluation**: RMSE, MAE, Precision, Recall, F1-Score, Confusion Matrix

## Dataset

- **MovieLens 100K**: 100,000 ratings from 943 users on 1,682 movies
- Includes user demographics (age, gender, occupation) and movie metadata (genres)

## Project Structure

```
final_project/
├── src/
│   ├── data_processing.py        # Data ingestion and preprocessing
│   ├── content_based.py          # TF-IDF + cosine similarity module
│   ├── collaborative_filtering.py # SVD matrix factorization module
│   ├── hybrid_engine.py          # Weighted averaging hybrid engine
│   ├── evaluation.py             # RMSE, MAE, Precision, Recall, F1 metrics
│   ├── train.py                  # Main training pipeline
│   ├── streamlit_app.py          # Interactive Streamlit UI
│   ├── movies.csv                # Processed movie data
│   ├── ratings.csv               # Processed ratings data
│   ├── users.csv                 # Processed user data
│   ├── content_model.pkl         # Trained content-based model
│   └── svd_model.pkl             # Trained SVD model
├── ml-100k/                      # MovieLens 100K dataset
├── requirements.txt
├── Dockerfile
├── generate_report.py            # Evaluation report generator
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

The MovieLens 100K dataset is available at: https://files.grouplens.org/datasets/movielens/ml-100k.zip

Extract it into the `ml-100k/` directory.

### 3. Train Models

```bash
python src/train.py
```

This will:
- Load and preprocess the MovieLens 100K dataset
- Train the content-based filtering model (TF-IDF + cosine similarity)
- Train the collaborative filtering model (SVD with 80/20 split)
- Evaluate both models with RMSE, MAE, Precision, Recall, F1-Score
- Save trained models and evaluation results

### 4. Generate Evaluation Report

```bash
python generate_report.py
```

### 5. Launch the Application

```bash
streamlit run src/streamlit_app.py
```

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Square Error - measures rating prediction accuracy |
| **MAE** | Mean Absolute Error - average absolute prediction error |
| **Precision** | Fraction of recommended movies that are relevant |
| **Recall** | Fraction of relevant movies that are recommended |
| **F1-Score** | Harmonic mean of precision and recall |

## Hybrid Weight (α)

The α parameter controls the balance between the two approaches:
- **α = 1.0**: Pure collaborative filtering
- **α = 0.0**: Pure content-based filtering
- **α = 0.6**: Default (60% collaborative, 40% content-based)

## Deployment

Build and run with Docker:

```bash
docker build -t movie-recommender .
docker run -p 8501:8501 movie-recommender
```
