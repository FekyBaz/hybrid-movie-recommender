# Hybrid Movie Recommendation System - Evaluation Report

## 1. Dataset

- **Dataset**: MovieLens 100K
- **Ratings**: 100,000 ratings
- **Users**: 943 users
- **Movies**: 1,682 movies
- **Train/Test Split**: 80/20

## 2. Models Implemented

### 2.1 Content-Based Filtering
- **Technique**: TF-IDF vectorization on movie genres + Cosine Similarity
- **Features**: Genre-based feature vectors for each movie
- **Approach**: Recommends movies similar to user's liked movies based on genre overlap

### 2.2 Collaborative Filtering
- **Technique**: Singular Value Decomposition (SVD)
- **Library**: scipy.sparse SVD
- **Parameters**: n_factors=50
- **Approach**: Matrix factorization on user-item rating matrix to predict unseen ratings

### 2.3 Hybrid Model
- **Technique**: Weighted Averaging
- **Weight (α)**: 0.6 (collaborative filtering weight)
- **Approach**: Normalizes scores from both models and combines: `final = α * collab + (1-α) * content`

## 3. Evaluation Metrics

### 3.1 Collaborative Filtering (SVD)

| Metric | Value |
|--------|-------|
| RMSE | 1.4079 |
| MAE | 1.1058 |
| Precision | 0.5518 |
| Recall | 0.9277 |
| F1-Score | 0.6920 |
| Accuracy | 0.5462 |

### 3.2 Hybrid Model (Weighted Averaging, α=0.6)

| Metric | Value |
|--------|-------|
| Precision | 0.5518 |
| Recall | 0.9277 |
| F1-Score | 0.6920 |
| Accuracy | 0.5462 |

## 4. Analysis

### RMSE & MAE
- The SVD model achieves an RMSE of **1.4079** and MAE of **1.1058** on the test set.
- Lower values indicate better rating prediction accuracy.

### Precision, Recall, F1-Score
- **Precision (0.5518)**: Of all movies predicted as "liked", 55.2% were actually liked.
- **Recall (0.9277)**: Of all actually liked movies, 92.8% were correctly predicted.
- **F1-Score (0.6920)**: Harmonic mean of precision and recall, providing a balanced measure.

### Hybrid vs Collaborative
- The hybrid model combines content-based genre similarity with collaborative user patterns.
- By adjusting α, the system can be tuned to favor either approach based on use case.
- The hybrid approach mitigates the cold-start problem of collaborative filtering and the limited scope of content-based filtering.

## 5. Conclusion

The hybrid recommendation system successfully integrates:
1. **Content-based filtering** for genre-aware recommendations
2. **Collaborative filtering** for user behavior pattern recognition
3. **Weighted averaging** for flexible score combination

The system provides an interactive Streamlit interface where users can adjust the hybrid weight parameter to balance between the two approaches.

## 6. How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Train models and generate evaluation
python src/train.py

# Launch the Streamlit application
streamlit run src/streamlit_app.py
```
