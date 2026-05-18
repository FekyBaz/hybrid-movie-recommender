"""
Evaluation Report Generator
Generates a detailed evaluation report after model training.
Outputs a markdown report and saves visualizations.
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from train import train_all


def generate_report(results, output_dir):
    """Generate a markdown evaluation report."""

    cf = results["collaborative"]
    hyb = results["hybrid"]

    report = f"""# Hybrid Movie Recommendation System - Evaluation Report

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
- **Library**: Surprise
- **Parameters**: n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02
- **Approach**: Matrix factorization on user-item rating matrix to predict unseen ratings

### 2.3 Hybrid Model
- **Technique**: Weighted Averaging
- **Weight (α)**: {hyb['alpha']} (collaborative filtering weight)
- **Approach**: Normalizes scores from both models and combines: `final = α * collab + (1-α) * content`

## 3. Evaluation Metrics

### 3.1 Collaborative Filtering (SVD)

| Metric | Value |
|--------|-------|
| RMSE | {cf['rmse']:.4f} |
| MAE | {cf['mae']:.4f} |
| Precision | {cf['precision']:.4f} |
| Recall | {cf['recall']:.4f} |
| F1-Score | {cf['f1']:.4f} |
| Accuracy | {cf['accuracy']:.4f} |

### 3.2 Hybrid Model (Weighted Averaging, α={hyb['alpha']})

| Metric | Value |
|--------|-------|
| Precision | {hyb['precision']:.4f} |
| Recall | {hyb['recall']:.4f} |
| F1-Score | {hyb['f1']:.4f} |
| Accuracy | {hyb['accuracy']:.4f} |

## 4. Analysis

### RMSE & MAE
- The SVD model achieves an RMSE of **{cf['rmse']:.4f}** and MAE of **{cf['mae']:.4f}** on the test set.
- Lower values indicate better rating prediction accuracy.

### Precision, Recall, F1-Score
- **Precision ({cf['precision']:.4f})**: Of all movies predicted as "liked", {cf['precision']*100:.1f}% were actually liked.
- **Recall ({cf['recall']:.4f})**: Of all actually liked movies, {cf['recall']*100:.1f}% were correctly predicted.
- **F1-Score ({cf['f1']:.4f})**: Harmonic mean of precision and recall, providing a balanced measure.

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
"""

    report_path = os.path.join(output_dir, "EVALUATION_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Report saved to {report_path}")
    return report_path


if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(__file__)
    DATA_DIR = os.path.join(SCRIPT_DIR, "..", "ml-100k", "ml-100k")
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "src")

    _, _, _, _, _, _, results = train_all(DATA_DIR, OUTPUT_DIR, alpha=0.6)
    generate_report(results, OUTPUT_DIR)
