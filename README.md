# 🎬 Movie Recommendation System using SVD, K-Means & Hybrid Collaborative Filtering

A scalable and robust **hybrid recommender system** that addresses sparsity, noise, and popularity bias in movie ratings by combining **genre-level aggregation**, **SVD-based representation learning**, **K-Means clustering**, and **IDF-weighted collaborative filtering**, with **multi-objective evaluation** and **diversified recommendations**.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Motivation](#motivation)
- [Dataset](#dataset)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Methodology](#methodology)
  - Genre Aggregation
  - Singular Value Decomposition (SVD)
  - Latent Factors
  - Clustering with K-Means
  - Hybrid Collaborative Filtering
- [Evaluation Strategy](#evaluation-strategy)
- [Novel Contributions](#novel-contributions)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [How to Run](#how-to-run)
- [Future Work](#future-work)

---

## 📖 Overview

Traditional collaborative filtering systems struggle with **extreme sparsity**, **high variance**, and **popularity bias** in user–movie rating matrices.  
This project proposes a **hybrid recommendation pipeline** that first stabilizes user preferences using **genre-level aggregation**, learns **latent taste representations** via **SVD**, clusters users in latent space, and performs **IDF-weighted neighbourhood-based collaborative filtering** within clusters.

---

## ❓ Motivation

Key challenges addressed:
- Sparse and noisy user–movie ratings
- Unreliable similarity due to low overlap
- Popularity bias dominating recommendations
- Poor generalization from single-metric evaluation

Goal:
> Build a recommender that is **accurate, stable, scalable, and capable of balancing relevance with novelty**.

---

## 📂 Dataset

- MovieLens-style dataset
- Explicit user ratings
- Movies mapped to genres
- Preprocessing includes:
  - Movie ID remapping
  - Genre extraction
  - User–genre matrix construction

---

## 🔍 Exploratory Data Analysis (EDA)

### Key Observations:
- **User–Movie Matrix**: Extremely sparse (>95% missing)
- **User–Genre Matrix**: Dense and stable
- **Box Plots**:
  - Movie ratings → high variance, many outliers
  - Genre ratings → narrow IQR, consistent medians
- **Popularity Plots**:
  - Movies with few ratings show extreme averages
  - Variance decreases as number of ratings increases

### Conclusion:
> Genre-level aggregation significantly reduces variance and noise while preserving user taste structure.

---

## 🧠 Methodology

### 1️⃣ Genre Aggregation
Ratings are aggregated into a **user–genre matrix**, where each entry represents the average rating given by a user to a genre.

Benefits:
- Dense representation
- Reduced sparsity
- Statistically reliable features

---

### 2️⃣ Singular Value Decomposition (SVD)

We apply **SVD on the user–genre matrix**:

\[
A = U \Sigma V^T
\]

- Implemented **from scratch** using:
  - QR decomposition
  - Eigenvalue decomposition of \(A^T A\)
- Reduced SVD is used to retain only top singular values

Benefits:
- Removes noise
- Decorrelates features
- Produces compact user embeddings

---

### 3️⃣ Latent Factors

Latent factors are **hidden taste dimensions** learned from data:
- Weighted combinations of genres
- Represent preferences such as intensity, emotional depth, humor, etc.
- Each user is embedded in a low-dimensional latent space

---

### 4️⃣ Clustering with K-Means

- K-Means applied on **user embeddings (UΣ)**
- Groups users with similar latent preferences
- Improves neighbourhood overlap and similarity stability

---

### 5️⃣ Hybrid Collaborative Filtering

- Neighbourhood-based CF performed **within clusters**
- Similarity computed using **IDF-weighted Pearson correlation**

#### IDF-Weighted Pearson:
- Pearson captures similarity in rating patterns
- IDF downweights popular movies and emphasizes rare, informative ones

\[
\text{IDF}_i = \log\left(\frac{N}{df_i}\right)
\]

This reduces popularity bias and false similarity.

---

## 📊 Evaluation Strategy

### Train–Test Split
- Ratings split into training and test sets
- Predictions evaluated on unseen data

### Composite Evaluation Metric
Instead of relying on a single metric, we use a **weighted composite score** combining:
- MAE
- RMSE
- MAPE
- SMAPE
- MSLE

This ensures robust, balanced model selection across multiple error dimensions.

---

## ✨ Novel Contributions

1. **Genre-level aggregation** to stabilize sparse ratings
2. **From-scratch SVD implementation** for full control over rank and noise
3. **IDF-weighted Pearson similarity** to reduce popularity bias
4. **Composite multi-metric evaluation** for hyperparameter tuning
5. **Genre-balanced diversification** to improve novelty without sacrificing relevance
6. **End-to-end hybrid system design**, not isolated algorithms

---

## 📈 Results

- Improved prediction accuracy over plain CF
- More stable similarity scores
- Better generalization on test data
- Increased recommendation diversity

---

## 🛠 Tech Stack

- **Python**
- **NumPy**
- **Pandas**
- **Scikit-learn**
- **Matplotlib / Seaborn**
- Custom implementations of:
  - QR Decomposition
  - Eigen Solver
  - SVD
  - K-Means

---

## ▶️ How to Run

```bash
# Clone the repository
git clone https://github.com/your-username/movie-recommendation-svd.git
cd movie-recommendation-svd

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
EDA.ipynb
SVD_KMEANS_FINAL.ipynb
NeighbourHoodCF.ipynb
