# 🛍️ Customer Segmentation using KMeans Clustering

## 📌 Overview

This project applies Machine Learning techniques to segment customers based on their income and spending behavior. The goal is to identify different types of customers to support better marketing and business decisions.

---

## 🧠 Problem Statement

Businesses want to understand their customers better in order to:
- Target marketing campaigns
- Improve customer satisfaction
- Increase revenue

This project answers:

> Can we group customers into meaningful segments based on their behavior?

---

## 📊 Dataset

The dataset contains customer information such as:

- Gender
- Age
- Annual Income (k$)
- Spending Score (1–100)

---

## ⚙️ Feature Engineering

New features were created to improve clustering quality:

- **Spending_Income_Ratio**
  - Measures spending efficiency relative to income

- **Wealth Efficiency**
  - Income - Spending Score

- **Customer Class (Rule-based labels)**
  - High Value
  - High Spender
  - Rich Saver
  - Low Value

---

## 🧪 Models Used

This project uses **unsupervised learning**:

- K-Means Clustering

---

## 📏 Evaluation Metrics

The model was evaluated using:

- Silhouette Score
- Visual cluster separation using PCA

---

## 📉 Results

### 🔹 Best Model Configuration

- K-Means with **8 clusters**
- StandardScaler normalization
- PCA for visualization

### 🔹 Performance

- Train Silhouette Score: **0.3353**
- Validation Silhouette Score: **0.3958**

---

## 🧠 Key Insights

- Customers can be grouped into clear behavioral segments
- Spending behavior is more important than income alone
- 8 clusters provided the best separation of customer groups
- PCA visualization shows clear cluster separation
- Some customers are high income but low spenders (important for marketing)

---

## 📊 Visualization

### 🔹 PCA 2D
![PCA](images/clusters.png)

The project includes:

- Elbow Method (WCSS)
- PCA 2D Cluster Visualization
- Cluster distribution analysis

---

## ⚠️ Limitations

- K-Means assumes spherical clusters
- Results depend on feature scaling
- Some overlap exists between clusters
- Dataset is relatively small

---

## 🚀 Future Work

- Try DBSCAN or Hierarchical Clustering
- Build a dashboard (Streamlit)
- Add customer recommendation system
- Deploy model as web app
- Perform deeper business segmentation analysis

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Joblib

---

## 💾 Model Saving

The trained model is saved using:

- kmeans.pkl
- scaler.pkl
- pca.pkl

---

## ▶️ How to Run

### 1. Train model
```bash
python Customer.py

## 📬 Author

Developed by yanal 👨‍💻