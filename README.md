# 📊 ML Spectrum — From Classification to Clustering

**ML Spectrum** is a collection of practical Machine Learning projects exploring different approaches to learning from data.

The repository brings together three independent projects covering **Regression, Time Series Forecasting, Classification, and Unsupervised Learning**. Each project focuses on a different problem, applying data preprocessing, feature engineering, model development, evaluation, and result interpretation.

Rather than focusing on a single algorithm, this portfolio explores how different machine learning techniques can be applied to different types of problems — from forecasting cryptocurrency prices to discovering customer segments and predicting student academic outcomes.

---

## 📑 Table of Contents

- [Project Overview](#-project-overview)
- [Projects](#-projects)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Technologies & Tools](#-technologies--tools)
- [Skills Demonstrated](#-skills-demonstrated)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Limitations & Considerations](#-limitations--considerations)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Project Overview

The purpose of ML Spectrum is to develop practical experience with different Machine Learning methodologies and understand how to select, train, and evaluate models based on the problem being addressed.

The repository contains three projects:

| Project | Learning Approach | Problem Type |
|---|---|---|
| Crypto Price Prediction | Supervised Learning | Regression / Time Series |
| Customer Segmentation | Unsupervised Learning | Clustering |
| Student Success Prediction | Supervised Learning | Binary Classification |

Each project has its own dataset, experiments, implementation, and evaluation process.

## 📂 Projects

### 01. 📈 Crypto Price Prediction

<text color="secondary" weight="medium" size="xs">REGRESSION · TIME SERIES FORECASTING</text>

**Objective:** Predict future BTC/USDT prices using historical cryptocurrency market data.

This project investigates how historical price movements and engineered statistical features can help predict future prices across different forecasting horizons.

**Key Work:**
- Historical market data analysis.
- Lag-based feature engineering.
- Moving averages and rolling volatility.
- Time-based feature extraction.
- Comparison of multiple regression algorithms.
- Evaluation across 1-step, 5-step, and 15-step prediction horizons.

**Models Evaluated:**
- Linear Regression
- K-Nearest Neighbors Regressor
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Evaluation Metrics:** MAE, RMSE, and R².

**Key Finding:** Prediction performance decreases as the forecasting horizon increases. In the reported 15-step experiment, the model achieved an RMSE of approximately 19.8 compared with approximately 28 for the baseline.

[Explore Crypto Price Prediction →](./Crypto-Price-Prediction/)

---

### 02. 🛍️ Customer Segmentation

<text color="secondary" weight="medium" size="xs">UNSUPERVISED LEARNING · CLUSTERING</text>

**Objective:** Identify customer groups based on demographic information, income, and spending behavior.

This project applies K-Means clustering to discover customer segments and explore how different customer characteristics relate to spending patterns.

**Key Work:**
- Exploratory data analysis.
- Feature engineering using income and spending information.
- Feature scaling with StandardScaler.
- K-Means clustering.
- PCA for dimensionality reduction and visualization.
- Cluster evaluation using the Silhouette Score.

**Methodology:**
- K-Means with 8 clusters.
- StandardScaler normalization.
- PCA-based 2D visualization.

**Reported Results:**

| Evaluation | Silhouette Score |
|---|---:|
| Training | 0.3353 |
| Validation | 0.3958 |

**Key Finding:** The clustering experiments revealed different customer behavior patterns, including high-income customers with relatively low spending scores.

[Explore Customer Segmentation →](./Customer%20Segmentation/)

---

### 03. 🎓 Student Success Prediction

<text color="secondary" weight="medium" size="xs">SUPERVISED LEARNING · BINARY CLASSIFICATION</text>

**Objective:** Predict whether a student is likely to pass or fail based on academic and behavioral characteristics.

This project explores the relationship between student performance and factors such as study hours, attendance, motivation, stress, and assignment completion.

**Key Work:**
- Data preprocessing and exploratory analysis.
- Feature engineering.
- Binary target preparation.
- Comparison of classification algorithms.
- Evaluation using classification metrics and confusion matrices.

**Models Evaluated:**
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

**Evaluation Metrics:** Accuracy, Precision, Recall, and F1-score.

**Reported Result:** Random Forest achieved the best reported validation accuracy of approximately 91%.

**Key Finding:** The experiments highlight the importance of academic and behavioral features in predicting student outcomes.

[Explore Student Success Prediction →](./student-performance-classification/)

---

## 🔬 Machine Learning Workflow

The projects follow a common experimental approach, adapted to the requirements of each problem.

<text weight="medium" size="sm">General workflow</text>

```text
        DATA COLLECTION
               |
               v
      DATA EXPLORATION
               |
               v
     PREPROCESSING & CLEANING
               |
               v
       FEATURE ENGINEERING
               |
               v
        MODEL DEVELOPMENT
               |
               v
       MODEL EVALUATION
               |
               v
     RESULTS & INTERPRETATION
```

### 1. Data Exploration
Understand the available data, examine distributions, identify patterns, and investigate potential data quality issues.

### 2. Data Preprocessing
Prepare datasets for modeling through cleaning, transformation, and feature scaling where appropriate.

### 3. Feature Engineering
Create additional features that represent useful relationships within the data.

### 4. Model Development
Train and compare different algorithms according to each project's learning task.

### 5. Evaluation
Use appropriate metrics to assess model performance and compare experimental results.

### 6. Interpretation
Analyze model behavior, identify limitations, and extract meaningful observations from the experiments.

---

## 🛠️ Technologies & Tools

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Imbalanced-learn | Class imbalance handling |
| Joblib | Model serialization and persistence |

---

## 🧠 Skills Demonstrated

### Machine Learning
- Supervised Learning
- Unsupervised Learning
- Regression and Classification
- Time Series Forecasting
- K-Means Clustering
- Model Comparison

### Data Processing
- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Feature Scaling
- Dimensionality Reduction

### Model Evaluation
- MAE, RMSE, and R²
- Accuracy, Precision, Recall, and F1-score
- Silhouette Score
- Confusion Matrix
- Baseline Comparison

### Python & Data Science
- Python programming
- Pandas and NumPy
- Scikit-learn workflows
- Data visualization
- Model saving and loading

---

## 📁 Repository Structure

```text
ML-Spectrum-From-Classification-to-Clustering/
│
├── Crypto-Price-Prediction/
│   ├── ...
│   └── README.md
│
├── Customer Segmentation/
│   ├── ...
│   └── README.md
│
├── student-performance-classification/
│   ├── ...
│   └── README.md
│
└── README.md
```

Each project is maintained in its own directory, with its implementation, experiments, visualizations, and project-specific documentation.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or later
- pip
- Jupyter Notebook (if running notebook-based experiments)

### Clone the Repository

```bash
git clone https://github.com/yx-up/ML-Spectrum-From-Classification-to-Clustering.git

cd ML-Spectrum-From-Classification-to-Clustering
```

### Install Dependencies

Install the libraries required by the individual project:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn imbalanced-learn joblib
```

### Explore the Projects

Navigate to the project directory you want to explore and follow its individual README for dataset requirements, execution instructions, and experiment details.

---

## ⚠️ Limitations & Considerations

Machine Learning results should always be interpreted in the context of the dataset, evaluation strategy, and assumptions made during experimentation.

- **Crypto Prediction:** Cryptocurrency markets are highly volatile. Historical patterns do not guarantee future performance, and predictive accuracy alone does not establish trading profitability.
- **Customer Segmentation:** K-Means depends on feature scaling and the selected number of clusters. Some overlap between customer groups may remain.
- **Student Prediction:** Student outcomes depend on many factors that may not be represented in the dataset. Predictions should not be treated as definitive judgments about individual students.

The reported metrics describe the experiments conducted on the available datasets and should not be interpreted as guarantees of real-world performance.

---

## 🔮 Future Improvements

- Apply systematic hyperparameter optimization using GridSearchCV and RandomizedSearchCV.
- Explore advanced time-series models such as LSTM.
- Investigate additional clustering algorithms such as DBSCAN and Hierarchical Clustering.
- Improve validation strategies and experiment reproducibility.
- Add model interpretation techniques.
- Build interactive dashboards using Streamlit.
- Explore deployment options using Flask or FastAPI.

---

## 👨‍💻 Author

**Yanal Abed**

GitHub: [@yx-up](https://github.com/yx-up)

---

## ⭐ About This Repository

ML Spectrum represents a practical exploration of Machine Learning, focusing on understanding the complete process behind building and evaluating models.

From forecasting financial time series to discovering customer segments and analyzing student performance, the projects demonstrate different ways of approaching data-driven problems.

**Explore the data. Build the models. Understand the results.**
