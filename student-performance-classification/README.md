# 🎓 Student Success Prediction using Machine Learning

## 📌 Overview

This project focuses on predicting student performance (Pass / Fail) using Machine Learning models. The goal is to analyze academic and behavioral features to understand whether a student is likely to succeed.

---

## 🧠 Problem Statement

Student performance is influenced by multiple factors such as study habits, attendance, motivation, and stress levels.

This project aims to answer:

> Can we predict whether a student will pass or fail based on their academic and behavioral data?

---

## 📊 Dataset

The dataset includes student-related features such as:

* StudyHours  
* Attendance  
* Motivation  
* StressLevel  
* AssignmentCompletion  
* FinalGrade  

The target variable is:

* **class**
  * 1 → Pass  
  * 0 → Fail  

---

## ⚙️ Feature Engineering

Several new features were created to improve model performance:

* **Study Efficiency**
  * Combines StudyHours and Motivation  
  * `Study_Efficiency = StudyHours × Motivation`

* **Stress Impact**
  * Measures stress relative to study effort  
  * `Stress_Impact = StressLevel / StudyHours`

* Label Encoding:
  * FinalGrade → converted into binary classification (Pass/Fail)

---

## 🧪 Models Used

The following classification models were evaluated:

* Logistic Regression  
* K-Nearest Neighbors (KNN)  
* Naive Bayes  
* Support Vector Machine (SVM)  
* Decision Tree  
* Random Forest  

---

## 📏 Evaluation Metrics

Models were evaluated using:

* Accuracy Score  
* Classification Report (Precision, Recall, F1-score)  
* Confusion Matrix  

---

## 📉 Experiments & Results

### 🔹 Model Comparison

Multiple models were trained and validated:

* Logistic Regression  
* KNN  
* Naive Bayes  
* SVM  
* Decision Tree  
* Random Forest  

### 🔹 Best Model

* The **Random Forest Classifier** achieved the best performance.  
* Validation accuracy reached approximately **91%**.  

---

## 🧠 Key Insights

* Study-related features are strong indicators of student success  
* Motivation significantly improves predictive power  
* Stress has a negative correlation with performance  
* Ensemble methods (like Random Forest) outperform simpler models  
* Feature engineering plays a critical role in improving accuracy  

---

## 📊 Visualization

### 🔹 Class Distribution
![Distribution](images/class_distribution.png)

### 🔹 Feature Correlation
![Correlation](images/correlation.png)

Exploratory Data Analysis (EDA) included:

* Distribution of student classes (Pass/Fail)  
* Histogram of Final Grades  
* Boxplots for StudyHours and AssignmentCompletion  
* Correlation heatmap  

These visualizations revealed:

* Clear separation between high-performing and low-performing students  
* Positive correlation between study habits and success  
* Negative impact of stress on performance  

---

## ⚠️ Limitations

* Dataset may not capture all real-world factors (e.g., environment, teaching quality)  
* Class imbalance may affect some models  
* Predictions are probabilistic, not deterministic  
* Model performance depends heavily on data quality  

---

## 🚀 Future Work

* Add more behavioral and psychological features  
* Try deep learning models (Neural Networks)  
* Apply hyperparameter tuning (GridSearch / RandomSearch)  
* Deploy the model as a web app (Flask / FastAPI)  
* Integrate real-time student data input system  

---

## 🧾 Conclusion

This project demonstrates that:

* Student success can be predicted with high accuracy using machine learning  
* Random Forest performs well for this type of classification problem  
* Feature engineering significantly improves results  
* Academic and behavioral patterns provide strong predictive signals  

---

## 🛠️ Tech Stack

* Python  
* Pandas, NumPy  
* Scikit-learn  
* Matplotlib, Seaborn  
* Imbalanced-learn (RandomOverSampler)  
* TensorFlow (optional experiments)  

---

## ▶️ How to Run

1. Train model:

```bash
python train.py

Predict:
python predict.py


## 📬 Author

Developed by yanal 👨‍💻