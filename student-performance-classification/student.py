# =========================
# Data Handling
# =========================
import numpy as np
import pandas as pd
import os
import urllib.request
import joblib

# =========================
# Visualization
# =========================
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Data Preprocessing
# =========================
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# حل مشكلة عدم توازن البيانات
from imblearn.over_sampling import RandomOverSampler

# =========================
# Machine Learning Models
# =========================

# Classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier

# Regression
from sklearn.linear_model import LinearRegression

# Clustering
from sklearn.cluster import KMeans

# Neural Networks
import tensorflow as tf

# =========================
# Evaluation Metrics
# =========================
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score
)

# =========================
# Dimensionality Reduction
# =========================
from sklearn.decomposition import PCA

def DataGraph(dataFram):
    plt.figure()
    sns.countplot(data=dataFram, x='class', hue='class', palette='pastel')
    plt.title("Number of students by category")
    plt.xlabel("category")
    plt.ylabel("Number of students")
    plt.savefig("./student-performance-classification/images/class_distribution.png", dpi=300)
    plt.show()

    plt.hist(dataFram['FinalGrade'], bins=4, color='skyblue', edgecolor='black')
    plt.title("Distribution of student FinalGrade")
    plt.xlabel("Final grade")
    plt.ylabel("Number of students")
    plt.show()

    sns.boxplot(x='class', y='StudyHours', hue='class', data=dataFram, palette='pastel')
    plt.title("StudyHours distribution by category")
    plt.show()

    sns.boxplot(x='class', hue='class', y='AssignmentCompletion', data=dataFram, palette='pastel')
    plt.title("AssignmentCompletion distribution by category")
    plt.show()

    plt.figure()
    corr=dataFram.corr(numeric_only=True)
    sns.heatmap(corr[["class"]],annot=True)
    plt.title("Feature Correlation with Target")
    plt.savefig("./student-performance-classification/images/correlation.png", dpi=300)
    plt.show()


def scale_dataset(dataFarm,overSampler=False,scaler=None):

    X=dataFarm[[c for c in dataFarm if c not in["class","FinalGrade","ExamScore"]]].values
    Y = dataFarm['class'].values.reshape(-1,)
    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)  
    else:
        X = scaler.transform(X)
    
    if overSampler:
        rose=RandomOverSampler()
        X, Y = rose.fit_resample(X, Y)
    data=np.hstack((X,Y.reshape(-1,1)))
    return data,X,Y,scaler

def ChoosingTheBestModel(X_train,Y_train,X_valid,Y_valid):
    results={}
    models={
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC(kernel="rbf", probability=True),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}
    for name,model in models.items():
        model.fit(X_train,Y_train)
        pred_valid=model.predict(X_valid)
        acc=accuracy_score(Y_valid,pred_valid)
        results[name]=acc
        print(f"=== {name} ===")
        print("Validation Accuracy:", acc)
        print(classification_report(Y_valid, pred_valid))
        print("-------------------------------")
    best_model_name=max(results,key=results.get)
    print("Best modelvalidation:", best_model_name, "Accuracy:", results[best_model_name])
    best_model=models[best_model_name]
    best_model.fit(X_train,Y_train)
    return best_model

def categorize(grade):
    if grade>=2:
        return 1
    else:
        return 0

os.makedirs("./student-performance-classification/images",exist_ok=True)
df=pd.read_csv("./student-performance-classification/data/Student_data.csv")
df["class"]=df["FinalGrade"].apply(categorize)
df["Study_Efficiency"] = df["StudyHours"] * df["Motivation"]
df["Stress_Impact"] = df["StressLevel"] / df["StudyHours"]

DataGraph(df)

DataSegmentation=df.sample(frac=1,random_state=42)
train=DataSegmentation.iloc[:int(0.6*len(DataSegmentation))]
valid=DataSegmentation.iloc[int(0.6*len(DataSegmentation)):int(0.8*len(DataSegmentation))]
test=DataSegmentation.iloc[int(0.8*len(DataSegmentation)):]

train_data, X_train, Y_train, scaler  = scale_dataset(train, overSampler=False)
valid_data, X_valid, Y_valid,_ = scale_dataset(valid, scaler)
test_data, X_test, Y_test,_ = scale_dataset(test,scaler )

model=ChoosingTheBestModel(X_train,Y_train,X_valid,Y_valid)
print("##################################")
pred_test=model.predict(X_test)
print(accuracy_score(Y_test,pred_test))
print(classification_report(Y_test,pred_test))

joblib.dump(model,"model.pkl")
joblib.dump(scaler,"scaler.pkl")

print("✅ Model Saved")