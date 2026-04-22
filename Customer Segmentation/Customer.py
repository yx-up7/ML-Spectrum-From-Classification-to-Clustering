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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

def scale_dataset(train_df, valid_df=None, test_df=None):
    train_df=train_df.drop(["class"],axis=1).values
    scaler= StandardScaler()
    train_df=scaler.fit_transform(train_df)
    if valid_df is not None:
        valid_df=valid_df.drop(["class"],axis=1).values
        valid_df=scaler.transform(valid_df)
    if test_df is not None:
        test_df=test_df.drop(["class"],axis=1).values
        test_df=scaler.transform(test_df)
    return train_df,valid_df,test_df,scaler

def categorize(Customer):
    income = Customer["Annual Income (k$)"]
    spend = Customer["Spending Score (1-100)"]
    
    if income > 70 and spend > 70:
        return "High Value"
    elif spend > 70:
        return "High Spender"
    elif income > 70:
        return "Rich Saver"
    else:
        return "Low Value"

os.makedirs("images",exist_ok=True)
df=pd.read_csv("./Customer Segmentation/data/Mall_Customers.csv")
df["Spending_Income_Ratio"]=df["Spending Score (1-100)"]/df["Annual Income (k$)"]
df["Wealth Efficiency"]=df["Annual Income (k$)"]-df["Spending Score (1-100)"]
df["class"]=df.apply(categorize,axis=1)
df["Genre"]=df["Genre"].map({"Male":0,"Female":1})
df=df.drop(["CustomerID"],axis=1)

DataSegmentation=df.sample(frac=1,random_state=42)
train=DataSegmentation.iloc[:int(len(df)*0.6)]
valid=DataSegmentation.iloc[int(len(df)*0.6):int(len(df)*0.8)]
test=DataSegmentation.iloc[int(len(df)*0.8):]

train_x, valid_x, test_x, scaler = scale_dataset(train, valid, test)

"""
wcss=[]
for i in range(2,11):
    kmeans=KMeans(n_clusters=i,random_state=42)
    kmeans.fit(train_x)
    wcss.append(kmeans.inertia_)
plt.plot(range(2,11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()
"""

kmeans=KMeans(n_clusters=8,random_state=42)
kmeans.fit(train_x)
label_train=kmeans.predict(train_x)
label_valid=kmeans.predict(valid_x)

print("scor label_train: ",silhouette_score(train_x,label_train))
print("scor label_valid: ",silhouette_score(valid_x,label_valid))


pca=PCA(n_components=2)
X_pca=pca.fit_transform(train_x)

plt.scatter(X_pca[:,0], X_pca[:,1], c=label_train)
plt.title("Customer Clusters (PCA)")
plt.savefig("images/clusters.png")
plt.show()

joblib.dump(kmeans,"kmeans.pkl")
joblib.dump(scaler,"scaler.pkl")
joblib.dump(pca,"pca.pkl")

print("✅ Model Saved")