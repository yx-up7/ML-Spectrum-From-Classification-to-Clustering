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

def scale_dataset(dataFarm,scaler=None):
    cols_to_drop = [
    'mark_open','mark_high','mark_low','mark_close',
    'index_open','index_high','index_low','index_close',"close","hour","day","month","year"
]
    dataFarm=dataFarm.drop(columns=cols_to_drop)
    X=dataFarm[[c for c in dataFarm.columns if c != "target"]].values
    Y=dataFarm["target"].values
    if scaler is None:
        scaler=StandardScaler()
        X=scaler.fit_transform(X)
    else:
        X=scaler.transform(X)
    data=np.hstack((X,Y.reshape(-1,1)))
    return data,X,Y,scaler

def ChoosingTheBestModel(X_train,Y_train,X_valid,Y_valid):
    results={}
    models = {
        "Linear Regression": LinearRegression(),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor()
    }
    for name,moudel in models.items():
        moudel.fit(X_train,Y_train)
        pred_valid=moudel.predict(X_valid)
        mae=mean_absolute_error(Y_valid,pred_valid)
        rmse=np.sqrt(mean_squared_error(Y_valid,pred_valid))
        r2=r2_score(Y_valid,pred_valid)
        results[name]=rmse
        print(f"=== {name} ===")
        print("mae:", mae)
        print("rmse:", rmse)
        print("R2 Score:", r2)
        print("-------------------------------")
    best_model_name=min(results,key=results.get)
    print("Best modelvalidation:", best_model_name, "rmse:", results[best_model_name])
    best_model=models[best_model_name]
    best_model.fit(X_train,Y_train)
    return best_model

os.makedirs("./Crypto-Price-Prediction/images",exist_ok=True)
df=pd.read_csv("./Crypto-Price-Prediction/data/BTCUSDT.csv")
df["target"]=df["close"].shift(-15)
df["close_lag1"] = df["close"].shift(1)
df["close_lag2"] = df["close"].shift(2)
df["return"]=df["close"].pct_change()
df["ma_5"]=df["close"].rolling(5).mean()
df["volatility"]=df["close"].rolling(5).std()
df = df.sort_values("timestamp_utc")
df=df.dropna()
df["year"]=pd.to_datetime(df["timestamp_utc"]).dt.year
df["month"]=pd.to_datetime(df["timestamp_utc"]).dt.month
df["day"]=pd.to_datetime(df["timestamp_utc"]).dt.day
df["hour"] = pd.to_datetime(df["timestamp_utc"]).dt.hour
df=df.drop(columns=["timestamp_utc"])

DataSegmentation=df
train=DataSegmentation.iloc[:int(0.6*len(DataSegmentation))]
valid=DataSegmentation.iloc[int(0.6*len(DataSegmentation)):int(0.8*len(DataSegmentation))]
test=DataSegmentation.iloc[int(0.8*len(DataSegmentation)):]

DF,X_train,Y_train,scaler=scale_dataset(train,scaler=None)
_,X_valid,Y_valid,_=scale_dataset(valid,scaler)
_,X_test,Y_test,_=scale_dataset(test,scaler)

#modle=ChoosingTheBestModel(X_train,Y_train,X_valid,Y_valid)

modle=LinearRegression()
modle.fit(X_train,Y_train)
model_pred=modle.predict(X_valid)
modle_mae=mean_absolute_error(Y_valid,model_pred)
modle_rmse=np.sqrt(mean_squared_error(Y_valid,model_pred))
modle_r2=r2_score(Y_valid,model_pred)
print("mae:", modle_mae)
print("rmse:", modle_rmse)
print("R2 Score:", modle_r2)
print("-------------------------------")

pred_test1= df["close"].shift(15).iloc[len(train):len(train)+len(valid)].values
baseline_rmse =np.sqrt(mean_squared_error(Y_valid,pred_test1))

print("Baseline RMSE:", baseline_rmse)
print("Model RMSE:", modle_rmse)

plt.plot(Y_valid[:200], label="Real")
plt.plot(model_pred[:200], label="Predicted")
plt.legend()
plt.title("Real vs Predicted Prices")
plt.savefig("./Crypto-Price-Prediction/images/prediction.png", dpi=300)
plt.show()

errors = Y_valid - model_pred
plt.hist(errors, bins=50)
plt.title("Prediction Errors Distribution")
plt.savefig("./Crypto-Price-Prediction/images/errors.png", dpi=300)
plt.show()


joblib.dump(modle,"Crypto_modle.pkl")
joblib.dump(scaler,"Crypto_scaler.pkl")

print("✅ Model Saved")
