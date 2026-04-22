import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier  
import joblib  

model = joblib.load("./student-performance-classification/Models/student_model.pkl")
scaler = joblib.load("./student-performance-classification/Models/student_scaler.pkl")


student = pd.DataFrame({
    "StudyHours": [19],
    "Attendance": [64],
    "Resources": [1],
    "Extracurricular": [0],
    "Motivation": [0],
    "Internet": [1],
    "Gender": [0],
    "Age": [19],
    "LearningStyle": [2],
    "OnlineCourses": [8],
    "Discussions": [1],
    "AssignmentCompletion": [59],
    "EduTech": [0],
    "StressLevel": [1],
})


student["Study_Efficiency"] = student["StudyHours"] * student["Motivation"]
student["Stress_Impact"] = student["StressLevel"] / student["StudyHours"]


columns_order = [
    "StudyHours","Attendance","Resources","Extracurricular","Motivation",
    "Internet","Gender","Age","LearningStyle","OnlineCourses","Discussions",
    "AssignmentCompletion","EduTech","StressLevel",
    "Study_Efficiency","Stress_Impact"
]
student = student[columns_order]


X_student = scaler.transform(student.values)

prediction = model.predict(X_student)
probability = model.predict_proba(X_student)

print("Prediction (0=Fail, 1=Pass):", prediction[0])
print("Probability for each class:", probability[0])