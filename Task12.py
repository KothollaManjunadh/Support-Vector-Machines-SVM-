import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
dataset = pd.read_csv("Social_Network_Ads.csv")

# Features and Target
X = dataset[['Age', 'EstimatedSalary']]
y = dataset['Purchased']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

# Scaling
sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Linear Kernel
linear_svm = SVC(kernel='linear')
linear_svm.fit(X_train, y_train)

y_pred_linear = linear_svm.predict(X_test)

# Polynomial Kernel
poly_svm = SVC(kernel='poly', degree=3)
poly_svm.fit(X_train, y_train)

y_pred_poly = poly_svm.predict(X_test)

# RBF Kernel
rbf_svm = SVC(kernel='rbf')
rbf_svm.fit(X_train, y_train)

y_pred_rbf = rbf_svm.predict(X_test)

# Accuracy
print("Linear Accuracy:",
      accuracy_score(y_test, y_pred_linear))

print("Polynomial Accuracy:",
      accuracy_score(y_test, y_pred_poly))

print("RBF Accuracy:",
      accuracy_score(y_test, y_pred_rbf))

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred_rbf))

# Classification Report
print("\nClassification Report")
print(classification_report(y_test, y_pred_rbf))
