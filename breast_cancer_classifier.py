# Breast cancer classifier using scikit-learn
# Predicts if a tumour is malignant (1) or benign (0) from 30 measurements.
# Dataset: Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository
# (exported to CSV from the copy included in scikit-learn)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Load the dataset
data = pd.read_csv("breast_cancer_dataset.csv")
print("Number of patients:", len(data))
print("Malignant:", (data["diagnosis"] == 1).sum(), " Benign:", (data["diagnosis"] == 0).sum())

# X = the measurements, y = the diagnosis
X = data.drop(columns="diagnosis")
y = data["diagnosis"]

# Split the data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Two models to compare
# Naive Bayes is the same type of model as the spam example
# Logistic Regression needs the data scaled first, so it goes in a pipeline
models = {
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
}

# Train and test each model
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n" + name)
    print("Accuracy: ", round(accuracy_score(y_test, predictions), 3))
    print("Precision:", round(precision_score(y_test, predictions), 3))
    print("Recall:   ", round(recall_score(y_test, predictions), 3))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

# Test the model on one patient it has not seen
patient = X_test.iloc[[0]]
prediction = models["Logistic Regression"].predict(patient)
print("\nPrediction for one patient:", "Malignant" if prediction[0] == 1 else "Benign")
print("Actual diagnosis:", "Malignant" if y_test.iloc[0] == 1 else "Benign")
