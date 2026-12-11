import time
import json
import joblib
import pandas as pd

import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2

# 2. Load dataset
dataset = load_breast_cancer()


X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = pd.Series(dataset.target)

print("Dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts())


# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# 4. Initialize model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=RANDOM_STATE,
    n_jobs=1
)


# 5. Train model
start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("\nTraining completed!")
print("Training time:", round(training_time, 4), "seconds")


# 6. Generate predictions
predictions = model.predict(X_test)


# 7. Evaluate model
metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions),
    "recall": recall_score(y_test, predictions),
    "f1_score": f1_score(y_test, predictions),
    "training_time": training_time
}

print("\nEvaluation metrics:")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=dataset.target_names
    )
)



# 8. Save trained model
model_path = "models/random_forest_model.pkl"

joblib.dump(model, model_path)

# 9. Save evaluation metrics
with open("artifacts/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# 10. Save metadata
metadata = {
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "model": "RandomForestClassifier",
    "sklearn_version": sklearn.__version__,
    "feature_names": list(X.columns),
    "target_names": list(dataset.target_names)
}

with open("artifacts/metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nModel saved:", model_path)
print("Metrics and metadata saved successfully.")



