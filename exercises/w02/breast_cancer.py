import sys
from pathlib import Path

# Ścieżka do głównego katalogu repozytorium (/home/patrycja/Machine_learning)
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "src"))

import json
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlproject.evaluation.metrics import binary_metrics, choose_threshold


def run_experiment():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w02-breast-cancer")

    data = load_breast_cancer(as_frame=True)
    df = data.frame

    y = (df["target"] == 0).astype(int)
    X = df.drop(columns=["target"])

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    data_description = {
        "n_samples_train": int(len(X_train)),
        "n_samples_val": int(len(X_val)),
        "n_samples_test": int(len(X_test)),
        "malignant_train": int(y_train.sum()),
        "malignant_val": int(y_val.sum()),
        "malignant_test": int(y_test.sum()),
        "n_features": int(X.shape[1]),
        "feature_types": [str(dtype) for dtype in X.dtypes.values],
        "missing_values": int(X.isnull().sum().sum()),
    }

    with mlflow.start_run(run_name="logistic-regression-threshold"):
        mlflow.log_dict(data_description, "data_description.json")

        train_ds = mlflow.data.from_pandas(
            X_train.assign(target=y_train), name="breast-cancer-train", targets="target"
        )
        val_ds = mlflow.data.from_pandas(
            X_val.assign(target=y_val), name="breast-cancer-val", targets="target"
        )
        mlflow.log_input(train_ds, context="training")
        mlflow.log_input(val_ds, context="validation")

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42)
        )
        model.fit(X_train, y_train)

        val_proba = model.predict_proba(X_val)[:, 1]

        thresholds = np.arange(0.05, 1.0, 0.05)
        min_recall_target = 0.98
        chosen_threshold = choose_threshold(y_val, val_proba, thresholds, min_recall=min_recall_target)

        mlflow.log_param("min_recall", min_recall_target)
        mlflow.log_param("threshold", chosen_threshold)

        val_metrics = binary_metrics(y_val, val_proba, threshold=chosen_threshold)
        for name, val in val_metrics.items():
            mlflow.log_metric(f"val_{name}", val)

        test_proba = model.predict_proba(X_test)[:, 1]
        test_metrics = binary_metrics(y_test, test_proba, threshold=chosen_threshold)

        for name, val in test_metrics.items():
            mlflow.log_metric(f"test_{name}", val)

        mlflow.set_tag("test_evaluated", "true")

        mlflow.sklearn.log_model(model, artifact_path="model")
        print("Model W2 został pomyślnie dopasowany i zapisany w MLflow.")


if __name__ == "__main__":
    run_experiment()
