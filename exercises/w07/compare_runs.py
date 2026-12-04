import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000")
exp = mlflow.get_experiment_by_name("w07-eurosat")

if exp is None:
    print("Nie znaleziono eksperymentu 'w07-eurosat'.")
else:
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    cols = [
        "tags.mlflow.runName",
        "params.n_params",
        "params.trainable_params",
        "metrics.best_epoch",
        "metrics.stopped_epoch",
        "metrics.best_val_loss",
        "metrics.best_val_accuracy",
        "metrics.total_seconds",
    ]
    available_cols = [c for c in cols if c in runs.columns]
    df = runs[available_cols].copy()
    df.columns = [c.split(".")[-1] for c in available_cols]
    print("\n=== PORÓWNANIE MODELI W7 (w07-eurosat) ===\n")
    print(df.to_string(index=False))
