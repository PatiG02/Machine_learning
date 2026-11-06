import sys
import time
from pathlib import Path

# Dodanie katalogów do sys.path
sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from mlproject.models.mlp import MLP, count_parameters
from mlproject.training.trainer import evaluate, train_one_epoch


def prepare_data():
    data = fetch_california_housing(as_frame=True)
    X = data.data.to_numpy(dtype=torch.float32.__str__().replace("torch.", ""))
    y = data.target.to_numpy(dtype=torch.float32.__str__().replace("torch.", ""))

    # Podział 60/20/20 ze stałym ziarnem 42
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42
    )

    # Standaryzacja na podstawie zbioru treningowego 
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Konwersja do tensorów
    t_X_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    t_X_val = torch.tensor(X_val, dtype=torch.float32)
    t_y_val = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    t_X_test = torch.tensor(X_test, dtype=torch.float32)
    t_y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    ds_train = TensorDataset(t_X_train, t_y_train)
    ds_val = TensorDataset(t_X_val, t_y_val)
    ds_test = TensorDataset(t_X_test, t_y_test)

    return ds_train, ds_val, ds_test


def run_california_mlp():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    experiment_name = "w05-california-mlp"
    mlflow.set_experiment(experiment_name)

    ds_train, ds_val, ds_test = prepare_data()

    batch_size = 256
    n_epochs = 50
    lr = 0.003
    search_id = time.strftime("%Y%m%d-%H%M%S")

    architectures = [
        ("h_none", ()),
        ("h_64", (64,)),
        ("h_64_64", (64, 64)),
        ("h_256_256", (256, 256)),
    ]

    models_dict = {}

    # 1. Pętla uczenia dla każdej architektury
    for arch_name, hidden in architectures:
        torch.manual_seed(42)
        model = MLP(in_features=8, n_classes=1, hidden=hidden, activation=nn.ReLU)
        n_params = count_parameters(model)
        models_dict[arch_name] = model

        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        gen = torch.Generator().manual_seed(42)
        train_loader = DataLoader(
            ds_train, batch_size=batch_size, shuffle=True, generator=gen
        )
        val_loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False)

        with mlflow.start_run(run_name=f"arch-{arch_name}"):
            mlflow.set_tags({"stage": "search", "search_id": search_id})
            mlflow.log_params(
                {
                    "hidden": str(hidden),
                    "n_params": n_params,
                    "batch_size": batch_size,
                    "lr": lr,
                    "epochs": n_epochs,
                    "arch_name": arch_name,
                }
            )

            for epoch in range(1, n_epochs + 1):
                train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
                val_loss = evaluate(model, val_loader, loss_fn)

                mlflow.log_metrics(
                    {"train_mse": train_loss, "val_mse": val_loss}, step=epoch
                )

            print(
                f"Architektura {arch_name:<10} | Parametry: {n_params:<6} | Walidacja MSE: {val_loss:.4f}"
            )

    # 2. Wybór najlepszej architektury na podstawie MLflow
    exp = mlflow.get_experiment_by_name(experiment_name)
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.search_id = '{search_id}'",
        order_by=["metrics.val_mse ASC"],
    )

    best_run = runs.iloc[0]
    best_arch_name = best_run["params.arch_name"]
    best_val_mse = best_run["metrics.val_mse"]
    print(f"\nWybrano najlepszą architekturę: {best_arch_name} (val_mse = {best_val_mse:.4f})")

    # 3. Ewaluacja finałowa na zbiorze testowym
    best_model = models_dict[best_arch_name]
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)
    loss_fn = nn.MSELoss()

    test_mse = evaluate(best_model, test_loader, loss_fn)

    with mlflow.start_run(run_name=f"final-test-{best_arch_name}"):
        mlflow.set_tags({"stage": "final", "test_evaluated": "true"})
        mlflow.log_params(
            {
                "best_arch_name": best_arch_name,
                "search_id": search_id,
            }
        )
        mlflow.log_metric("test_mse", test_mse)
        print(f"Wynik na zbiorze testowym (test_mse): {test_mse:.4f}")


if __name__ == "__main__":
    run_california_mlp()
