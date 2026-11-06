import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import torch
import torch.nn as nn
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from mlproject.evaluation.metrics import multiclass_metrics
from mlproject.models.mlp import MLP, count_parameters
from mlproject.training.trainer import evaluate, train_one_epoch


def prepare_data():
    # Wczytanie próby 100 000 wierszy ze stałym ziarnem 42 
    data = fetch_covtype(as_frame=True)
    df = data.frame.sample(n=100_000, random_state=42)

    X = df.drop(columns=["Cover_Type"]).to_numpy(dtype="float32")
    # Zamiana klas na 0-6
    y = (df["Cover_Type"] - 1).to_numpy(dtype="int64")

    # Podział 60/20/20 
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    # Standaryzacja na podstawie zbioru treningowego
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)
    # Zabezpieczenie przed dzieleniem przez zero dla stałych kolumn
    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Konwersja do tensorów (y jako torch.long!)
    t_X_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(y_train, dtype=torch.long)
    t_X_val = torch.tensor(X_val, dtype=torch.float32)
    t_y_val = torch.tensor(y_val, dtype=torch.long)
    t_X_test = torch.tensor(X_test, dtype=torch.float32)
    t_y_test = torch.tensor(y_test, dtype=torch.long)

    ds_train = TensorDataset(t_X_train, t_y_train)
    ds_val = TensorDataset(t_X_val, t_y_val)
    ds_test = TensorDataset(t_X_test, t_y_test)

    return ds_train, ds_val, ds_test


def compute_accuracy_and_metrics(model, loader):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for X_b, y_b in loader:
            logits = model(X_b)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds)
            all_targets.append(y_b)

    y_true = torch.cat(all_targets).cpu().numpy()
    y_pred = torch.cat(all_preds).cpu().numpy()
    return multiclass_metrics(y_true, y_pred)


def run_covtype_mlp():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    experiment_name = "w05-covtype-mlp"
    mlflow.set_experiment(experiment_name)

    ds_train, ds_val, ds_test = prepare_data()

    batch_size = 256
    n_epochs = 30
    lr = 0.001
    search_id = time.strftime("%Y%m%d-%H%M%S")

    architectures = [
        ("h_none", ()),
        ("h_256", (256,)),
        ("h_256_256", (256, 256)),
    ]

    models_dict = {}

    for arch_name, hidden in architectures:
        torch.manual_seed(42)
        model = MLP(in_features=54, n_classes=7, hidden=hidden, activation=nn.ReLU)
        n_params = count_parameters(model)
        models_dict[arch_name] = model

        loss_fn = nn.CrossEntropyLoss()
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
                metrics = compute_accuracy_and_metrics(model, val_loader)
                val_acc = metrics["accuracy"]

                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                    },
                    step=epoch,
                )

            # Rejestracja czułości każdej klasy na końcu
            final_metrics = compute_accuracy_and_metrics(model, val_loader)
            mlflow.log_dict(
                {"recall_per_class": final_metrics.get("recall_per_class", [])},
                "recall_per_class.json",
            )

            print(
                f"Architektura {arch_name:<10} | Parametry: {n_params:<6} | Walidacja Accuracy: {val_acc:.4f}"
            )

    # Odczyt dokładności walidacyjnej z w02-covtype
    w2_val_acc = None
    try:
        w2_exp = mlflow.get_experiment_by_name("w02-covtype")
        if w2_exp:
            w2_runs = mlflow.search_runs(
                experiment_ids=[w2_exp.experiment_id],
                order_by=["metrics.val_accuracy DESC"],
            )
            if not w2_runs.empty and "metrics.val_accuracy" in w2_runs.columns:
                w2_val_acc = float(w2_runs.iloc[0]["metrics.val_accuracy"])
    except Exception as e:
        print(f"Brak przebiegu W2 do porównania: {e}")

    # Wybór najlepszej architektury z W5
    exp = mlflow.get_experiment_by_name(experiment_name)
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.search_id = '{search_id}'",
        order_by=["metrics.val_accuracy DESC"],
    )

    best_run = runs.iloc[0]
    best_arch_name = best_run["params.arch_name"]
    best_val_acc = best_run["metrics.val_accuracy"]
    print(f"\nWybrano najlepszą architekturę: {best_arch_name} (val_accuracy = {best_val_acc:.4f})")

    # Ewaluacja na zbiorze testowym
    best_model = models_dict[best_arch_name]
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False)
    test_metrics = compute_accuracy_and_metrics(best_model, test_loader)

    with mlflow.start_run(run_name=f"final-test-{best_arch_name}"):
        mlflow.set_tags({"stage": "final", "test_evaluated": "true"})
        mlflow.log_params(
            {
                "best_arch_name": best_arch_name,
                "search_id": search_id,
            }
        )
        mlflow.log_metric("test_accuracy", test_metrics["accuracy"])
        if w2_val_acc is not None:
            mlflow.log_metric("w02_logreg_val_accuracy", w2_val_acc)
            print(f"Porównanie: W2 logreg val_acc = {w2_val_acc:.4f}")

        print(f"Wynik na zbiorze testowym (test_accuracy): {test_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    run_covtype_mlp()
