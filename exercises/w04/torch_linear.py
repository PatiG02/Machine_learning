import sys
from pathlib import Path

# Dodanie katalogów do sys.path
sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import previous
from mlproject.training.trainer import evaluate, train_one_epoch


def run_torch_linear():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    # 1. Dane i wagi z W1
    w1 = previous.california_w1()

    # 2. Inicjalizacja modelu i parametrów uczenia
    torch.manual_seed(42)
    model = nn.Linear(8, 1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    batch_size = 256
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        w1.train, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(w1.val, batch_size=batch_size, shuffle=False)

    n_epochs = 100

    with mlflow.start_run(run_name="torch-sgd"):
        # Logowanie początkowych parametrów
        mlflow.log_params(
            {
                "batch_size": batch_size,
                "lr": 0.01,
                "epochs": n_epochs,
                "optimizer": "SGD",
            }
        )

        # 3. Pętla 100 epok
        for epoch in range(1, n_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
            val_loss = evaluate(model, val_loader, loss_fn)

            # Pobranie tabeli wag i obliczenie największej różnicy
            w_table = previous.weights_table(w1, model)
            max_abs_diff = float(w_table["diff"].abs().max())

            mlflow.log_metrics(
                {
                    "train_mse": train_loss,
                    "val_mse": val_loss,
                    "max_abs_weight_diff": max_abs_diff,
                },
                step=epoch,
            )

        # 4. Zapis tabeli wag oraz wyniku referencyjnego z W1
        final_w_table = previous.weights_table(w1, model)
        mlflow.log_table(final_w_table, "weights.json")

        # Pobieramy wartość referencyjną z dict lub floata zależnie od typu
        ref_val = w1.reference.get("val_mse", w1.reference) if isinstance(w1.reference, dict) else w1.reference
        mlflow.log_metric("w1_reference_val_mse", float(ref_val))

        print(f"Trening zakończony ({n_epochs} epok).")
        print(f"Końcowe val_mse: {val_loss:.4f} (W1 reference: {ref_val:.4f})")
        print(f"Największa różnica wag (max_abs_weight_diff): {max_abs_diff:.4f}")


if __name__ == "__main__":
    run_torch_linear()
