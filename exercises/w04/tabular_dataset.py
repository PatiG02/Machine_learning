import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from tabular import Standardize, TabularDataset
from mlproject.training.trainer import evaluate, train_one_epoch


def run_tabular_experiment():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w04-california-dataset")

    # 1. Wczytanie pliku CSV i podział jak w W1
    df = pd.read_csv("data/california_housing.csv")
    target_col = "MedHouseVal"
    feature_cols = [c for c in df.columns if c != target_col]

    # Podział 60/20/20 ze stałym ziarnem 42
    df_train_val, _ = train_test_split(df, test_size=0.20, random_state=42)
    df_train, df_val = train_test_split(df_train_val, test_size=0.25, random_state=42)

    # 2. Tworzenie obiektu Standardize na części treningowej
    scaler = Standardize(df_train, feature_cols)

    # Obiekty TabularDataset
    ds_tab_train = TabularDataset(df_train, feature_cols, target_col, transform=scaler)
    ds_tab_val = TabularDataset(df_val, feature_cols, target_col, transform=scaler)

    # Konwersja do TensorDataset dla drugiego przebiegu
    tensor_x_train = scaler(torch.tensor(df_train[feature_cols].to_numpy(dtype=np.float32)))
    tensor_y_train = torch.tensor(df_train[target_col].to_numpy(dtype=np.float32)).unsqueeze(1)
    tensor_x_val = scaler(torch.tensor(df_val[feature_cols].to_numpy(dtype=np.float32)))
    tensor_y_val = torch.tensor(df_val[target_col].to_numpy(dtype=np.float32)).unsqueeze(1)

    ds_tens_train = TensorDataset(tensor_x_train, tensor_y_train)
    ds_tens_val = TensorDataset(tensor_x_val, tensor_y_val)

    batch_size = 256
    n_epochs = 20
    lr = 0.01

    def train_run(run_name, train_ds, val_ds):
        torch.manual_seed(42)
        model = nn.Linear(8, 1)
        loss_fn = nn.MSELoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        gen = torch.Generator().manual_seed(42)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({"batch_size": batch_size, "lr": lr, "epochs": n_epochs})
            for epoch in range(1, n_epochs + 1):
                train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
                val_loss = evaluate(model, val_loader, loss_fn)
                mlflow.log_metrics({"train_mse": train_loss, "val_mse": val_loss}, step=epoch)

        return model, val_loss

    model_tab, val_mse_tab = train_run("tabular-dataset", ds_tab_train, ds_tab_val)
    model_tens, val_mse_tens = train_run("tensor-dataset", ds_tens_train, ds_tens_val)

    w_tab = torch.cat([model_tab.weight.view(-1), model_tab.bias.view(-1)])
    w_tens = torch.cat([model_tens.weight.view(-1), model_tens.bias.view(-1)])
    max_diff = float(torch.abs(w_tab - w_tens).max())

    print(f"tabular-dataset val_mse: {val_mse_tab:.4f}")
    print(f"tensor-dataset  val_mse: {val_mse_tens:.4f}")
    print(f"Największa różnica wag (max_abs_weight_diff): {max_diff}")


if __name__ == "__main__":
    run_tabular_experiment()
