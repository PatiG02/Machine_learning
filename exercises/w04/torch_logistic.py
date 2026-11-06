import sys
from pathlib import Path

# Dodanie katalogów do sys.path
sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

import previous
from mlproject.training.trainer import evaluate, train_one_epoch


def compute_val_auc(model, val_loader):
    model.eval()
    all_targets = []
    all_logits = []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch)
            all_logits.append(logits)
            all_targets.append(y_batch)
    
    y_true = torch.cat(all_targets).cpu().numpy().ravel()
    y_logits = torch.cat(all_logits).cpu().numpy().ravel()
    return float(roc_auc_score(y_true, y_logits))


def run_torch_logistic():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    w2 = previous.breast_cancer_w2()
    n_samples_train = len(w2.train)

    batch_size = 32
    n_epochs = 1000

    # 1. Przebieg: NO-PENALTY
    torch.manual_seed(42)
    model_np = nn.Linear(30, 1)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer_np = torch.optim.SGD(model_np.parameters(), lr=0.1)

    gen_np = torch.Generator().manual_seed(42)
    train_loader = DataLoader(w2.train, batch_size=batch_size, shuffle=True, generator=gen_np)
    val_loader = DataLoader(w2.val, batch_size=batch_size, shuffle=False)

    with mlflow.start_run(run_name="no-penalty"):
        mlflow.log_params({"batch_size": batch_size, "lr": 0.1, "epochs": n_epochs, "penalty": "none"})

        val_losses = {}
        for epoch in range(1, n_epochs + 1):
            train_loss = train_one_epoch(model_np, train_loader, loss_fn, optimizer_np)
            val_loss = evaluate(model_np, val_loader, loss_fn)
            val_losses[epoch] = val_loss

            if epoch % 10 == 0:
                mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

        w_table_np = previous.weights_table(w2, model_np)
        best_epoch_np = min(val_losses, key=val_losses.get)

        mlflow.log_table(w_table_np, "weights.json")
        mlflow.log_metrics({
            "val_auc": compute_val_auc(model_np, val_loader),
            "max_abs_weight": float(w_table_np["torch"].abs().max()),
            "max_abs_weight_diff": float(w_table_np["diff"].abs().max()),
            "best_val_epoch": float(best_epoch_np),
        })
        print(f"[no-penalty] Best val epoch: {best_epoch_np}, val_loss at best: {val_losses[best_epoch_np]:.4f}")

    # 2. Przebieg: L2-AS-IN-W2
    torch.manual_seed(42)
    model_l2 = nn.Linear(30, 1)
    weight_decay_val = 1.0 / n_samples_train  # C=1.0 z scikit-learn przeliczone na średnią stratę

    # Podział parametrów na 2 grupy: wagi z karą, bias bez kary
    param_groups = [
        {"params": [model_l2.weight], "weight_decay": weight_decay_val},
        {"params": [model_l2.bias], "weight_decay": 0.0},
    ]
    optimizer_l2 = torch.optim.SGD(param_groups, lr=0.1)

    gen_l2 = torch.Generator().manual_seed(42)
    train_loader = DataLoader(w2.train, batch_size=batch_size, shuffle=True, generator=gen_l2)

    with mlflow.start_run(run_name="l2-as-in-w2"):
        mlflow.log_params({
            "batch_size": batch_size,
            "lr": 0.1,
            "epochs": n_epochs,
            "penalty": "l2",
            "weight_decay": weight_decay_val,
        })

        val_losses_l2 = {}
        for epoch in range(1, n_epochs + 1):
            train_loss = train_one_epoch(model_l2, train_loader, loss_fn, optimizer_l2)
            val_loss = evaluate(model_l2, val_loader, loss_fn)
            val_losses_l2[epoch] = val_loss

            if epoch % 10 == 0:
                mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

        w_table_l2 = previous.weights_table(w2, model_l2)
        best_epoch_l2 = min(val_losses_l2, key=val_losses_l2.get)

        mlflow.log_table(w_table_l2, "weights.json")
        mlflow.log_metrics({
            "val_auc": compute_val_auc(model_l2, val_loader),
            "max_abs_weight": float(w_table_l2["torch"].abs().max()),
            "max_abs_weight_diff": float(w_table_l2["diff"].abs().max()),
            "best_val_epoch": float(best_epoch_l2),
        })
        print(f"[l2-as-in-w2] weight_decay: {weight_decay_val:.5f}, max_abs_weight_diff: {w_table_l2['diff'].abs().max():.4f}")


if __name__ == "__main__":
    run_torch_logistic()
