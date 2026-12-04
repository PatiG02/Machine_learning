import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from mlproject.data.dataset import ImageDataset, read_split
from mlproject.models.mlp import MLP, count_parameters
from mlproject.training.trainer import evaluate, train_one_epoch


def compute_channel_stats(train_items):
    """Oblicza średnią i odchylenie standardowe dla 3 kanałów RGB na części treningowej."""
    ds = ImageDataset(train_items, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4)

    n_pixels = 0
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)

    for images, _ in loader:
        b, c, h, w = images.shape
        pixels = b * h * w
        images_d = images.to(torch.float64)
        channel_sum += images_d.sum(dim=(0, 2, 3))
        channel_sq_sum += (images_d ** 2).sum(dim=(0, 2, 3))
        n_pixels += pixels

    mean = channel_sum / n_pixels
    std = torch.sqrt(channel_sq_sum / n_pixels - mean ** 2)
    return mean.to(torch.float32).tolist(), std.to(torch.float32).tolist()


def evaluate_accuracy(model, loader, batch_transform=None):
    """Oblicza dokładność klasyfikacji (accuracy) z opcjonalną transformacją partii tensorów."""
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in loader:
            if batch_transform is not None:
                x = batch_transform(x)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds)
            all_targets.append(y)

    y_pred = torch.cat(all_preds).cpu().numpy()
    y_true = torch.cat(all_targets).cpu().numpy()
    acc = float((y_pred == y_true).mean())
    return acc, y_true, y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "cnn"], required=True)
    args = parser.parse_args()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w06-eurosat")

    splits_dir = Path("data/eurosat/splits")
    train_items = read_split(splits_dir / "train.csv")
    val_items = read_split(splits_dir / "val.csv")

    print("Obliczanie statystyk kanałów na zbiorze treningowym...")
    mean, std = compute_channel_stats(train_items)
    print(f"Średnie kanałów: {mean[0]:.4f} / {mean[1]:.4f} / {mean[2]:.4f}")
    print(f"Odchylenia std:  {std[0]:.4f} / {std[1]:.4f} / {std[2]:.4f}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_ds = ImageDataset(train_items, transform=transform)
    val_ds = ImageDataset(val_items, transform=transform)

    batch_size = 64
    gen = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=4
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=4
    )

    torch.manual_seed(42)
    if args.model == "mlp":
        model = MLP(3 * 64 * 64, 10, hidden=(256,))
    else:
        from mlproject.models.cnn import SimpleCNN
        model = SimpleCNN(10)

    n_params = count_parameters(model)
    print(f"Model: {args.model.upper()} | Liczba parametrów: {n_params}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    n_epochs = 15

    with mlflow.start_run(run_name=f"eurosat-{args.model}"):
        mlflow.log_params({
            "model": args.model,
            "n_params": n_params,
            "batch_size": batch_size,
            "lr": 0.001,
            "epochs": n_epochs,
            "mean": str([round(m, 4) for m in mean]),
            "std": str([round(s, 4) for s in std]),
        })

        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
            val_loss = evaluate(model, val_loader, loss_fn)
            val_acc, y_true, y_pred = evaluate_accuracy(model, val_loader)
            dt = time.time() - t0

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }, step=epoch)

            print(
                f"Epoka {epoch:02d}/{n_epochs:02d} ({dt:.1f}s) | "
                f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}"
            )

        # Macierz pomyłek
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Macierz pomyłek ({args.model.upper()}, val_acc={val_acc:.3f})")
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        # Z4: Ocena na obrazach przesuniętych o 16 px oraz obróconych o 90 stopni
        acc_shift16, _, _ = evaluate_accuracy(
            model, val_loader, batch_transform=lambda x: torch.roll(x, (16, 16), dims=(2, 3))
        )
        acc_rot90, _, _ = evaluate_accuracy(
            model, val_loader, batch_transform=lambda x: torch.rot90(x, 1, dims=(2, 3))
        )

        mlflow.log_metrics({
            "val_accuracy_shift16": acc_shift16,
            "val_accuracy_rot90": acc_rot90,
        })

        print(f"Przesunięcie 16px (val_accuracy_shift16): {acc_shift16:.4f}")
        print(f"Obrót 90 stopni   (val_accuracy_rot90):   {acc_rot90:.4f}")


if __name__ == "__main__":
    main()
