import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from mlproject.data.dataset import ImageDataset, read_split
from mlproject.models.cnn import SimpleCNN
from mlproject.models.mlp import count_parameters
from mlproject.models.pretrained import WEIGHTS, PretrainedResNet
from mlproject.training.callbacks import BestModel, EarlyStopping
from mlproject.training.fit import fit, validate


def compute_channel_stats(train_items):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet"], required=True)
    parser.add_argument("--finetune", action="store_true")
    args = parser.parse_args()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w07-eurosat")

    splits_dir = Path("data/eurosat/splits")
    train_items = read_split(splits_dir / "train.csv")
    val_items = read_split(splits_dir / "val.csv")
    batch_size = 64
    loss_fn = nn.CrossEntropyLoss()

    if args.model == "cnn":
        mean, std = compute_channel_stats(train_items)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        train_ds = ImageDataset(train_items, transform=transform)
        val_ds = ImageDataset(val_items, transform=transform)

        gen = torch.Generator().manual_seed(42)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

        torch.manual_seed(42)
        model = SimpleCNN(10)
        run_name = "simplecnn"
        lr = 0.001
        max_epochs = 30
        best_cb = BestModel(monitor="val_loss", mode="min")
        early_cb = EarlyStopping(monitor="val_loss", mode="min", patience=3)
        callbacks = [best_cb, early_cb]

    elif args.model == "resnet":
        transform = WEIGHTS.transforms()
        train_ds = ImageDataset(train_items, transform=transform)
        val_ds = ImageDataset(val_items, transform=transform)

        gen = torch.Generator().manual_seed(42)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

        torch.manual_seed(42)
        model = PretrainedResNet(10)
        best_cb = BestModel(monitor="val_loss", mode="min")
        callbacks = [best_cb]

        if not args.finetune:
            run_name = "resnet-frozen"
            lr = 0.001
            max_epochs = 3
        else:
            model.load_state_dict(torch.load("models/resnet-frozen.pt", weights_only=True))
            model.unfreeze()
            run_name = "resnet-finetuned"
            lr = 0.0001
            max_epochs = 2

    n_params = count_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Run: {run_name} | Parametry łącznie: {n_params} | Uczone parametry: {trainable_params}")

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model": run_name,
            "n_params": n_params,
            "trainable_params": trainable_params,
            "lr": lr,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
        })

        def log_fn(metrics, epoch):
            mlflow.log_metrics({
                "train_loss": metrics["train_loss"],
                "val_loss": metrics["val_loss"],
                "val_accuracy": metrics["val_accuracy"],
            }, step=epoch)

        t0 = time.perf_counter()
        epochs_run = fit(
            model,
            train_loader,
            val_loader,
            loss_fn,
            optimizer,
            epochs=max_epochs,
            callbacks=callbacks,
            log=log_fn,
        )
        total_time = time.perf_counter() - t0

        best_cb.restore(model)
        restored_loss, restored_acc = validate(model, val_loader, loss_fn)
        print(f"Najlepsza epoka: {best_cb.best_epoch} | po restore(): val_loss = {restored_loss:.4f}, val_accuracy = {restored_acc:.4f}")

        mlflow.log_metrics({
            "best_epoch": best_cb.best_epoch,
            "stopped_epoch": epochs_run,
            "best_val_loss": restored_loss,
            "best_val_accuracy": restored_acc,
            "total_seconds": total_time,
        })

        if args.model == "resnet":
            Path("models").mkdir(exist_ok=True)
            save_path = "models/resnet-finetuned.pt" if args.finetune else "models/resnet-frozen.pt"
            torch.save(model.state_dict(), save_path)
            print(f"Zapisano model do: {save_path}")


if __name__ == "__main__":
    main()
