"""Trening modeli projektu Chihuahua vs Muffin sterowany z params.yaml i DVC.

Użycie:
    uv run python scripts/train.py mlp
    uv run python scripts/train.py cnn_no_aug
    uv run python scripts/train.py cnn_aug
    uv run python scripts/train.py resnet_frozen
    uv run python scripts/train.py resnet_finetuned
"""

import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

from mlproject.data.augment import build_transforms
from mlproject.data.dataset import ImageDataset, read_split
from mlproject.models.cnn import SimpleCNN
from mlproject.models.mlp import MLP, count_parameters
from mlproject.models.pretrained import WEIGHTS, PretrainedResNet
from mlproject.training.callbacks import BestModel, EarlyStopping
from mlproject.training.fit import fit, validate


def compute_channel_stats(train_items, size: int):
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    ds = ImageDataset(train_items, transform=tf)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)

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


@torch.no_grad()
def evaluate_extended(model, loader):
    model.eval()
    all_probs = []
    all_preds = []
    all_targets = []
    for x, y in loader:
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
        all_probs.append(probs.numpy())
        all_preds.append(preds.numpy())
        all_targets.append(y.numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    return f1_macro, roc_auc


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Podaj nazwę sekcji z params.yaml, np. python scripts/train.py cnn_aug")
    stage_name = sys.argv[1]

    with open("params.yaml", encoding="utf-8") as f:
        all_params = yaml.safe_load(f)

    cfg = all_params[stage_name]
    data_cfg = all_params["data"]
    workers = all_params.get("workers", 4)

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("project-chihuahua-muffin")

    splits_dir = Path(data_cfg["splits"])
    train_items = read_split(splits_dir / "train.csv")
    val_items = read_split(splits_dir / "val.csv")

    size = cfg.get("size", 64)
    batch_size = cfg["batch_size"]
    seed = cfg["seed"]
    augment_mode = cfg.get("augment", "none")
    model_type = cfg["model"]

    if model_type == "resnet":
        train_tf, val_tf = build_transforms(
            size=224,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            augment_mode=augment_mode,
            use_imagenet_weights=True,
            weights_transforms=WEIGHTS.transforms(),
        )
    else:
        mean, std = compute_channel_stats(train_items, size=size)
        train_tf, val_tf = build_transforms(
            size=size,
            mean=mean,
            std=std,
            augment_mode=augment_mode,
            use_imagenet_weights=False,
        )

    train_ds = ImageDataset(train_items, transform=train_tf)
    val_ds = ImageDataset(val_items, transform=val_tf)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    torch.manual_seed(seed)
    if model_type == "mlp":
        model = MLP(in_features=3 * size * size, n_classes=2, hidden=tuple(cfg.get("hidden", [256])))
    elif model_type == "cnn":
        model = SimpleCNN(
            n_classes=2,
            channels=tuple(cfg.get("channels", [16, 32, 64])),
            hidden=cfg.get("hidden", 64),
            size=size,
            dropout=cfg.get("dropout", 0.0),
            batch_norm=cfg.get("batch_norm", False),
        )
    elif model_type == "resnet":
        model = PretrainedResNet(n_classes=2)
        if cfg.get("start_from"):
            model.load_state_dict(torch.load(cfg["start_from"], weights_only=True))
            model.unfreeze()
    else:
        raise ValueError(f"Nieznany model: {model_type}")

    n_params = count_parameters(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{stage_name}] Parametry łącznie: {n_params} | Uczone: {trainable_params} | Augmentacja: {augment_mode}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])

    best_cb = BestModel(monitor="val_loss", mode="min")
    early_cb = EarlyStopping(monitor="val_loss", mode="min", patience=cfg["patience"])
    callbacks = [best_cb, early_cb]

    with mlflow.start_run(run_name=stage_name) as run:
        mlflow.log_params({
            "stage": stage_name,
            **{k: str(v) if isinstance(v, list) else v for k, v in cfg.items()},
            "n_params": n_params,
            "trainable_params": trainable_params,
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
            epochs=cfg["epochs"],
            callbacks=callbacks,
            log=log_fn,
        )
        total_time = time.perf_counter() - t0

        best_cb.restore(model)
        val_loss, val_acc = validate(model, val_loader, loss_fn)
        val_f1, val_auc = evaluate_extended(model, val_loader)

        summary_metrics = {
            "run_id": run.info.run_id,
            "stage": stage_name,
            "best_epoch": int(best_cb.best_epoch),
            "stopped_epoch": int(epochs_run),
            "best_val_loss": round(float(val_loss), 4),
            "best_val_accuracy": round(float(val_acc), 4),
            "val_f1_macro": round(val_f1, 4),
            "val_roc_auc": round(val_auc, 4),
            "total_seconds": round(float(total_time), 2),
        }

        mlflow.log_metrics({
            "best_epoch": summary_metrics["best_epoch"],
            "stopped_epoch": summary_metrics["stopped_epoch"],
            "best_val_loss": summary_metrics["best_val_loss"],
            "best_val_accuracy": summary_metrics["best_val_accuracy"],
            "val_f1_macro": summary_metrics["val_f1_macro"],
            "val_roc_auc": summary_metrics["val_roc_auc"],
            "total_seconds": summary_metrics["total_seconds"],
        })

        out_model = Path(cfg["out_model"])
        out_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_model)

        out_metrics = Path(f"metrics/{stage_name}.json")
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        with open(out_metrics, "w", encoding="utf-8") as f:
            json.dump(summary_metrics, f, indent=2)

        print(
            f"[{stage_name}] Zakończono (run_id={run.info.run_id}): "
            f"val_acc={val_acc:.4f}, val_f1={val_f1:.4f}, val_auc={val_auc:.4f}, czas={total_time:.1f}s"
        )


if __name__ == "__main__":
    main()
