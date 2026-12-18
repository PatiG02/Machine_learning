"""Uruchamia dodatkowe ziarno losowe (seed=123) dla cnn_aug i resnet_finetuned
oraz liczy średnią i odchylenie standardowe z seed=42 (metrics/*.json) i seed=123.

Użycie:
    uv run python scripts/run_seed_spread.py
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
from mlproject.models.pretrained import WEIGHTS, PretrainedResNet
from mlproject.training.callbacks import BestModel, EarlyStopping
from mlproject.training.fit import fit, validate

EXTRA_SEED = 123


def compute_channel_stats(train_items, size: int):
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    loader = DataLoader(ImageDataset(train_items, transform=tf), batch_size=128, shuffle=False, num_workers=4)
    n_pixels, c_sum, c_sq = 0, torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for images, _ in loader:
        b, _, h, w = images.shape
        d = images.to(torch.float64)
        c_sum += d.sum(dim=(0, 2, 3))
        c_sq += (d ** 2).sum(dim=(0, 2, 3))
        n_pixels += b * h * w
    mean = c_sum / n_pixels
    std = torch.sqrt(c_sq / n_pixels - mean ** 2)
    return mean.to(torch.float32).tolist(), std.to(torch.float32).tolist()


@torch.no_grad()
def eval_metrics(model, loader, loss_fn):
    val_loss, val_acc = validate(model, loader, loss_fn)
    model.eval()
    probs_all, preds_all, y_all = [], [], []
    for x, y in loader:
        logits = model(x)
        probs_all.append(torch.softmax(logits, dim=1)[:, 1].numpy())
        preds_all.append(logits.argmax(dim=1).numpy())
        y_all.append(y.numpy())
    y_true = np.concatenate(y_all)
    y_pred = np.concatenate(preds_all)
    y_prob = np.concatenate(probs_all)
    return (
        float(val_loss),
        float(val_acc),
        float(f1_score(y_true, y_pred, average="macro")),
        float(roc_auc_score(y_true, y_prob)),
    )


def train_one(stage_name, cfg, train_items, val_items, workers, seed, start_from=None):
    if cfg["model"] == "resnet":
        train_tf, val_tf = build_transforms(
            size=224,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            augment_mode=cfg.get("augment", "none"),
            use_imagenet_weights=True,
            weights_transforms=WEIGHTS.transforms(),
        )
    else:
        mean, std = compute_channel_stats(train_items, size=cfg["size"])
        train_tf, val_tf = build_transforms(
            size=cfg["size"],
            mean=mean,
            std=std,
            augment_mode=cfg.get("augment", "none"),
            use_imagenet_weights=False,
        )

    train_loader = DataLoader(
        ImageDataset(train_items, transform=train_tf),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
    )
    val_loader = DataLoader(
        ImageDataset(val_items, transform=val_tf),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=workers,
    )

    torch.manual_seed(seed)
    if cfg["model"] == "cnn":
        model = SimpleCNN(
            n_classes=2,
            channels=tuple(cfg["channels"]),
            hidden=cfg["hidden"],
            size=cfg["size"],
            dropout=cfg["dropout"],
            batch_norm=cfg["batch_norm"],
        )
    else:
        model = PretrainedResNet(n_classes=2)
        if start_from:
            model.load_state_dict(torch.load(start_from, weights_only=True))
            model.unfreeze()

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    best_cb = BestModel(monitor="val_loss", mode="min")
    early_cb = EarlyStopping(monitor="val_loss", mode="min", patience=cfg["patience"])

    run_name = f"{stage_name}-seed{seed}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({"stage": stage_name, "seed": seed, "lr": cfg["lr"], "epochs": cfg["epochs"]})

        def log_fn(metrics, epoch):
            mlflow.log_metrics({
                "train_loss": metrics["train_loss"],
                "val_loss": metrics["val_loss"],
                "val_accuracy": metrics["val_accuracy"],
            }, step=epoch)

        t0 = time.perf_counter()
        epochs_run = fit(model, train_loader, val_loader, loss_fn, opt, epochs=cfg["epochs"], callbacks=[best_cb, early_cb], log=log_fn)
        elapsed = time.perf_counter() - t0
        best_cb.restore(model)
        val_loss, val_acc, val_f1, val_auc = eval_metrics(model, val_loader, loss_fn)
        mlflow.log_metrics({
            "best_epoch": int(best_cb.best_epoch),
            "stopped_epoch": int(epochs_run),
            "best_val_loss": round(val_loss, 4),
            "best_val_accuracy": round(val_acc, 4),
            "val_f1_macro": round(val_f1, 4),
            "val_roc_auc": round(val_auc, 4),
            "total_seconds": round(elapsed, 2),
        })
        print(f"[{run_name}] run_id={run.info.run_id} | val_acc={val_acc:.4f}, val_f1={val_f1:.4f}, czas={elapsed:.1f}s")
        return {
            "run_id": run.info.run_id,
            "seed": seed,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "val_auc": val_auc,
            "val_loss": val_loss,
        }


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("project-chihuahua-muffin")

    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    splits_dir = Path(params["data"]["splits"])
    train_items = read_split(splits_dir / "train.csv")
    val_items = read_split(splits_dir / "val.csv")
    workers = params.get("workers", 4)

    # 1. Wczytanie istniejących wyników dla seed=42
    with open("metrics/cnn_aug.json") as f:
        cnn_42 = json.load(f)
    with open("metrics/resnet_finetuned.json") as f:
        res_42 = json.load(f)

    # 2. Uruchomienie seed=123
    cnn_123 = train_one("cnn_aug", params["cnn_aug"], train_items, val_items, workers, EXTRA_SEED)
    res_123 = train_one(
        "resnet_finetuned",
        params["resnet_finetuned"],
        train_items,
        val_items,
        workers,
        EXTRA_SEED,
        start_from=params["resnet_frozen"]["out_model"],
    )

    print("\n=== PODSUMOWANIE ROZRZUTU (seed=42 i seed=123) ===")
    for name, m42, m123 in [("cnn_aug", cnn_42, cnn_123), ("resnet_finetuned", res_42, res_123)]:
        accs = np.array([m42["best_val_accuracy"], m123["val_acc"]])
        f1s = np.array([m42["val_f1_macro"], m123["val_f1"]])
        print(
            f"{name}: val_accuracy = {accs.mean():.4f} ± {accs.std(ddof=1):.4f} "
            f"| val_f1_macro = {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f} "
            f"| run_ids: {m42['run_id']}, {m123['run_id']}"
        )

    out_path = Path("metrics/seed_spread_w10.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cnn_aug": [cnn_42, cnn_123], "resnet_finetuned": [res_42, res_123]}, f, indent=2)
    print(f"Zapisano wyniki rozrzutu do: {out_path}")


if __name__ == "__main__":
    main()
