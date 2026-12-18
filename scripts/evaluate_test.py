"""Jednorazowa ocena końcowa wybranego modelu (ResNet18 fine-tuned) na zbiorze testowym.

Użycie:
    uv run python scripts/evaluate_test.py
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from mlproject.data.augment import build_transforms
from mlproject.data.dataset import ImageDataset, read_split
from mlproject.models.pretrained import WEIGHTS, PretrainedResNet

CLASS_NAMES = ["chihuahua", "muffin"]


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    total_n = 0
    probs_all, preds_all, y_all = [], [], []

    for x, y in loader:
        logits = model(x)
        loss = loss_fn(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_n += bs

        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
        probs_all.append(probs.numpy())
        preds_all.append(preds.numpy())
        y_all.append(y.numpy())

    y_true = np.concatenate(y_all)
    y_pred = np.concatenate(preds_all)
    y_prob = np.concatenate(probs_all)

    return {
        "loss": float(total_loss / total_n),
        "accuracy": float((y_true == y_pred).mean()),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("project-chihuahua-muffin")

    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    splits_dir = Path(params["data"]["splits"])
    test_items = read_split(splits_dir / "test.csv")

    _, test_tf = build_transforms(
        size=224,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        augment_mode="none",
        use_imagenet_weights=True,
        weights_transforms=WEIGHTS.transforms(),
    )
    test_loader = DataLoader(
        ImageDataset(test_items, transform=test_tf),
        batch_size=params["resnet_finetuned"]["batch_size"],
        shuffle=False,
        num_workers=params.get("workers", 4),
    )

    model = PretrainedResNet(n_classes=2)
    model.load_state_dict(torch.load(params["resnet_finetuned"]["out_model"], weights_only=True))
    loss_fn = nn.CrossEntropyLoss()

    res = evaluate(model, test_loader, loss_fn)
    n_errors = int((res["y_true"] != res["y_pred"]).sum())

    out_dir = Path("report/w10_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    cm_path = out_dir / "confusion_matrix_test.png"

    cm = confusion_matrix(res["y_true"], res["y_pred"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Macierz pomyłek — TEST (ResNet18 fine-tuned)")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)

    with open("metrics/resnet_finetuned.json", encoding="utf-8") as f:
        val_metrics = json.load(f)

    summary = {
        "model": "resnet_finetuned",
        "test_samples": len(test_items),
        "test_errors": n_errors,
        "test_loss": round(res["loss"], 4),
        "test_accuracy": round(res["accuracy"], 4),
        "test_f1_macro": round(res["f1_macro"], 4),
        "test_precision_macro": round(res["precision_macro"], 4),
        "test_recall_macro": round(res["recall_macro"], 4),
        "test_roc_auc": round(res["roc_auc"], 4),
        "val_accuracy_ref": val_metrics["best_val_accuracy"],
        "val_f1_macro_ref": val_metrics["val_f1_macro"],
    }

    with mlflow.start_run(run_name="final-test-evaluation") as run:
        summary["run_id"] = run.info.run_id
        mlflow.log_params({"model": "resnet_finetuned", "split": "test"})
        mlflow.log_metrics({
            k: v for k, v in summary.items()
            if isinstance(v, (int, float))
        })
        mlflow.log_artifact(str(cm_path))

    out_metrics = Path("metrics/test_eval.json")
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== OCENA KOŃCOWA NA ZBIORZE TESTOWYM ===")
    print(f"run_id:        {summary['run_id']}")
    print(f"Błędy:         {n_errors}/{len(test_items)}")
    print(f"Test loss:     {summary['test_loss']:.4f}")
    print(f"Test accuracy: {summary['test_accuracy']:.4f} (walidacja: {summary['val_accuracy_ref']:.4f})")
    print(f"Test F1-macro: {summary['test_f1_macro']:.4f} (walidacja: {summary['val_f1_macro_ref']:.4f})")
    print(f"Test ROC-AUC:  {summary['test_roc_auc']:.4f}")
    print(f"Zapisano:      {out_metrics} oraz {cm_path}")


if __name__ == "__main__":
    main()
