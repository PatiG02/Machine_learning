"""Analiza W10: macierz pomyłek, najpewniejsze błędy, Grad-CAM oraz rejestracja modelu w MLflow.

Użycie:
    uv run python scripts/analyze_w10.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from mlflow import MlflowClient
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from mlproject.data.augment import build_transforms
from mlproject.data.dataset import ImageDataset, read_split
from mlproject.models.cnn import SimpleCNN
from mlproject.models.pretrained import WEIGHTS, PretrainedResNet

CLASS_NAMES = ["chihuahua", "muffin"]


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
def predict_all(model, items, transform, batch_size=64):
    model.eval()
    ds = ImageDataset(items, transform=transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    all_probs, all_preds, all_targets = [], [], []
    for x, y in loader:
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_probs.append(probs.numpy())
        all_preds.append(preds.numpy())
        all_targets.append(y.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds), np.concatenate(all_probs)


def save_confusion_matrix(y_true, y_pred, title: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_top_errors(items, y_true, y_pred, probs, title: str, out_path: Path, max_items=8):
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        print(f"[{title}] Brak błędów na zbiorze walidacyjnym!")
        return False

    # Sortuj malejąco po pewności błędnej predykcji
    confidences = probs[wrong_idx, y_pred[wrong_idx]]
    order = wrong_idx[np.argsort(-confidences)][:max_items]

    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.9 * rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, idx in zip(axes, order):
        path, _ = items[idx]
        img = Image.open(path).convert("RGB").resize((128, 128))
        ax.imshow(img)
        conf = probs[idx, y_pred[idx]]
        ax.set_title(
            f"Prawda: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]} ({conf:.2f})",
            fontsize=9,
            color="crimson",
        )
        ax.axis("off")

    for ax in axes[len(order):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def grad_cam(model, target_layer, x_tensor, class_idx=None):
    activations = []
    gradients = []

    def fwd_hook(_, __, out):
        activations.append(out.detach())

    def bwd_hook(_, __, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    model.zero_grad()
    logits = model(x_tensor)
    if class_idx is None:
        class_idx = int(logits.argmax(dim=1).item())
    score = logits[0, class_idx]
    score.backward()

    h1.remove()
    h2.remove()

    act = activations[0][0]   # (C, H, W)
    grad = gradients[0][0]    # (C, H, W)
    weights = grad.mean(dim=(1, 2))
    cam = (weights[:, None, None] * act).sum(dim=0)
    cam = F.relu(cam)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.numpy(), class_idx


def overlay_cam(pil_img, cam, size=224):
    base = np.array(pil_img.resize((size, size)), dtype=np.float32) / 255.0
    cam_t = torch.tensor(cam, dtype=torch.float32)[None, None, :, :]
    cam_up = F.interpolate(cam_t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    heatmap = plt.get_cmap("jet")(cam_up)[..., :3]
    blended = (0.55 * base + 0.45 * heatmap).clip(0, 1)
    return blended


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("project-chihuahua-muffin")
    client = MlflowClient()

    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    splits_dir = Path(params["data"]["splits"])
    train_items = read_split(splits_dir / "train.csv")
    val_items = read_split(splits_dir / "val.csv")

    out_dir = Path("report/w10_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Załadowanie SimpleCNN (cnn_aug)
    cnn_cfg = params["cnn_aug"]
    mean, std = compute_channel_stats(train_items, size=cnn_cfg["size"])
    _, cnn_val_tf = build_transforms(size=cnn_cfg["size"], mean=mean, std=std, augment_mode="none")
    cnn = SimpleCNN(
        n_classes=2,
        channels=tuple(cnn_cfg["channels"]),
        hidden=cnn_cfg["hidden"],
        size=cnn_cfg["size"],
        dropout=cnn_cfg["dropout"],
        batch_norm=cnn_cfg["batch_norm"],
    )
    cnn.load_state_dict(torch.load(cnn_cfg["out_model"], weights_only=True))

    # 2. Załadowanie ResNet18 (resnet_finetuned)
    res_cfg = params["resnet_finetuned"]
    _, res_val_tf = build_transforms(
        size=224,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        augment_mode="none",
        use_imagenet_weights=True,
        weights_transforms=WEIGHTS.transforms(),
    )
    resnet = PretrainedResNet(n_classes=2)
    resnet.load_state_dict(torch.load(res_cfg["out_model"], weights_only=True))
    resnet.unfreeze()

    # Predykcje na zbiorze walidacyjnym
    y_true, cnn_pred, cnn_probs = predict_all(cnn, val_items, cnn_val_tf)
    _, res_pred, res_probs = predict_all(resnet, val_items, res_val_tf)

    print(f"Błędy na walidacji: SimpleCNN={int((y_true != cnn_pred).sum())}/{len(y_true)} | "
          f"ResNet18={int((y_true != res_pred).sum())}/{len(y_true)}")

    # Macierze pomyłek i najpewniejsze błędy
    cm_cnn_path = out_dir / "confusion_matrix_cnn_aug.png"
    err_cnn_path = out_dir / "top_errors_cnn_aug.png"
    save_confusion_matrix(y_true, cnn_pred, "Macierz pomyłek — SimpleCNN (aug)", cm_cnn_path)
    has_err_cnn = save_top_errors(val_items, y_true, cnn_pred, cnn_probs, "Najpewniejsze błędy — SimpleCNN (aug)", err_cnn_path)

    cm_res_path = out_dir / "confusion_matrix_resnet_finetuned.png"
    err_res_path = out_dir / "top_errors_resnet_finetuned.png"
    save_confusion_matrix(y_true, res_pred, "Macierz pomyłek — ResNet18 (fine-tuned)", cm_res_path)
    has_err_res = save_top_errors(val_items, y_true, res_pred, res_probs, "Najpewniejsze błędy — ResNet18 (fine-tuned)", err_res_path)

    # Grad-CAM na 4 tych samych zdjęciach (2 chihuahua, 2 muffin)
    sample_indices = []
    for cls in [0, 1]:
        cls_idx = [i for i, (_, lbl) in enumerate(val_items) if lbl == cls][:2]
        sample_indices.extend(cls_idx)

    # Ostatnia warstwa Conv2d w SimpleCNN i ostatni blok konwolucyjny w ResNet18
    cnn_target_layer = [m for m in cnn.features if isinstance(m, torch.nn.Conv2d)][-1]
    res_target_layer = resnet.net.layer4[-1]

    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(9, 2.8 * len(sample_indices)))
    for row, idx in enumerate(sample_indices):
        path, lbl = val_items[idx]
        pil = Image.open(path).convert("RGB")

        x_cnn = cnn_val_tf(pil).unsqueeze(0)
        cam_cnn, p_cnn = grad_cam(cnn, cnn_target_layer, x_cnn)

        x_res = res_val_tf(pil).unsqueeze(0)
        cam_res, p_res = grad_cam(resnet, res_target_layer, x_res)

        axes[row, 0].imshow(pil.resize((224, 224)))
        axes[row, 0].set_title(f"Oryginał ({CLASS_NAMES[lbl]})", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(overlay_cam(pil, cam_cnn, size=224))
        axes[row, 1].set_title(f"SimpleCNN Grad-CAM\npred: {CLASS_NAMES[p_cnn]}", fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(overlay_cam(pil, cam_res, size=224))
        axes[row, 2].set_title(f"ResNet18 Grad-CAM\npred: {CLASS_NAMES[p_res]}", fontsize=9)
        axes[row, 2].axis("off")

    plt.tight_layout()
    gradcam_path = out_dir / "gradcam_comparison.png"
    plt.savefig(gradcam_path, dpi=150)
    plt.close(fig)
    print(f"Zapisano wizualizacje w: {out_dir}/")

    # Zapisanie artefaktów w MLflow oraz rejestracja wybranego modelu z aliasem 'champion'
    with mlflow.start_run(run_name="w10-analysis-and-registry") as run:
        mlflow.log_artifact(str(cm_cnn_path), artifact_path="cnn_aug")
        if has_err_cnn:
            mlflow.log_artifact(str(err_cnn_path), artifact_path="cnn_aug")
        mlflow.log_artifact(str(cm_res_path), artifact_path="resnet_finetuned")
        if has_err_res:
            mlflow.log_artifact(str(err_res_path), artifact_path="resnet_finetuned")
        mlflow.log_artifact(str(gradcam_path), artifact_path="gradcam")

        model_info = mlflow.pytorch.log_model(
            pytorch_model=resnet,
            name="model",
            serialization_format="pickle",
            registered_model_name="chihuahua-muffin-classifier",
        )
        print(f"Zarejestrowano model: {model_info.model_uri} | run_id={run.info.run_id}")

    # Nadanie aliasu 'champion' najnowszej wersji zarejestrowanego modelu
    versions = client.search_model_versions("name='chihuahua-muffin-classifier'")
    latest_ver = max(int(v.version) for v in versions)
    client.set_registered_model_alias("chihuahua-muffin-classifier", "champion", str(latest_ver))
    print(f"Nadano alias 'champion' modelowi 'chihuahua-muffin-classifier' (wersja {latest_ver})!")


if __name__ == "__main__":
    main()
