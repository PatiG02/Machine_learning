"""Generuje siatkę podglądową obrazów przed i po augmentacji (W8, zad. 2)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import torch
from PIL import Image

from mlproject.data.augment import build_transforms
from mlproject.data.dataset import read_split

CLASS_NAMES = {0: "chihuahua", 1: "muffin"}


def main():
    train_items = read_split(Path("data/chihuahua_muffin/splits/train.csv"))
    samples = [train_items[0], train_items[1], train_items[2], train_items[3]]

    mean = [0.5, 0.5, 0.5]
    std = [0.25, 0.25, 0.25]
    train_tf, _ = build_transforms(size=96, mean=mean, std=std, augment_mode="chihuahua_muffin")

    fig, axes = plt.subplots(len(samples), 4, figsize=(10, 2.5 * len(samples)))
    torch.manual_seed(42)

    for row_idx, (path, label) in enumerate(samples):
        orig = Image.open(path).convert("RGB").resize((96, 96))
        axes[row_idx, 0].imshow(orig)
        axes[row_idx, 0].set_title(f"Oryginał ({CLASS_NAMES[label]})", fontsize=9)
        axes[row_idx, 0].axis("off")

        for col_idx in range(1, 4):
            tensor_img = train_tf(Image.open(path).convert("RGB"))
            img_vis = tensor_img.permute(1, 2, 0).numpy()
            img_vis = (img_vis * std + mean).clip(0, 1)
            axes[row_idx, col_idx].imshow(img_vis)
            axes[row_idx, col_idx].set_title(f"Aug #{col_idx}", fontsize=9)
            axes[row_idx, col_idx].axis("off")

    plt.tight_layout()
    out_path = Path("report/augment_preview.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Zapisano podgląd augmentacji do: {out_path}")


if __name__ == "__main__":
    main()
