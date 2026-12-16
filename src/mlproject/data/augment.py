"""Moduł augmentacji obrazów dla projektu Chihuahua vs Muffin (W8)."""

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torchvision import transforms


class AlbumentationsWrapper:
    """Adapter pozwalający przekazać potok Albumentations do ImageDataset (oczekującego transform(PIL.Image))."""

    def __init__(self, pipeline: A.Compose):
        self.pipeline = pipeline

    def __call__(self, pil_img):
        img_np = np.array(pil_img)
        augmented = self.pipeline(image=img_np)
        return augmented["image"]


def build_transforms(
    size: int,
    mean: list[float],
    std: list[float],
    augment_mode: str = "none",
    use_imagenet_weights: bool = False,
    weights_transforms=None,
):
    """Zwraca krotkę (train_transform, val_transform).

    Augmentacja jest stosowana WYŁĄCZNIE do zbioru treningowego (train_transform).
    Zbiór walidacyjny i testowy dostają wyłącznie deterministyczne skalowanie i normalizację.
    """
    if use_imagenet_weights and weights_transforms is not None:
        val_tf = weights_transforms
        if augment_mode == "none":
            return val_tf, val_tf

        # Dla ResNet18: najpierw augmentacja na PIL.Image, potem standardowy preprocessing ImageNet
        pil_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            weights_transforms,
        ])
        return pil_aug, val_tf

    val_pipeline = A.Compose([
        A.Resize(height=size, width=size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    if augment_mode == "none":
        train_pipeline = val_pipeline
    elif augment_mode == "chihuahua_muffin":
        train_pipeline = A.Compose([
            A.Resize(height=size, width=size),
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.7),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        raise ValueError(f"Nieznany tryb augmentacji: {augment_mode}")

    return AlbumentationsWrapper(train_pipeline), AlbumentationsWrapper(val_pipeline)
