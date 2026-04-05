"""
training/dataset.py
────────────────────
PyTorch Dataset classes + data augmentation for MRI segmentation.

Supports
────────
  • NumpySliceDataset   – loads pre-processed (D, H, W) volumes from .npy files
  • MRISegmentDataset  – slice-by-slice 2-D dataset with albumentations augmentation
  • get_dataloaders()  – returns train / val / test DataLoader objects
"""

import os
import glob
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation pipelines
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transforms(image_size: Tuple[int, int] = (256, 256), cfg: Dict = None) -> A.Compose:
    """
    Albumentations pipeline for training slices.
    Applies spatial + intensity augmentations while keeping image/mask in sync.
    """
    aug_cfg = (cfg or {}).get("augmentation", {})
    transforms = [
        A.Resize(image_size[0], image_size[1]),
        A.HorizontalFlip(p=aug_cfg.get("horizontal_flip", 0.5)),
        A.VerticalFlip(p=aug_cfg.get("vertical_flip", 0.3)),
        A.Rotate(
            limit=aug_cfg.get("rotation_limit", 30),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.5,
        ),
        A.ElasticTransform(
            alpha=aug_cfg.get("elastic_alpha", 120),
            sigma=aug_cfg.get("elastic_sigma", 6),
            p=0.3,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=aug_cfg.get("brightness_limit", 0.2),
            contrast_limit=aug_cfg.get("contrast_limit", 0.2),
            p=0.4,
        ),
        A.GaussNoise(var_limit=aug_cfg.get("gaussian_noise_var", 0.01), p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.1, rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT_101, p=0.3,
        ),
        ToTensorV2(),
    ]
    return A.Compose(transforms)


def get_val_transforms(image_size: Tuple[int, int] = (256, 256)) -> A.Compose:
    """Minimal transforms for validation – resize only."""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class MRISegmentDataset(Dataset):
    """
    Slice-based 2-D MRI segmentation dataset.

    Each item is one (image, mask) pair corresponding to a single axial slice.

    Folder layout expected
    ──────────────────────
    processed_dir/
        images/
            patient_001_slice_000.npy   # (H, W) float32, range [0, 1]
            patient_001_slice_001.npy
            ...
        masks/
            patient_001_slice_000.npy   # (H, W) uint8,   values {0, 1}
            ...

    Parameters
    ----------
    image_dir   : path to the images/ sub-folder
    mask_dir    : path to the masks/  sub-folder (optional; None for inference)
    transform   : Albumentations Compose pipeline
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: Optional[str] = None,
        transform: Optional[A.Compose] = None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir) if mask_dir else None
        self.transform = transform

        self.image_paths: List[Path] = sorted(self.image_dir.glob("*.npy"))
        if not self.image_paths:
            raise FileNotFoundError(f"No .npy images found in {image_dir}")

        logger.info(f"Dataset loaded: {len(self.image_paths)} slices from {image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path = self.image_paths[idx]
        image    = np.load(img_path).astype(np.float32)     # (H, W)

        mask = None
        if self.mask_dir is not None:
            mask_path = self.mask_dir / img_path.name
            if mask_path.exists():
                mask = np.load(mask_path).astype(np.float32)
            else:
                mask = np.zeros_like(image, dtype=np.float32)

        # Albumentations expects (H, W, C) for images
        image = image[:, :, np.newaxis]   # (H, W, 1)

        if self.transform:
            if mask is not None:
                transformed = self.transform(image=image, mask=mask)
                image = transformed["image"]   # (1, H, W) tensor
                mask  = transformed["mask"]    # (H, W) tensor
            else:
                transformed = self.transform(image=image)
                image = transformed["image"]

        # Ensure correct dtypes
        if isinstance(image, torch.Tensor):
            image = image.float()
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        if mask is not None:
            if isinstance(mask, torch.Tensor):
                mask = mask.unsqueeze(0).float()          # (1, H, W)
            else:
                mask = torch.from_numpy(mask).unsqueeze(0).float()

        result = {"image": image, "image_path": str(img_path)}
        if mask is not None:
            result["mask"] = mask
        return result


class InferenceDataset(Dataset):
    """
    Lightweight dataset for inference on raw MRI volume slices.
    Accepts a pre-processed (D, H, W) NumPy volume.
    """

    def __init__(self, volume: np.ndarray, transform: Optional[A.Compose] = None):
        self.volume    = volume.astype(np.float32)   # (D, H, W)
        self.transform = transform or get_val_transforms()

    def __len__(self) -> int:
        return self.volume.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        slc   = self.volume[idx][:, :, np.newaxis]   # (H, W, 1)
        out   = self.transform(image=slc)
        image = out["image"].float()                  # (1, H, W)
        return image


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    image_dir: str,
    mask_dir: Optional[str],
    cfg: Dict,
    image_size: Tuple[int, int] = (256, 256),
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / validation / test DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    train_cfg = cfg.get("training", {})
    train_split = train_cfg.get("train_split", 0.8)
    val_split   = train_cfg.get("val_split",   0.1)
    batch_size  = train_cfg.get("batch_size",  4)
    num_workers = train_cfg.get("num_workers", 4)
    seed        = train_cfg.get("seed",        42)

    # Full dataset (no augmentation yet – handled in subset wrappers)
    full_dataset = MRISegmentDataset(
        image_dir = image_dir,
        mask_dir  = mask_dir,
        transform = None,   # transforms applied per split below
    )

    n_total = len(full_dataset)
    n_train = int(n_total * train_split)
    n_val   = int(n_total * val_split)
    n_test  = n_total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # Apply appropriate transforms by wrapping in TransformSubset
    train_ds = _TransformSubset(train_ds, get_train_transforms(image_size, cfg))
    val_ds   = _TransformSubset(val_ds,   get_val_transforms(image_size))
    test_ds  = _TransformSubset(test_ds,  get_val_transforms(image_size))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    logger.info(f"Splits → train: {n_train} | val: {n_val} | test: {n_test}")
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Helper: subset wrapper that applies a transform
# ─────────────────────────────────────────────────────────────────────────────

class _TransformSubset(Dataset):
    """Wrap a Subset and apply a different transform to each split."""

    def __init__(self, subset, transform: A.Compose):
        self.subset    = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> Dict:
        item  = self.subset[idx]
        image = item["image"]
        mask  = item.get("mask", None)

        # Convert back to numpy for albumentations
        if isinstance(image, torch.Tensor):
            image_np = image.squeeze(0).numpy()[:, :, np.newaxis]
        else:
            image_np = image

        if self.transform:
            if mask is not None:
                mask_np = mask.squeeze(0).numpy() if isinstance(mask, torch.Tensor) else mask
                t = self.transform(image=image_np, mask=mask_np)
                image = t["image"].float()
                mask  = t["mask"].unsqueeze(0).float()
            else:
                t     = self.transform(image=image_np)
                image = t["image"].float()

        result = {"image": image, "image_path": item.get("image_path", "")}
        if mask is not None:
            result["mask"] = mask
        return result
