"""
inference/segmentor.py
───────────────────────
Inference pipeline:
  1. Load a trained Attention U-Net checkpoint
  2. Preprocess a raw DICOM volume (or .npy)
  3. Run slice-by-slice inference
  4. Post-process mask (threshold → morphological clean-up)
  5. Compute fibroid measurements (area, volume, centroid, bounding box)
  6. Generate overlay images
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import cv2
from scipy import ndimage

from models.attention_unet import AttentionUNet
from preprocessing.preprocessor import MRIPreprocessor
from training.dataset import InferenceDataset
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Segmentor class
# ─────────────────────────────────────────────────────────────────────────────

class FibroidSegmentor:
    """
    End-to-end inference wrapper.

    Usage
    -----
    segmentor = FibroidSegmentor.from_checkpoint("models/checkpoints/attention_unet_best.pth")
    result    = segmentor.run(volume, metadata)
    """

    def __init__(
        self,
        model:         torch.nn.Module,
        device:        str,
        preprocessor:  MRIPreprocessor,
        threshold:     float = 0.5,
        batch_size:    int   = 8,
    ):
        self.model        = model.to(device).eval()
        self.device       = device
        self.preprocessor = preprocessor
        self.threshold    = threshold
        self.batch_size   = batch_size

    # ── Factory ───────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = None,
        cfg: Dict = None,
    ) -> "FibroidSegmentor":
        """Load a trained model from a .pth checkpoint file."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        ckpt = torch.load(checkpoint_path, map_location=device)
        saved_cfg = ckpt.get("config", cfg or {})

        # Build model
        m_cfg = saved_cfg.get("model", {})
        model = AttentionUNet(
            in_channels  = m_cfg.get("in_channels",  1),
            out_channels = m_cfg.get("out_channels", 1),
            features     = m_cfg.get("features",     [64, 128, 256, 512]),
            dropout      = 0.0,   # no dropout at inference
        )
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded checkpoint from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")

        # Build preprocessor
        pp_cfg = saved_cfg.get("preprocessing", {})
        preprocessor = MRIPreprocessor(
            target_size      = tuple(pp_cfg.get("target_size", [256, 256])),
            target_depth     = pp_cfg.get("target_depth", 64),
            normalize_method = pp_cfg.get("normalize_method", "z_score"),
            clip_percentile  = tuple(pp_cfg.get("clip_percentile", [1, 99])),
            apply_denoise    = pp_cfg.get("apply_denoise", True),
        )
        infer_cfg = saved_cfg.get("inference", {})
        return cls(
            model        = model,
            device       = device,
            preprocessor = preprocessor,
            threshold    = infer_cfg.get("threshold", 0.5),
            batch_size   = infer_cfg.get("batch_size", 8),
        )

    # ── Main entry-point ──────────────────────────────────────────────────

    def run(
        self,
        volume:    np.ndarray,
        metadata:  Dict,
    ) -> Dict:
        """
        Full inference on a (D, H, W) raw MRI volume.

        Returns
        -------
        dict with keys:
          volume_processed  : (D, H, W)  preprocessed image
          prob_map          : (D, H, W)  probability map [0,1]
          mask              : (D, H, W)  binary mask {0,1}
          measurements      : dict of fibroid statistics
          overlay_frames    : list of BGR images (one per slice)
        """
        logger.info(f"Running inference on volume {volume.shape}")

        # ── 1. Preprocess ─────────────────────────────────────────────
        volume_proc, _ = self.preprocessor.preprocess_volume(volume)  # (D, H, W)

        # ── 2. Predict slice-by-slice ─────────────────────────────────
        prob_map = self._predict_volume(volume_proc)   # (D, H, W)

        # ── 3. Post-process ───────────────────────────────────────────
        mask = self._postprocess(prob_map)

        # ── 4. Measurements ───────────────────────────────────────────
        measurements = compute_fibroid_measurements(mask, metadata)

        # ── 5. Overlay images ─────────────────────────────────────────
        overlay_frames = generate_overlays(volume_proc, mask)

        return {
            "volume_processed": volume_proc,
            "prob_map":         prob_map,
            "mask":             mask,
            "measurements":     measurements,
            "overlay_frames":   overlay_frames,
        }

    # ── Private helpers ───────────────────────────────────────────────────

    @torch.no_grad()
    def _predict_volume(self, volume: np.ndarray) -> np.ndarray:
        """Run model on all slices; return probability map (D, H, W)."""
        dataset = InferenceDataset(volume)
        loader  = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        probs_list = []

        for batch in loader:
            images = batch.to(self.device)
            logits = self.model(images)
            probs  = torch.sigmoid(logits).cpu().numpy()   # (B, 1, H, W)
            probs_list.append(probs[:, 0])                 # (B, H, W)

        return np.concatenate(probs_list, axis=0)          # (D, H, W)

    def _postprocess(self, prob_map: np.ndarray) -> np.ndarray:
        """Threshold → morphological clean-up → connected-component filter."""
        binary = (prob_map > self.threshold).astype(np.uint8)

        # Morphological operations slice-by-slice
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = np.empty_like(binary)
        for i, slc in enumerate(binary):
            slc = cv2.morphologyEx(slc, cv2.MORPH_CLOSE, kernel, iterations=2)
            slc = cv2.morphologyEx(slc, cv2.MORPH_OPEN,  kernel, iterations=1)
            # Remove small noise components (< 100 px)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(slc)
            clean_slc = np.zeros_like(slc)
            for lbl in range(1, num_labels):
                if stats[lbl, cv2.CC_STAT_AREA] >= 100:
                    clean_slc[labels == lbl] = 1
            cleaned[i] = clean_slc

        return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Fibroid Measurements
# ─────────────────────────────────────────────────────────────────────────────

def compute_fibroid_measurements(mask: np.ndarray, metadata: Dict) -> Dict:
    """
    Compute fibroid statistics from a binary 3-D mask.

    Parameters
    ----------
    mask     : (D, H, W) uint8 binary mask
    metadata : dict with 'spacing' key → (x_mm, y_mm, z_mm)

    Returns
    -------
    dict with:
      fibroid_count     : number of distinct fibroids
      total_voxels      : total masked voxels
      total_volume_mm3  : total fibroid volume in mm³
      total_volume_cm3  : total fibroid volume in cm³
      per_fibroid       : list of per-lesion statistics
      slices_affected   : which slice indices contain fibroids
      centroid_3d       : (D, H, W) centroid of the largest fibroid
    """
    spacing = metadata.get("spacing", (1.0, 1.0, 1.0))
    voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]

    # 3-D connected components
    labeled, n_components = ndimage.label(mask)

    fibroids = []
    for lbl in range(1, n_components + 1):
        component_mask = (labeled == lbl)
        voxels = int(component_mask.sum())
        if voxels < 10:    # skip tiny noise
            continue

        vol_mm3 = voxels * voxel_vol_mm3
        vol_cm3 = vol_mm3 / 1000.0

        # Bounding box
        coords = np.argwhere(component_mask)
        z_min, y_min, x_min = coords.min(axis=0)
        z_max, y_max, x_max = coords.max(axis=0)

        # Centroid
        centroid = ndimage.center_of_mass(component_mask)

        # Max cross-sectional area (per slice)
        areas_per_slice = component_mask.sum(axis=(1, 2))
        max_area_slice  = int(np.argmax(areas_per_slice))
        max_area_mm2    = float(areas_per_slice[max_area_slice]) * spacing[0] * spacing[1]

        # Approximate diameter (sphere equiv)
        diameter_mm = (6 * vol_mm3 / np.pi) ** (1 / 3)

        fibroids.append({
            "id":               lbl,
            "voxel_count":      voxels,
            "volume_mm3":       round(vol_mm3, 2),
            "volume_cm3":       round(vol_cm3, 4),
            "diameter_mm":      round(diameter_mm, 2),
            "max_area_mm2":     round(max_area_mm2, 2),
            "centroid":         tuple(round(c, 1) for c in centroid),
            "bbox":             {
                "z": (int(z_min), int(z_max)),
                "y": (int(y_min), int(y_max)),
                "x": (int(x_min), int(x_max)),
            },
            "slices":           [i for i in range(mask.shape[0]) if areas_per_slice[i] > 0],
        })

    # Sort by volume descending
    fibroids.sort(key=lambda f: f["volume_mm3"], reverse=True)

    total_voxels = int(mask.sum())
    total_vol_mm3 = total_voxels * voxel_vol_mm3
    slices_affected = sorted({
        i for f in fibroids for i in f["slices"]
    })

    return {
        "fibroid_count":    len(fibroids),
        "total_voxels":     total_voxels,
        "total_volume_mm3": round(total_vol_mm3, 2),
        "total_volume_cm3": round(total_vol_mm3 / 1000.0, 4),
        "per_fibroid":      fibroids,
        "slices_affected":  slices_affected,
        "centroid_3d":      fibroids[0]["centroid"] if fibroids else None,
        "spacing_mm":       spacing,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Overlay generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_overlays(
    volume: np.ndarray,
    mask:   np.ndarray,
    alpha:  float = 0.4,
    color:  Tuple = (0, 0, 255),  # BGR red
) -> list:
    """
    Generate BGR overlay images (one per axial slice).

    Parameters
    ----------
    volume : (D, H, W) float [0,1]
    mask   : (D, H, W) uint8 {0,1}
    alpha  : mask blend transparency
    color  : BGR colour for the fibroid region

    Returns
    -------
    List of (H, W, 3) uint8 BGR images.
    """
    overlays = []
    for i in range(volume.shape[0]):
        slc  = (volume[i] * 255).astype(np.uint8)
        bgr  = cv2.cvtColor(slc, cv2.COLOR_GRAY2BGR)

        if mask[i].any():
            overlay = bgr.copy()
            overlay[mask[i] == 1] = color
            bgr = cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0)

            # Contour
            contours, _ = cv2.findContours(
                mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(bgr, contours, -1, (0, 255, 0), 1)  # green outline

        overlays.append(bgr)
    return overlays
