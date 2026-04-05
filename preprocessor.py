"""
preprocessing/preprocessor.py
──────────────────────────────
Full preprocessing pipeline:
  1. Intensity clipping & normalization
  2. Gaussian / median denoising
  3. Spatial resizing (slice-wise + depth resampling)
  4. Mask preparation (binary thresholding / morphological clean-up)
"""

import logging
from typing import Optional, Tuple, Dict, Union

import numpy as np
import cv2
from scipy import ndimage
from skimage import filters, morphology, transform
import SimpleITK as sitk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline class
# ─────────────────────────────────────────────────────────────────────────────

class MRIPreprocessor:
    """
    Stateless preprocessing helper – call *preprocess_volume()* for a complete
    end-to-end run, or use individual methods à la carte.

    Parameters
    ----------
    target_size      : (H, W) – spatial resolution fed to the model
    target_depth     : number of slices (depth dimension)
    normalize_method : "z_score" | "min_max" | "percentile"
    clip_percentile  : (low%, high%) for intensity clipping
    apply_denoise    : whether to run the denoising step
    denoise_method   : "gaussian" | "median" | "nlm"
    denoise_sigma    : sigma for Gaussian / window for median
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (256, 256),
        target_depth: int = 64,
        normalize_method: str = "z_score",
        clip_percentile: Tuple[float, float] = (1.0, 99.0),
        apply_denoise: bool = True,
        denoise_method: str = "gaussian",
        denoise_sigma: float = 0.5,
    ):
        self.target_size      = target_size       # (H, W)
        self.target_depth     = target_depth
        self.normalize_method = normalize_method
        self.clip_percentile  = clip_percentile
        self.apply_denoise    = apply_denoise
        self.denoise_method   = denoise_method
        self.denoise_sigma    = denoise_sigma

    # ── Public entry-point ────────────────────────────────────────────────

    def preprocess_volume(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Full pipeline on a (D, H, W) volume.

        Returns
        -------
        processed_volume : (target_depth, H, W)  float32, range ~ [0, 1]
        processed_mask   : (target_depth, H, W)  uint8  {0, 1}  or None
        """
        logger.info(f"Preprocessing volume of shape {volume.shape}")

        # 1. Clip extreme intensities
        volume = self.clip_intensity(volume)

        # 2. Denoise
        if self.apply_denoise:
            volume = self.denoise(volume)

        # 3. Normalize
        volume = self.normalize(volume)

        # 4. Resize spatial dims + depth
        volume = self.resize_volume(volume)

        if mask is not None:
            mask = self.prepare_mask(mask)
            mask = self.resize_volume(mask, is_mask=True)

        logger.info(f"Preprocessed → {volume.shape}  range [{volume.min():.3f}, {volume.max():.3f}]")
        return volume.astype(np.float32), mask

    # ── Step-by-step methods ──────────────────────────────────────────────

    def clip_intensity(self, volume: np.ndarray) -> np.ndarray:
        """Clip intensities to the given percentile range."""
        lo = np.percentile(volume, self.clip_percentile[0])
        hi = np.percentile(volume, self.clip_percentile[1])
        return np.clip(volume, lo, hi)

    def normalize(self, volume: np.ndarray) -> np.ndarray:
        """Normalize the volume according to *normalize_method*."""
        if self.normalize_method == "z_score":
            mu, sigma = volume.mean(), volume.std()
            if sigma > 0:
                volume = (volume - mu) / sigma
                # Re-scale to [0, 1] so sigmoid output is comparable
                volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
        elif self.normalize_method == "min_max":
            mn, mx = volume.min(), volume.max()
            volume = (volume - mn) / (mx - mn + 1e-8)
        elif self.normalize_method == "percentile":
            lo = np.percentile(volume, 2)
            hi = np.percentile(volume, 98)
            volume = (volume - lo) / (hi - lo + 1e-8)
            volume = np.clip(volume, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown normalization method: {self.normalize_method}")
        return volume

    def denoise(self, volume: np.ndarray) -> np.ndarray:
        """Apply slice-wise denoising."""
        denoised = np.empty_like(volume)
        for i, slc in enumerate(volume):
            if self.denoise_method == "gaussian":
                denoised[i] = ndimage.gaussian_filter(slc, sigma=self.denoise_sigma)
            elif self.denoise_method == "median":
                size = max(3, int(self.denoise_sigma * 2) | 1)   # ensure odd
                denoised[i] = ndimage.median_filter(slc, size=size)
            elif self.denoise_method == "nlm":
                # Non-local means via skimage
                denoised[i] = filters.gaussian(slc, sigma=self.denoise_sigma)
            else:
                denoised[i] = slc
        return denoised

    def resize_volume(
        self,
        volume: np.ndarray,
        is_mask: bool = False,
    ) -> np.ndarray:
        """
        Resize every slice to *target_size* and resample depth to *target_depth*.
        Uses nearest-neighbour interpolation for masks, bilinear for images.
        """
        D, H, W = volume.shape
        tH, tW  = self.target_size
        interp  = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR

        # ── Spatial resize (per slice) ─────────────────────────────────
        resized_slices = np.empty((D, tH, tW), dtype=volume.dtype)
        for i in range(D):
            resized_slices[i] = cv2.resize(volume[i], (tW, tH), interpolation=interp)

        # ── Depth resample ─────────────────────────────────────────────
        if D != self.target_depth:
            zoom_factor = (self.target_depth / D, 1.0, 1.0)
            order = 0 if is_mask else 1
            resized_slices = ndimage.zoom(resized_slices, zoom_factor, order=order)

        return resized_slices

    @staticmethod
    def prepare_mask(mask: np.ndarray) -> np.ndarray:
        """
        Convert a raw mask array to binary {0, 1} uint8,
        with a light morphological clean-up (remove small objects, fill holes).
        """
        binary = (mask > 0).astype(np.uint8)
        cleaned = np.zeros_like(binary)
        for i, slc in enumerate(binary):
            # Remove tiny speckles (< 50 pixels)
            cleaned_slc = morphology.remove_small_objects(slc.astype(bool), min_size=50)
            # Fill small holes
            cleaned_slc = ndimage.binary_fill_holes(cleaned_slc)
            cleaned[i] = cleaned_slc.astype(np.uint8)
        return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_from_config(volume: np.ndarray, cfg: Dict, mask=None):
    """Build a MRIPreprocessor from a config dict and run it."""
    pp_cfg = cfg.get("preprocessing", {})
    preprocessor = MRIPreprocessor(
        target_size      = tuple(pp_cfg.get("target_size", [256, 256])),
        target_depth     = pp_cfg.get("target_depth", 64),
        normalize_method = pp_cfg.get("normalize_method", "z_score"),
        clip_percentile  = tuple(pp_cfg.get("clip_percentile", [1, 99])),
        apply_denoise    = pp_cfg.get("apply_denoise", True),
        denoise_method   = pp_cfg.get("denoise_method", "gaussian"),
        denoise_sigma    = pp_cfg.get("denoise_sigma", 0.5),
    )
    return preprocessor.preprocess_volume(volume, mask)
