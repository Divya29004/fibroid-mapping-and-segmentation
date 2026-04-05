"""
utils/demo_data.py
───────────────────
Generate synthetic MRI-like volumes for demonstration without real patient data.
"""

import numpy as np
from scipy import ndimage


def generate_synthetic_volume(
    depth: int = 64,
    size: int = 256,
    n_fibroids: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """
    Create a realistic-looking synthetic MRI volume of the uterus with fibroids.

    Returns
    -------
    volume : (depth, size, size) float32 array in range [0, 1]
    """
    rng = np.random.default_rng(seed)
    volume = np.zeros((depth, size, size), dtype=np.float32)

    # ── Background tissue (low intensity MRI noise) ────────────────────
    noise = rng.normal(0.15, 0.05, volume.shape).clip(0, 1)
    volume += noise.astype(np.float32)

    # ── Uterine body (ellipsoid, medium intensity) ─────────────────────
    cz, cy, cx = depth // 2, size // 2, size // 2
    rz, ry, rx = depth // 4, size // 4, size // 3
    z, y, x = np.ogrid[:depth, :size, :size]
    uterus = ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2
    uterus_mask = uterus < 1.0
    volume[uterus_mask] += rng.uniform(0.3, 0.5, uterus_mask.sum()).astype(np.float32)

    # ── Uterine cavity (darker inner region) ──────────────────────────
    cavity_mask = (
        ((z - cz) / (rz * 0.4)) ** 2 +
        ((y - cy) / (ry * 0.3)) ** 2 +
        ((x - cx) / (rx * 0.4)) ** 2
    ) < 1.0
    volume[cavity_mask] *= 0.4

    # ── Fibroids (bright ellipsoids within uterine wall) ──────────────
    for _ in range(n_fibroids):
        # Place fibroid within uterine wall (not in cavity, not outside)
        fz = int(cz + rng.uniform(-rz * 0.5, rz * 0.5))
        fy = int(cy + rng.uniform(-ry * 0.6, ry * 0.6))
        fx = int(cx + rng.uniform(-rx * 0.6, rx * 0.6))
        frz = rng.integers(3, max(4, depth // 12))
        fry = rng.integers(8, max(9, size // 10))
        frx = rng.integers(8, max(9, size // 10))

        fibroid_dist = (
            ((z - fz) / frz) ** 2 +
            ((y - fy) / fry) ** 2 +
            ((x - fx) / frx) ** 2
        )
        fibroid_mask = fibroid_dist < 1.0
        intensity    = rng.uniform(0.65, 0.90)
        volume[fibroid_mask] = intensity + rng.uniform(-0.05, 0.05, fibroid_mask.sum()).astype(np.float32)

    # ── Smooth for realism ─────────────────────────────────────────────
    volume = ndimage.gaussian_filter(volume, sigma=(0.8, 0.8, 0.8))
    volume = np.clip(volume, 0.0, 1.0).astype(np.float32)
    return volume


def generate_synthetic_mask(
    volume: np.ndarray,
    intensity_threshold: float = 0.60,
    min_component_size: int = 50,
) -> np.ndarray:
    """
    Create a rough binary mask from intensity thresholding (ground truth proxy).

    Returns
    -------
    mask : (D, H, W) uint8 {0, 1}
    """
    from skimage import morphology
    mask = (volume > intensity_threshold).astype(np.uint8)
    for i in range(mask.shape[0]):
        clean = morphology.remove_small_objects(mask[i].astype(bool), min_size=min_component_size)
        mask[i] = clean.astype(np.uint8)
    return mask
