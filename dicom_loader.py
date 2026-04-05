"""
preprocessing/dicom_loader.py
─────────────────────────────
Loads a folder of DICOM slices, sorts them by slice position,
and assembles a sorted 3-D NumPy volume ready for further processing.
"""

import os
import glob
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pydicom
import SimpleITK as sitk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_dicom_series(dicom_dir: str) -> Tuple[np.ndarray, Dict]:
    """
    Load all DICOM slices from *dicom_dir*, sort by ImagePositionPatient,
    and return a (D, H, W) float32 volume together with metadata.

    Parameters
    ----------
    dicom_dir : str  –  path to a folder containing .dcm files

    Returns
    -------
    volume   : np.ndarray  shape (D, H, W), dtype float32
    metadata : dict        DICOM header info (spacing, shape, …)
    """
    dicom_dir = Path(dicom_dir)
    if not dicom_dir.exists():
        raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")

    # ── 1. Collect all DICOM files ─────────────────────────────────────────
    dcm_files = sorted(
        glob.glob(str(dicom_dir / "**/*.dcm"), recursive=True)
        + glob.glob(str(dicom_dir / "**/*.DCM"), recursive=True)
        + glob.glob(str(dicom_dir / "*.dcm"), recursive=True)
    )
    if not dcm_files:
        raise ValueError(f"No DICOM files found in {dicom_dir}")

    logger.info(f"Found {len(dcm_files)} DICOM files in {dicom_dir}")

    # ── 2. Read slices and sort ────────────────────────────────────────────
    slices = _read_and_sort_slices(dcm_files)

    # ── 3. Stack into volume ───────────────────────────────────────────────
    volume = _stack_slices(slices)

    # ── 4. Extract metadata ────────────────────────────────────────────────
    metadata = _extract_metadata(slices)
    metadata["num_slices"] = len(slices)
    metadata["volume_shape"] = volume.shape

    logger.info(f"Volume shape: {volume.shape}  |  Spacing: {metadata.get('spacing')}")
    return volume, metadata


def load_dicom_with_sitk(dicom_dir: str) -> Tuple[np.ndarray, Dict]:
    """
    Alternative loader using SimpleITK (handles multi-series DICOM folders).
    Returns (D, H, W) float32 volume and metadata.
    """
    reader = sitk.ImageSeriesReader()
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dicom_dir))

    if not series_ids:
        raise ValueError(f"No DICOM series found in {dicom_dir}")

    # Use the first series (or the largest)
    series_id = series_ids[0]
    dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_id)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    volume = sitk.GetArrayFromImage(image).astype(np.float32)  # (D, H, W)
    spacing = image.GetSpacing()    # (x, y, z) in mm
    origin  = image.GetOrigin()
    direction = image.GetDirection()

    metadata = {
        "spacing": spacing,
        "origin": origin,
        "direction": direction,
        "volume_shape": volume.shape,
        "num_slices": volume.shape[0],
    }
    logger.info(f"SimpleITK load – volume shape: {volume.shape}, spacing: {spacing}")
    return volume, metadata


def save_volume_as_nifti(volume: np.ndarray, metadata: Dict, output_path: str) -> None:
    """Save the 3-D volume as a NIfTI file."""
    spacing = metadata.get("spacing", (1.0, 1.0, 1.0))
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(spacing[:3])
    sitk.WriteImage(image, str(output_path))
    logger.info(f"NIfTI saved → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read_and_sort_slices(dcm_files: List[str]) -> List[pydicom.Dataset]:
    """Read DICOM files and sort by slice position (ImagePositionPatient[2])."""
    slices = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(f, force=True)
            if hasattr(ds, "PixelData"):
                slices.append(ds)
        except Exception as e:
            logger.warning(f"Could not read {f}: {e}")

    if not slices:
        raise ValueError("No valid DICOM slices with pixel data found.")

    # Sort by z-position if available, otherwise by InstanceNumber
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except AttributeError:
        try:
            slices.sort(key=lambda s: int(s.InstanceNumber))
        except AttributeError:
            logger.warning("Cannot sort slices – using file order.")

    return slices


def _stack_slices(slices: List[pydicom.Dataset]) -> np.ndarray:
    """Convert a sorted list of DICOM datasets into a (D, H, W) float32 array."""
    arrays = []
    for ds in slices:
        pixel = ds.pixel_array.astype(np.float32)
        # Apply rescale slope/intercept (Hounsfield units for CT; similar for MRI)
        slope     = float(getattr(ds, "RescaleSlope",     1))
        intercept = float(getattr(ds, "RescaleIntercept", 0))
        pixel = pixel * slope + intercept
        arrays.append(pixel)

    volume = np.stack(arrays, axis=0)   # (D, H, W)
    return volume


def _extract_metadata(slices: List[pydicom.Dataset]) -> Dict:
    """Pull useful header info from the first slice."""
    ds = slices[0]
    spacing_xy = getattr(ds, "PixelSpacing", [1.0, 1.0])
    slice_thickness = float(getattr(ds, "SliceThickness", 1.0))

    return {
        "patient_id":       getattr(ds, "PatientID",       "Unknown"),
        "patient_name":     str(getattr(ds, "PatientName",  "Unknown")),
        "study_date":       getattr(ds, "StudyDate",        "Unknown"),
        "modality":         getattr(ds, "Modality",         "Unknown"),
        "rows":             int(getattr(ds, "Rows",          0)),
        "columns":          int(getattr(ds, "Columns",       0)),
        "spacing":          (float(spacing_xy[0]),
                             float(spacing_xy[1]),
                             slice_thickness),
        "slice_thickness":  slice_thickness,
        "manufacturer":     getattr(ds, "Manufacturer",     "Unknown"),
        "series_description": getattr(ds, "SeriesDescription", "Unknown"),
    }
