# 🔬 Uterine Fibroid Segmentation & 3D Mapping System
### Attention U-Net · MRI Medical Image Analysis · Biomedical Engineering FYP

---

## 📋 Project Overview

A complete end-to-end deep learning pipeline for detecting and mapping uterine fibroids in MRI scans. The system uses an **Attention U-Net** architecture trained on annotated MRI data and provides:

- Automated DICOM/NIfTI ingestion and preprocessing
- Fibroid segmentation with probabilistic output maps
- Fibroid volume, diameter, and spatial coordinate measurements
- Interactive 3D fibroid reconstruction (rotate, zoom)
- Streamlit web interface for clinical-style reporting

---

## 🏗️ Project Structure

```
fibroid_segmentation/
│
├── config.yaml                    ← Central configuration (all hyperparameters)
├── main.py                        ← CLI entry point (train / infer / demo / web)
├── requirements.txt
│
├── preprocessing/
│   ├── dicom_loader.py            ← DICOM → 3D NumPy volume (pydicom + SimpleITK)
│   └── preprocessor.py            ← Normalization, denoising, resizing pipeline
│
├── models/
│   ├── attention_unet.py          ← Attention U-Net (PyTorch)
│   └── checkpoints/               ← Saved .pth model weights
│
├── training/
│   ├── dataset.py                 ← MRI Dataset + albumentations augmentation
│   ├── losses.py                  ← Dice Loss, BCE+Dice, Focal+Dice
│   └── trainer.py                 ← Training loop, metrics, checkpointing
│
├── inference/
│   └── segmentor.py               ← Inference engine + measurement calculations
│
├── visualization/
│   └── visualizer_3d.py           ← Plotly 3D mesh, slice panels, PyVista
│
├── web_interface/
│   └── app.py                     ← Streamlit 4-page web app
│
├── utils/
│   └── demo_data.py               ← Synthetic MRI generator (no real data needed)
│
├── notebooks/
│   └── fibroid_segmentation_colab.ipynb   ← Full Google Colab walkthrough
│
└── dataset/
    ├── dicom/                     ← Place your DICOM files here
    ├── nifti/
    ├── masks/
    └── processed/
        ├── images/                ← Preprocessed .npy slices
        └── masks/                 ← Ground truth mask .npy slices
```

---

## ⚙️ Installation

### Option A – Local (GPU recommended)

```bash
# 1. Clone / download the project
cd fibroid_segmentation

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install PyTorch (adjust for your CUDA version)
#    CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#    CPU only:
pip install torch torchvision

# 4. Install all other dependencies
pip install -r requirements.txt
```

### Option B – Google Colab

1. Upload the project folder to **Google Drive**
2. Open `notebooks/fibroid_segmentation_colab.ipynb` in Colab
3. Set runtime to **T4 GPU** (*Runtime → Change runtime type*)
4. Run all cells

---

## 🚀 Quick Start

### 1. Run the demo (no MRI data or trained model required)

```bash
python main.py demo
```

This generates a synthetic MRI volume with fibroids, runs the full pipeline, saves a 3D HTML visualization and a slice panel PNG.

### 2. Launch the web interface

```bash
python main.py web
# Or directly:
streamlit run web_interface/app.py
```

Open **http://localhost:8501** in your browser. Enable **"Use Demo Data"** in the sidebar to explore without real MRI scans.

---

## 📊 Training Your Own Model

### Step 1 – Prepare your dataset

Organize your data as:

```
dataset/
  processed/
    images/
      patient_001_slice_000.npy    # (256, 256) float32 MRI slice
      patient_001_slice_001.npy
      ...
    masks/
      patient_001_slice_000.npy    # (256, 256) uint8 binary mask
      patient_001_slice_001.npy
      ...
```

Or use DICOM directly and preprocess first:

```python
from preprocessing.dicom_loader import load_dicom_series
from preprocessing.preprocessor import MRIPreprocessor
import numpy as np
from pathlib import Path

volume, metadata = load_dicom_series("dataset/dicom/patient_001")
pp = MRIPreprocessor(target_size=(256,256), target_depth=64)
vol_proc, mask_proc = pp.preprocess_volume(volume, your_mask)

# Save slices
out_dir = Path("dataset/processed")
for i, (slc, msk) in enumerate(zip(vol_proc, mask_proc)):
    np.save(out_dir / "images" / f"patient_001_slice_{i:03d}.npy", slc)
    np.save(out_dir / "masks"  / f"patient_001_slice_{i:03d}.npy", msk)
```

### Step 2 – Configure hyperparameters

Edit `config.yaml` — key settings:

```yaml
training:
  epochs: 100
  batch_size: 4
  learning_rate: 0.0001
  early_stopping_patience: 15

model:
  features: [64, 128, 256, 512]   # U-Net depth
  dropout: 0.2
```

### Step 3 – Train

```bash
python main.py train
# Custom dirs:
python main.py train --image-dir dataset/processed/images --mask-dir dataset/processed/masks
```

Training outputs:
- Best checkpoint: `models/checkpoints/attention_unet_best.pth`
- Loss curves: `models/checkpoints/training_curves.png`

---

## 🔍 Running Inference

```bash
python main.py infer \
  --dicom     dataset/dicom/new_patient \
  --checkpoint models/checkpoints/attention_unet_best.pth
```

Outputs saved to:
- `outputs/masks/segmentation_mask.npy`
- `outputs/3d_models/fibroid_3d.html`
- `outputs/reports/fibroid_report.json`

---

## 🧠 Model Architecture – Attention U-Net

```
Input (1, 256, 256)
       │
  ┌────▼────┐   DoubleConv → 64 channels
  │ Encoder │   DoubleConv → 128 channels
  │  (E1–E4)│   DoubleConv → 256 channels
  └────┬────┘   DoubleConv → 512 channels
       │               ↓
  Bottleneck    DoubleConv → 1024 channels
       │
  ┌────▼──────────────────────────────┐
  │ Decoder (D1–D4)                   │
  │  ↑ Upsample                       │
  │  ← AttentionGate(g=decoder,       │
  │                  x=encoder_skip)  │
  │  → DoubleConv                     │
  └────────────────────────────────────┘
       │
  1×1 Conv → sigmoid → Binary Mask (1, 256, 256)
```

**Attention Gate** re-weights encoder skip features using the decoder gating signal, forcing the model to focus on relevant fibroid regions and suppress background noise.

**Loss Function**: `L = 0.5 × BCE + 0.5 × DiceLoss`
- BCE captures per-pixel classification
- Dice handles class imbalance (fibroids are small relative to total volume)

---

## 📐 Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| Dice Score (DSC) | 2\|P∩T\| / (\|P\|+\|T\|) | > 0.80 |
| IoU (Jaccard) | \|P∩T\| / \|P∪T\| | > 0.70 |
| Pixel Accuracy | Correct px / Total px | > 0.95 |

---

## 🩺 Fibroid Measurements

The system computes per-lesion statistics:

| Measurement | Method |
|-------------|--------|
| Volume (mm³, cm³) | Voxel count × voxel volume |
| Equivalent Diameter (mm) | (6V/π)^(1/3) |
| Max cross-sectional area | Max per-slice masked area |
| 3D Centroid | scipy.ndimage.center_of_mass |
| Bounding box | Min/max coordinates per axis |
| Axial slice range | First–last slice with fibroid |

---

## 🌐 Web Interface Pages

| Page | Description |
|------|-------------|
| 📁 Upload & Preprocess | Upload DICOM ZIP, NIfTI, or load demo data. Preview slices. |
| 🧠 Run Segmentation | Execute inference, visualise probability maps and overlays. |
| 🌐 3D Visualization | Interactive Plotly 3D model. Export as HTML. |
| 📊 Measurements Report | Per-fibroid statistics, charts, JSON export. |

---

## 🔧 Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | CPU only | NVIDIA 8 GB VRAM |
| RAM | 8 GB | 16 GB |
| Storage | 5 GB | 20 GB |

Google Colab T4 GPU (free tier) works for training.

---

## 📦 Key Dependencies

| Library | Purpose |
|---------|---------|
| PyTorch | Deep learning framework |
| pydicom | DICOM file reading |
| SimpleITK | Medical image I/O & registration |
| nibabel | NIfTI file support |
| albumentations | Medical image augmentation |
| plotly | Interactive 3D visualization |
| pyvista | VTK-based 3D rendering |
| streamlit | Web interface |
| scikit-image | Marching cubes, morphology |
| scipy | 3D connected components, smoothing |

---

## 🎓 References

1. Oktay, O. et al. (2018). **Attention U-Net: Learning Where to Look for the Pancreas**. *MIDL 2018*. https://arxiv.org/abs/1804.03999
2. Ronneberger, O. et al. (2015). **U-Net: Convolutional Networks for Biomedical Image Segmentation**. *MICCAI 2015*.
3. Milletari, F. et al. (2016). **V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation**.

---

*Biomedical Engineering Final Year Project · 2025*
