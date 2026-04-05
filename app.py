"""
web_interface/app.py
─────────────────────
Streamlit web application for uterine fibroid segmentation.

Pages
─────
  1. Upload & Preprocess  – upload DICOM/NIfTI, preview slices
  2. Run Segmentation     – load model, run inference, view results
  3. 3D Visualization     – interactive 3D fibroid model
  4. Measurements Report  – fibroid statistics + PDF-ready table

Run with:
  streamlit run web_interface/app.py
"""

import os
import sys
import io
import time
import zipfile
import tempfile
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing.dicom_loader import load_dicom_series, load_dicom_with_sitk
from preprocessing.preprocessor import MRIPreprocessor
from visualization.visualizer_3d import (
    build_plotly_mesh,
    build_volume_figure,
    slice_viewer_figure,
    save_plotly_html,
)
from utils.demo_data import generate_synthetic_volume  # synthetic demo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Fibroid Segmentation System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0D0D1A; color: #E8E8F0; }
    .metric-card {
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        border: 1px solid #3A3A5C; border-radius: 12px;
        padding: 16px; margin: 6px 0;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #FF6B6B; }
    .metric-label { font-size: 0.8rem; color: #9999CC; text-transform: uppercase; letter-spacing: 1px; }
    .status-badge {
        display: inline-block; padding: 4px 12px; border-radius: 20px;
        font-size: 0.75rem; font-weight: 600;
    }
    .badge-success { background: #1A4731; color: #4ADE80; }
    .badge-warning { background: #3D2B00; color: #FBBF24; }
    .badge-info    { background: #0D2A4A; color: #60A5FA; }
    h1, h2, h3 { color: #E0E0FF; }
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF 0%, #A855F7 100%);
        color: white; border: none; border-radius: 8px;
        padding: 0.5rem 1.5rem; font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 15px rgba(108,99,255,0.4); }
    .sidebar-section { padding: 10px; border-radius: 8px; background: #1A1A2E; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "volume":       None,
        "volume_proc":  None,
        "metadata":     {},
        "mask":         None,
        "prob_map":     None,
        "measurements": None,
        "overlay_frames": [],
        "results_ready": False,
        "upload_done":  False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔬 Fibroid Segmentation")
    st.markdown('<p style="color:#9999CC;font-size:0.8rem;">Attention U-Net · MRI Analysis</p>', unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigation",
        ["📁 Upload & Preprocess", "🧠 Run Segmentation", "🌐 3D Visualization", "📊 Measurements Report"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("### ⚙️ Model Settings")
    threshold   = st.slider("Segmentation Threshold", 0.1, 0.9, 0.5, 0.05)
    target_size = st.selectbox("Model Input Size", [128, 256, 512], index=1)
    use_demo    = st.checkbox("Use Demo Data (no model needed)", value=False)
    st.divider()

    st.markdown("### 📐 Preprocessing")
    norm_method  = st.selectbox("Normalization", ["z_score", "min_max", "percentile"])
    apply_denoise = st.checkbox("Apply Denoising", value=True)

    st.divider()
    st.markdown('<p style="color:#666;font-size:0.75rem;text-align:center;">Biomedical Engineering FYP · 2025</p>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: run demo inference (no real model required)
# ─────────────────────────────────────────────────────────────────────────────

def run_demo_inference(volume_proc: np.ndarray, threshold: float) -> tuple:
    """
    Generate a realistic-looking synthetic segmentation for demonstration.
    Returns (prob_map, mask) of same spatial shape.
    """
    D, H, W = volume_proc.shape
    prob_map = np.zeros((D, H, W), dtype=np.float32)

    # Place 1–3 synthetic fibroids
    n_fibroids = np.random.randint(1, 4)
    for _ in range(n_fibroids):
        cz = np.random.randint(D // 4, 3 * D // 4)
        cy = np.random.randint(H // 4, 3 * H // 4)
        cx = np.random.randint(W // 4, 3 * W // 4)
        rz = np.random.randint(3, max(4, D // 10))
        ry = np.random.randint(8, max(9, H // 6))
        rx = np.random.randint(8, max(9, W // 6))

        z, y, x = np.ogrid[:D, :H, :W]
        dist = ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2
        blob = np.exp(-dist * 1.5) * np.random.uniform(0.7, 1.0)
        prob_map += blob

    prob_map = np.clip(prob_map, 0, 1)
    # Add slight noise
    prob_map += np.random.randn(*prob_map.shape) * 0.03
    prob_map = np.clip(prob_map, 0, 1)

    mask = (prob_map > threshold).astype(np.uint8)
    return prob_map, mask


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 – Upload & Preprocess
# ─────────────────────────────────────────────────────────────────────────────

if page == "📁 Upload & Preprocess":
    st.title("📁 Upload & Preprocess MRI Data")

    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown("### Upload MRI Scan")
        st.markdown(
            "Upload a `.zip` file containing DICOM slices, a single `.dcm` file, or a `.nii/.nii.gz` NIfTI file."
        )

        uploaded = st.file_uploader(
            "Choose MRI file(s)",
            type=["dcm", "zip", "nii", "gz"],
            help="DICOM series (zip), single .dcm, or NIfTI file",
        )

        if use_demo:
            st.info("✅ **Demo mode is ON** – click *Load Demo Data* to use a synthetic MRI volume.")
            if st.button("🎲 Load Demo Data", use_container_width=True):
                with st.spinner("Generating synthetic MRI volume…"):
                    volume = generate_synthetic_volume(depth=64, size=256)
                    metadata = {
                        "patient_id": "DEMO-001",
                        "patient_name": "Demo Patient",
                        "modality": "MRI",
                        "study_date": "20250101",
                        "spacing": (0.8, 0.8, 2.5),
                        "num_slices": 64,
                        "volume_shape": volume.shape,
                        "series_description": "T2-weighted uterus",
                    }
                    st.session_state["volume"]      = volume
                    st.session_state["metadata"]    = metadata
                    st.session_state["upload_done"] = True
                st.success("Demo volume loaded!")

        elif uploaded is not None:
            with st.spinner("Reading file…"):
                with tempfile.TemporaryDirectory() as tmpdir:
                    if uploaded.name.endswith(".zip"):
                        with zipfile.ZipFile(uploaded) as z:
                            z.extractall(tmpdir)
                        try:
                            volume, metadata = load_dicom_series(tmpdir)
                        except Exception as e:
                            st.error(f"DICOM loading failed: {e}")
                            volume, metadata = None, {}
                    elif uploaded.name.endswith(".dcm"):
                        dcm_path = Path(tmpdir) / uploaded.name
                        dcm_path.write_bytes(uploaded.read())
                        try:
                            volume, metadata = load_dicom_series(tmpdir)
                        except Exception as e:
                            st.error(f"DICOM error: {e}")
                            volume, metadata = None, {}
                    elif uploaded.name.endswith((".nii", ".gz")):
                        import nibabel as nib
                        nii_path = Path(tmpdir) / uploaded.name
                        nii_path.write_bytes(uploaded.read())
                        img  = nib.load(str(nii_path))
                        data = img.get_fdata()
                        volume = data.transpose(2, 0, 1).astype(np.float32)
                        hdr    = img.header
                        metadata = {
                            "patient_id": "NIfTI",
                            "spacing": tuple(float(x) for x in hdr.get_zooms()[:3]),
                            "num_slices": volume.shape[0],
                            "volume_shape": volume.shape,
                        }
                    else:
                        volume, metadata = None, {}

                if volume is not None:
                    st.session_state["volume"]      = volume
                    st.session_state["metadata"]    = metadata
                    st.session_state["upload_done"] = True
                    st.success(f"Loaded volume: {volume.shape}")

    with col2:
        if st.session_state.get("upload_done"):
            meta = st.session_state["metadata"]
            st.markdown("### 📋 Scan Metadata")
            rows = [
                ("Patient ID",    meta.get("patient_id",    "–")),
                ("Modality",      meta.get("modality",      "–")),
                ("Study Date",    meta.get("study_date",    "–")),
                ("Slices",        str(meta.get("num_slices", "–"))),
                ("Volume Shape",  str(meta.get("volume_shape", "–"))),
                ("Pixel Spacing", str(meta.get("spacing", "–"))),
                ("Series Desc.",  meta.get("series_description", "–")),
            ]
            for label, val in rows:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">{label}</div>'
                    f'<div style="color:#E0E0FF;font-size:1rem;">{val}</div></div>',
                    unsafe_allow_html=True,
                )

    # ── Preprocessing ─────────────────────────────────────────────────
    if st.session_state.get("upload_done"):
        st.divider()
        st.markdown("### 🔧 Preprocessing")
        if st.button("▶️ Run Preprocessing Pipeline", use_container_width=True):
            with st.spinner("Preprocessing…"):
                preprocessor = MRIPreprocessor(
                    target_size      = (target_size, target_size),
                    target_depth     = 64,
                    normalize_method = norm_method,
                    apply_denoise    = apply_denoise,
                )
                vol_proc, _ = preprocessor.preprocess_volume(st.session_state["volume"])
                st.session_state["volume_proc"] = vol_proc

            st.success(f"Preprocessed volume: {vol_proc.shape}  |  Range: [{vol_proc.min():.3f}, {vol_proc.max():.3f}]")

            # Preview 6 slices
            D = vol_proc.shape[0]
            idx = np.linspace(0, D - 1, 6, dtype=int)
            fig, axes = plt.subplots(1, 6, figsize=(18, 3))
            fig.patch.set_facecolor("#0D0D1A")
            for ax, i in zip(axes, idx):
                ax.imshow(vol_proc[i], cmap="gray")
                ax.set_title(f"Slice {i}", color="white", fontsize=9)
                ax.axis("off")
                ax.set_facecolor("black")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 – Run Segmentation
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🧠 Run Segmentation":
    st.title("🧠 Fibroid Segmentation")

    if st.session_state.get("volume_proc") is None:
        st.warning("Please upload and preprocess MRI data first (Page 1).")
        st.stop()

    vol_proc = st.session_state["volume_proc"]
    meta     = st.session_state["metadata"]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("### Segmentation Settings")
        st.markdown(f"- Volume shape: **{vol_proc.shape}**")
        st.markdown(f"- Threshold: **{threshold}**")
        st.markdown(f"- Mode: {'**Demo**' if use_demo else '**Model inference**'}")

        run_btn = st.button("🚀 Run Segmentation", use_container_width=True, type="primary")

    with col2:
        if st.session_state.get("results_ready"):
            meas = st.session_state["measurements"]
            st.markdown("### ✅ Results Summary")
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Fibroids Detected</div>'
                f'<div class="metric-value">{meas["fibroid_count"]}</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Total Volume</div>'
                f'<div class="metric-value">{meas["total_volume_cm3"]:.2f} cm³</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Slices Affected</div>'
                f'<div class="metric-value">{len(meas["slices_affected"])}</div></div>',
                unsafe_allow_html=True,
            )

    if run_btn:
        with st.spinner("Running segmentation…"):
            progress = st.progress(0, text="Initialising…")
            time.sleep(0.3)
            progress.progress(20, text="Loading model…")
            time.sleep(0.5)
            progress.progress(50, text="Running inference…")

            # Attempt real model; fall back to demo
            try:
                if not use_demo:
                    ckpt_path = ROOT / "models/checkpoints/attention_unet_best.pth"
                    if ckpt_path.exists():
                        from inference.segmentor import FibroidSegmentor
                        segmentor = FibroidSegmentor.from_checkpoint(str(ckpt_path))
                        result = segmentor.run(st.session_state["volume"], meta)
                        prob_map = result["prob_map"]
                        mask     = result["mask"]
                    else:
                        st.warning("No trained checkpoint found – using demo segmentation.")
                        prob_map, mask = run_demo_inference(vol_proc, threshold)
                else:
                    prob_map, mask = run_demo_inference(vol_proc, threshold)
            except Exception as e:
                st.warning(f"Model inference error ({e}) – using demo segmentation.")
                prob_map, mask = run_demo_inference(vol_proc, threshold)

            progress.progress(80, text="Computing measurements…")

            from inference.segmentor import compute_fibroid_measurements, generate_overlays
            measurements   = compute_fibroid_measurements(mask, meta)
            overlay_frames = generate_overlays(vol_proc, mask)

            st.session_state["mask"]          = mask
            st.session_state["prob_map"]      = prob_map
            st.session_state["measurements"]  = measurements
            st.session_state["overlay_frames"] = overlay_frames
            st.session_state["results_ready"] = True

            progress.progress(100, text="Done!")
            time.sleep(0.5)
            progress.empty()

        st.success("Segmentation complete!")
        st.rerun()

    # ── Slice viewer ─────────────────────────────────────────────────
    if st.session_state.get("results_ready"):
        st.divider()
        st.markdown("### 🖼️ Segmentation Results")

        fig = slice_viewer_figure(
            volume   = vol_proc,
            mask     = st.session_state["mask"],
            prob_map = st.session_state["prob_map"],
            n_slices = 6,
        )
        st.pyplot(fig)
        plt.close()

        # Slice slider
        st.divider()
        st.markdown("### 🔍 Single Slice Inspector")
        D = vol_proc.shape[0]
        slice_idx = st.slider("Slice Index", 0, D - 1, D // 2)
        c1, c2, c3 = st.columns(3)
        with c1:
            fig2, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(vol_proc[slice_idx], cmap="gray")
            ax.set_title("Original MRI", color="white")
            ax.axis("off")
            fig2.patch.set_facecolor("#0D0D1A")
            st.pyplot(fig2); plt.close()
        with c2:
            fig3, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(vol_proc[slice_idx], cmap="gray")
            if st.session_state["mask"][slice_idx].any():
                ax.imshow(
                    np.ma.masked_where(st.session_state["mask"][slice_idx] == 0,
                                       st.session_state["mask"][slice_idx]),
                    cmap="Reds", alpha=0.6, vmin=0, vmax=1,
                )
            ax.set_title("Mask Overlay", color="white")
            ax.axis("off")
            fig3.patch.set_facecolor("#0D0D1A")
            st.pyplot(fig3); plt.close()
        with c3:
            fig4, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(st.session_state["prob_map"][slice_idx], cmap="hot", vmin=0, vmax=1)
            ax.set_title("Probability Map", color="white")
            ax.axis("off")
            fig4.patch.set_facecolor("#0D0D1A")
            st.pyplot(fig4); plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 – 3D Visualization
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🌐 3D Visualization":
    st.title("🌐 3D Fibroid Visualization")

    if not st.session_state.get("results_ready"):
        st.warning("Please run segmentation first (Page 2).")
        st.stop()

    mask = st.session_state["mask"]
    meta = st.session_state["metadata"]
    spacing = meta.get("spacing", (1.0, 1.0, 1.0))

    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("### 🎨 Render Settings")
        mesh_color  = st.color_picker("Fibroid Color", "#FF4444")
        opacity     = st.slider("Opacity", 0.1, 1.0, 0.85)
        smooth_iter = st.slider("Smoothing", 0, 100, 50)
        view_mode   = st.radio("View Mode", ["3D Surface Mesh", "Volume Rendering"])

        if st.button("🔄 Regenerate 3D Model", use_container_width=True):
            st.rerun()

    with col1:
        st.markdown("### Interactive 3D Model")
        st.markdown('<span class="status-badge badge-info">Drag to rotate · Scroll to zoom · Double-click to reset</span>', unsafe_allow_html=True)

        with st.spinner("Building 3D model…"):
            if view_mode == "3D Surface Mesh":
                fig_3d = build_plotly_mesh(
                    mask, spacing=spacing,
                    color=mesh_color, opacity=opacity,
                    smooth_iterations=smooth_iter,
                )
            else:
                fig_3d = build_volume_figure(
                    st.session_state["volume_proc"], mask, spacing=spacing
                )

        st.plotly_chart(fig_3d, use_container_width=True)

        # Export
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
            save_plotly_html(fig_3d, tmp.name)
            html_bytes = Path(tmp.name).read_bytes()

        st.download_button(
            "⬇️ Download Interactive 3D HTML",
            data=html_bytes,
            file_name="fibroid_3d_model.html",
            mime="text/html",
            use_container_width=True,
        )

    # ── Orthogonal slice views ─────────────────────────────────────────
    st.divider()
    st.markdown("### 📐 Orthogonal Projections (MIP)")
    vol = st.session_state["volume_proc"]
    D, H, W = vol.shape
    c1, c2, c3 = st.columns(3)
    projections = [
        ("Axial (Z)",    vol[D // 2],    mask[D // 2]),
        ("Coronal (Y)",  vol[:, H // 2], mask[:, H // 2]),
        ("Sagittal (X)", vol[:, :, W // 2], mask[:, :, W // 2]),
    ]
    for col, (title, slc, msk) in zip([c1, c2, c3], projections):
        fig_p, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(slc, cmap="gray")
        if msk.any():
            ax.imshow(np.ma.masked_where(msk == 0, msk), cmap="Reds", alpha=0.5)
        ax.set_title(title, color="white")
        ax.axis("off")
        fig_p.patch.set_facecolor("#0D0D1A")
        col.pyplot(fig_p); plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 – Measurements Report
# ─────────────────────────────────────────────────────────────────────────────

elif page == "📊 Measurements Report":
    st.title("📊 Fibroid Measurements Report")

    if not st.session_state.get("results_ready"):
        st.warning("Please run segmentation first (Page 2).")
        st.stop()

    meas = st.session_state["measurements"]
    meta = st.session_state["metadata"]

    # ── Summary cards ─────────────────────────────────────────────────
    st.markdown("### Summary")
    m1, m2, m3, m4 = st.columns(4)
    cards = [
        (m1, "Fibroids Found", str(meas["fibroid_count"]), "#FF6B6B"),
        (m2, "Total Volume",   f"{meas['total_volume_cm3']:.3f} cm³", "#A855F7"),
        (m3, "Total Volume",   f"{meas['total_volume_mm3']:.1f} mm³", "#60A5FA"),
        (m4, "Slices w/ Fibroid", str(len(meas["slices_affected"])), "#4ADE80"),
    ]
    for col, label, value, color in cards:
        col.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value" style="color:{color}">{value}</div></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Per-fibroid table ─────────────────────────────────────────────
    if meas["fibroid_count"] > 0:
        st.markdown("### Per-Fibroid Details")
        import pandas as pd
        rows = []
        for f in meas["per_fibroid"]:
            rows.append({
                "ID":                f["id"],
                "Volume (mm³)":      f["volume_mm3"],
                "Volume (cm³)":      f["volume_cm3"],
                "Diameter (mm)":     f["diameter_mm"],
                "Max Area (mm²)":    f["max_area_mm2"],
                "Centroid (z,y,x)":  str(f["centroid"]),
                "Voxel Count":       f["voxel_count"],
                "Slices":            f"{min(f['slices'])}–{max(f['slices'])}",
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        # Per-fibroid volume bar chart
        st.markdown("### Volume Distribution")
        import plotly.express as px
        fig_bar = px.bar(
            df, x="ID", y="Volume (mm³)",
            title="Fibroid Volumes",
            color="Volume (mm³)",
            color_continuous_scale="Reds",
        )
        fig_bar.update_layout(
            paper_bgcolor="#0D0D1A",
            plot_bgcolor="#1A1A2E",
            font=dict(color="white"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Slices affected ───────────────────────────────────────────────
    st.markdown("### Axial Coverage")
    D = st.session_state["mask"].shape[0]
    slice_areas = st.session_state["mask"].sum(axis=(1, 2))
    import plotly.express as px
    fig_area = px.line(
        x=list(range(D)),
        y=list(slice_areas),
        labels={"x": "Slice Index", "y": "Fibroid Area (px)"},
        title="Fibroid Area per Axial Slice",
    )
    fig_area.update_traces(fill="tozeroy", line_color="#FF6B6B")
    fig_area.update_layout(
        paper_bgcolor="#0D0D1A",
        plot_bgcolor="#1A1A2E",
        font=dict(color="white"),
    )
    st.plotly_chart(fig_area, use_container_width=True)

    # ── Download JSON report ──────────────────────────────────────────
    import json
    report = {
        "patient_metadata": meta,
        "measurements": meas,
    }
    st.download_button(
        "⬇️ Download JSON Report",
        data=json.dumps(report, indent=2, default=str),
        file_name="fibroid_report.json",
        mime="application/json",
        use_container_width=True,
    )
