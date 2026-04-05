"""
visualization/visualizer_3d.py
───────────────────────────────
3-D fibroid visualization:
  • build_plotly_mesh()    – Marching Cubes → Plotly 3-D mesh (interactive)
  • build_volume_figure()  – Plotly volume rendering
  • save_plotly_html()     – export interactive HTML
  • build_pyvista_mesh()   – PyVista mesh for notebook / VTK rendering
  • slice_viewer_figure()  – Matplotlib multi-slice panel
"""

import logging
from typing import Optional, Tuple, List

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.measure import marching_cubes

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Marching Cubes → Plotly 3-D Surface
# ─────────────────────────────────────────────────────────────────────────────

def build_plotly_mesh(
    mask:     np.ndarray,
    spacing:  Tuple[float, float, float] = (1.0, 1.0, 1.0),
    color:    str  = "#FF4444",
    opacity:  float = 0.85,
    title:    str  = "Uterine Fibroid 3D Model",
    smooth_iterations: int = 50,
) -> go.Figure:
    """
    Convert a binary 3-D mask to an interactive Plotly 3-D mesh figure.

    Parameters
    ----------
    mask     : (D, H, W) uint8 binary segmentation mask
    spacing  : (z, y, x) voxel spacing in mm
    color    : face colour (hex string)
    opacity  : mesh opacity [0, 1]
    title    : figure title
    smooth_iterations : Laplacian smoothing passes (0 = none)

    Returns
    -------
    plotly.graph_objects.Figure  (interactive, embeddable in Streamlit)
    """
    if mask.sum() == 0:
        logger.warning("Empty mask – no fibroids detected.")
        return _empty_figure("No fibroid detected in this scan.")

    # ── Marching Cubes ────────────────────────────────────────────────
    try:
        verts, faces, normals, _ = marching_cubes(
            mask.astype(np.float32),
            level=0.5,
            spacing=spacing,
        )
    except Exception as e:
        logger.error(f"Marching cubes failed: {e}")
        return _empty_figure("3D reconstruction failed.")

    # ── Optional Laplacian smoothing ──────────────────────────────────
    if smooth_iterations > 0:
        verts = _laplacian_smooth(verts, faces, iterations=smooth_iterations)

    # ── Unpack ────────────────────────────────────────────────────────
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]

    # ── Build figure ──────────────────────────────────────────────────
    mesh = go.Mesh3d(
        x=x, y=y, z=z,
        i=i, j=j, k=k,
        opacity=opacity,
        color=color,
        flatshading=False,
        lighting=dict(
            ambient=0.4, diffuse=0.8,
            specular=0.3, roughness=0.5,
        ),
        lightposition=dict(x=100, y=200, z=150),
        name="Fibroid",
        showscale=False,
        hovertemplate=(
            "x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>z: %{z:.1f} mm<extra></extra>"
        ),
    )

    fig = go.Figure(data=[mesh])
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        scene=dict(
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            bgcolor="rgb(10,10,20)",
            xaxis=dict(backgroundcolor="rgb(30,30,40)", gridcolor="gray", showbackground=True),
            yaxis=dict(backgroundcolor="rgb(30,30,40)", gridcolor="gray", showbackground=True),
            zaxis=dict(backgroundcolor="rgb(30,30,40)", gridcolor="gray", showbackground=True),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
            aspectmode="data",
        ),
        paper_bgcolor="rgb(15,15,25)",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def build_volume_figure(
    volume:  np.ndarray,
    mask:    np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> go.Figure:
    """
    Build a Plotly volume rendering figure showing the MRI + fibroid region.
    Uses the Isosurface trace for a pseudo-transparent volume look.
    """
    D, H, W = volume.shape
    # Downsample for performance
    step = max(1, min(D, H, W) // 64)
    vol_ds   = volume[::step, ::step, ::step]
    mask_ds  = mask[::step,   ::step, ::step]
    D2, H2, W2 = vol_ds.shape

    zz, yy, xx = np.mgrid[
        0:D2 * spacing[0]:step * spacing[0],
        0:H2 * spacing[1]:step * spacing[1],
        0:W2 * spacing[2]:step * spacing[2],
    ]

    fig = go.Figure(data=go.Volume(
        x=xx.flatten(), y=yy.flatten(), z=zz.flatten(),
        value=vol_ds.flatten(),
        isomin=vol_ds.min(),
        isomax=vol_ds.max(),
        opacity=0.1,
        surface_count=15,
        colorscale="Gray",
        showscale=False,
        name="MRI",
    ))

    if mask_ds.sum() > 0:
        fig.add_trace(go.Volume(
            x=xx.flatten(), y=yy.flatten(), z=zz.flatten(),
            value=mask_ds.astype(float).flatten(),
            isomin=0.5, isomax=1.0,
            opacity=0.6,
            surface_count=3,
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(255,50,50,0.8)"]],
            showscale=False,
            name="Fibroid",
        ))

    fig.update_layout(
        title="MRI + Fibroid Volume Rendering",
        scene=dict(
            xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
            bgcolor="black",
        ),
        paper_bgcolor="black",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Multi-slice panel (Matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

def slice_viewer_figure(
    volume:       np.ndarray,
    mask:         np.ndarray,
    prob_map:     Optional[np.ndarray] = None,
    n_slices:     int = 6,
    figsize:      Tuple[int, int] = (18, 10),
    cmap_image:   str = "gray",
    cmap_prob:    str = "hot",
) -> plt.Figure:
    """
    Create a grid of axial slices showing image | overlay | (optional) probability map.

    Returns
    -------
    matplotlib Figure (can be passed to st.pyplot() in Streamlit)
    """
    D = volume.shape[0]
    # Pick n evenly-spaced slices that contain fibroid tissue (if any)
    fibroid_slices = np.where(mask.sum(axis=(1, 2)) > 0)[0]
    if len(fibroid_slices) >= n_slices:
        indices = fibroid_slices[np.linspace(0, len(fibroid_slices) - 1, n_slices, dtype=int)]
    else:
        indices = np.linspace(0, D - 1, n_slices, dtype=int)

    n_cols = 3 if prob_map is not None else 2
    fig, axes = plt.subplots(n_slices, n_cols, figsize=figsize)
    fig.patch.set_facecolor("#0D0D1A")
    col_titles = ["MRI Slice", "Mask Overlay", "Probability Map"]

    for row, idx in enumerate(indices):
        slc  = volume[row_to_vol(idx, volume)] if volume.ndim == 3 else volume[idx]
        msk  = mask[idx]

        # MRI
        axes[row, 0].imshow(slc, cmap=cmap_image, vmin=0, vmax=1)
        axes[row, 0].set_ylabel(f"Slice {idx}", color="white", fontsize=8)

        # Overlay
        axes[row, 1].imshow(slc, cmap=cmap_image, vmin=0, vmax=1)
        if msk.any():
            axes[row, 1].imshow(
                np.ma.masked_where(msk == 0, msk),
                cmap="Reds", alpha=0.5, vmin=0, vmax=1,
            )

        # Probability
        if prob_map is not None:
            axes[row, 2].imshow(prob_map[idx], cmap=cmap_prob, vmin=0, vmax=1)

        for ax in axes[row]:
            ax.axis("off")
            ax.set_facecolor("black")

    for col, title in enumerate(col_titles[:n_cols]):
        axes[0, col].set_title(title, color="white", fontsize=10, pad=6)

    fig.suptitle("Fibroid Segmentation – Axial Slices", color="white", fontsize=13)
    fig.tight_layout()
    return fig


def row_to_vol(idx, volume):
    """Safe index clamp."""
    return min(idx, volume.shape[0] - 1)


# ─────────────────────────────────────────────────────────────────────────────
# HTML export
# ─────────────────────────────────────────────────────────────────────────────

def save_plotly_html(fig: go.Figure, path: str) -> None:
    """Export a Plotly figure as a standalone interactive HTML file."""
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    logger.info(f"3D visualization saved → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PyVista (optional – requires pyvista installed)
# ─────────────────────────────────────────────────────────────────────────────

def build_pyvista_mesh(mask: np.ndarray, spacing=(1.0, 1.0, 1.0)):
    """
    Build a PyVista PolyData mesh from a binary mask.
    Returns the mesh or None if pyvista is not installed.
    """
    try:
        import pyvista as pv
        grid = pv.ImageData()
        grid.dimensions = np.array(mask.shape) + 1
        grid.spacing    = spacing
        grid.cell_data["mask"] = mask.flatten(order="F")
        mesh = grid.threshold(0.5, scalars="mask")
        smooth = mesh.extract_surface().smooth(n_iter=50)
        return smooth
    except ImportError:
        logger.warning("pyvista not installed – skipping PyVista mesh.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=18, color="white"),
    )
    fig.update_layout(paper_bgcolor="rgb(15,15,25)")
    return fig


def _laplacian_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = 20,
    lam: float = 0.5,
) -> np.ndarray:
    """Simple Laplacian mesh smoothing."""
    adjacency: List[set] = [set() for _ in range(len(verts))]
    for f in faces:
        for a, b in [(0,1),(1,2),(0,2)]:
            adjacency[f[a]].add(f[b])
            adjacency[f[b]].add(f[a])

    v = verts.copy()
    for _ in range(iterations):
        v_new = v.copy()
        for i, neighbors in enumerate(adjacency):
            if neighbors:
                avg = np.mean(v[list(neighbors)], axis=0)
                v_new[i] = v[i] + lam * (avg - v[i])
        v = v_new
    return v
