"""
main.py
────────
Command-line entry point for the fibroid segmentation system.

Commands
────────
  python main.py train     – Train the Attention U-Net
  python main.py infer     – Run inference on a DICOM folder
  python main.py demo      – Run quick demo (synthetic data)
  python main.py web       – Launch the Streamlit web interface

Usage examples
──────────────
  python main.py train --config config.yaml
  python main.py infer --dicom dataset/dicom --checkpoint models/checkpoints/attention_unet_best.pth
  python main.py demo
  python main.py web
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_device() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        logger.info(f"GPU detected: {name}")
        return "cuda"
    logger.info("No GPU found – using CPU")
    return "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Training command
# ─────────────────────────────────────────────────────────────────────────────

def cmd_train(args):
    cfg    = load_config(args.config)
    device = get_device()

    logger.info("=" * 60)
    logger.info("  ATTENTION U-NET TRAINING PIPELINE")
    logger.info("=" * 60)

    # ── Paths ─────────────────────────────────────────────────────────
    paths     = cfg["paths"]
    image_dir = args.image_dir or paths.get("processed_dir", "dataset/processed") + "/images"
    mask_dir  = args.mask_dir  or paths.get("processed_dir", "dataset/processed") + "/masks"
    ckpt_dir  = paths.get("checkpoints_dir", "models/checkpoints")

    # ── Data ──────────────────────────────────────────────────────────
    from training.dataset import get_dataloaders
    image_size = tuple(cfg["preprocessing"].get("target_size", [256, 256]))
    train_loader, val_loader, _ = get_dataloaders(image_dir, mask_dir, cfg, image_size)
    logger.info(f"Data → {len(train_loader)} train batches | {len(val_loader)} val batches")

    # ── Model ─────────────────────────────────────────────────────────
    from models.attention_unet import build_model
    model = build_model(cfg)

    # ── Loss / optimizer / scheduler ──────────────────────────────────
    from training.losses import build_criterion
    from training.trainer import build_optimizer, build_scheduler, Trainer
    criterion  = build_criterion(cfg)
    optimizer  = build_optimizer(model, cfg)
    scheduler  = build_scheduler(optimizer, cfg)

    # ── Train ─────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model, criterion=criterion, optimizer=optimizer,
        scheduler=scheduler, device=device, cfg=cfg,
        checkpoint_dir=ckpt_dir,
    )
    history = trainer.train(train_loader, val_loader)
    logger.info("Training complete. Checkpoints saved to: " + ckpt_dir)
    return history


# ─────────────────────────────────────────────────────────────────────────────
# Inference command
# ─────────────────────────────────────────────────────────────────────────────

def cmd_infer(args):
    cfg    = load_config(args.config)
    device = get_device()

    logger.info("=" * 60)
    logger.info("  INFERENCE PIPELINE")
    logger.info("=" * 60)

    # ── Load DICOM ────────────────────────────────────────────────────
    from preprocessing.dicom_loader import load_dicom_series
    volume, metadata = load_dicom_series(args.dicom)

    # ── Load model + run ──────────────────────────────────────────────
    from inference.segmentor import FibroidSegmentor
    ckpt = args.checkpoint or "models/checkpoints/attention_unet_best.pth"

    if not Path(ckpt).exists():
        logger.error(f"Checkpoint not found: {ckpt}")
        sys.exit(1)

    segmentor = FibroidSegmentor.from_checkpoint(ckpt, device=device, cfg=cfg)
    result    = segmentor.run(volume, metadata)

    # ── Print measurements ────────────────────────────────────────────
    meas = result["measurements"]
    print("\n" + "=" * 50)
    print("  FIBROID SEGMENTATION REPORT")
    print("=" * 50)
    print(f"  Fibroids detected : {meas['fibroid_count']}")
    print(f"  Total volume      : {meas['total_volume_cm3']:.3f} cm³  ({meas['total_volume_mm3']:.1f} mm³)")
    print(f"  Slices affected   : {len(meas['slices_affected'])}")
    if meas["per_fibroid"]:
        print("\n  Per-fibroid details:")
        for f in meas["per_fibroid"]:
            print(f"    Fibroid #{f['id']}: {f['volume_cm3']:.4f} cm³  "
                  f"| Ø {f['diameter_mm']:.1f} mm  "
                  f"| Centroid {f['centroid']}")
    print("=" * 50)

    # ── Save outputs ──────────────────────────────────────────────────
    out_dir = Path(cfg["paths"].get("outputs_dir", "outputs"))
    np.save(out_dir / "masks" / "segmentation_mask.npy", result["mask"])

    from visualization.visualizer_3d import build_plotly_mesh, save_plotly_html
    spacing = metadata.get("spacing", (1, 1, 1))
    fig3d   = build_plotly_mesh(result["mask"], spacing=spacing)
    save_plotly_html(fig3d, str(out_dir / "3d_models" / "fibroid_3d.html"))

    import json
    with open(out_dir / "reports" / "fibroid_report.json", "w") as f:
        json.dump({"metadata": metadata, "measurements": meas}, f, indent=2, default=str)

    logger.info(f"Outputs saved to {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Demo command
# ─────────────────────────────────────────────────────────────────────────────

def cmd_demo(args):
    logger.info("Running demo with synthetic data…")
    from utils.demo_data import generate_synthetic_volume, generate_synthetic_mask
    from preprocessing.preprocessor import MRIPreprocessor
    from inference.segmentor import compute_fibroid_measurements, generate_overlays
    from visualization.visualizer_3d import build_plotly_mesh, save_plotly_html, slice_viewer_figure

    # Generate
    volume   = generate_synthetic_volume(depth=64, size=256)
    mask_gt  = generate_synthetic_mask(volume)
    metadata = {"spacing": (0.8, 0.8, 2.5), "patient_id": "DEMO"}

    # Preprocess
    pp       = MRIPreprocessor()
    vol_proc, _ = pp.preprocess_volume(volume)

    # Demo "inference" (use ground truth as result)
    mask     = mask_gt
    meas     = compute_fibroid_measurements(mask, metadata)

    # 3D figure
    fig3d    = build_plotly_mesh(mask, spacing=metadata["spacing"])
    out_path = "outputs/3d_models/demo_fibroid_3d.html"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_plotly_html(fig3d, out_path)

    # Slice panel
    import matplotlib
    matplotlib.use("Agg")
    fig_slices = slice_viewer_figure(vol_proc, mask)
    fig_slices.savefig("outputs/demo_slices.png", dpi=120, bbox_inches="tight")

    print("\n" + "=" * 50)
    print("  DEMO COMPLETE")
    print("=" * 50)
    print(f"  Synthetic volume shape : {vol_proc.shape}")
    print(f"  Fibroids detected      : {meas['fibroid_count']}")
    print(f"  Total volume           : {meas['total_volume_cm3']:.3f} cm³")
    print(f"  3D model               : {out_path}")
    print(f"  Slice panel            : outputs/demo_slices.png")
    print("=" * 50)


# ─────────────────────────────────────────────────────────────────────────────
# Web command
# ─────────────────────────────────────────────────────────────────────────────

def cmd_web(args):
    import subprocess
    app_path = Path(__file__).parent / "web_interface" / "app.py"
    logger.info(f"Launching Streamlit: {app_path}")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Uterine Fibroid Segmentation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="Train Attention U-Net")
    p_train.add_argument("--image-dir", dest="image_dir", default=None)
    p_train.add_argument("--mask-dir",  dest="mask_dir",  default=None)

    # infer
    p_infer = sub.add_parser("infer", help="Run inference on DICOM folder")
    p_infer.add_argument("--dicom",      required=False, default="dataset/dicom")
    p_infer.add_argument("--checkpoint", required=False, default=None)

    # demo
    sub.add_parser("demo", help="Run demo with synthetic data")

    # web
    sub.add_parser("web", help="Launch Streamlit web interface")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "infer":
        cmd_infer(args)
    elif args.command == "demo":
        cmd_demo(args)
    elif args.command == "web":
        cmd_web(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
