"""
training/trainer.py
────────────────────
Full training loop with:
  • Mixed-precision training (torch.cuda.amp)
  • Early stopping
  • Learning rate scheduling
  • Per-epoch metrics (Dice, IoU, Accuracy)
  • Checkpoint saving (best + latest)
  • Loss/metric curves saved as PNG
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from training.losses import dice_score, iou_score, pixel_accuracy

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Trainer class
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Manages the full training & validation lifecycle.

    Parameters
    ----------
    model           : AttentionUNet instance
    criterion       : combined loss function
    optimizer       : torch optimizer
    scheduler       : LR scheduler (optional)
    device          : "cuda" | "cpu"
    cfg             : full config dict
    checkpoint_dir  : where to save .pth files
    """

    def __init__(
        self,
        model:          nn.Module,
        criterion:      nn.Module,
        optimizer:      torch.optim.Optimizer,
        scheduler,
        device:         str,
        cfg:            Dict,
        checkpoint_dir: str = "models/checkpoints",
    ):
        self.model          = model.to(device)
        self.criterion      = criterion
        self.optimizer      = optimizer
        self.scheduler      = scheduler
        self.device         = device
        self.cfg            = cfg
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        train_cfg = cfg.get("training", {})
        self.epochs                  = train_cfg.get("epochs", 100)
        self.mixed_precision         = train_cfg.get("mixed_precision", True) and (device == "cuda")
        self.gradient_clip           = train_cfg.get("gradient_clip", 1.0)
        self.early_stopping_patience = train_cfg.get("early_stopping_patience", 15)
        self.save_best_only          = train_cfg.get("save_best_only", True)

        self.scaler = GradScaler(enabled=self.mixed_precision)

        # ── History ───────────────────────────────────────────────────
        self.history = {
            "train_loss": [], "val_loss": [],
            "train_dice": [], "val_dice": [],
            "train_iou":  [], "val_iou":  [],
        }
        self.best_val_loss    = float("inf")
        self.best_val_dice    = 0.0
        self.patience_counter = 0

    # ── Public API ────────────────────────────────────────────────────────

    def train(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
    ) -> Dict:
        """
        Run the full training loop.

        Returns
        -------
        history dict with loss/metric curves.
        """
        logger.info(f"Training on {self.device} for {self.epochs} epochs")
        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            # ── Train ─────────────────────────────────────────────────
            train_metrics = self._train_epoch(train_loader, epoch)
            val_metrics   = self._val_epoch(val_loader, epoch)

            # ── Scheduler step ────────────────────────────────────────
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            # ── Log ───────────────────────────────────────────────────
            lr = self.optimizer.param_groups[0]["lr"]
            self._log_epoch(epoch, train_metrics, val_metrics, lr)

            # ── Record history ────────────────────────────────────────
            for k in ["loss", "dice", "iou"]:
                self.history[f"train_{k}"].append(train_metrics[k])
                self.history[f"val_{k}"].append(val_metrics[k])

            # ── Checkpoint ────────────────────────────────────────────
            improved = val_metrics["dice"] > self.best_val_dice
            if improved:
                self.best_val_dice = val_metrics["dice"]
                self.best_val_loss = val_metrics["loss"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_metrics, tag="best")
                logger.info(f"  ✓ New best Dice: {self.best_val_dice:.4f} – checkpoint saved")
            else:
                self.patience_counter += 1

            if not self.save_best_only:
                self._save_checkpoint(epoch, val_metrics, tag="latest")

            # ── Early stopping ────────────────────────────────────────
            if self.patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed/60:.1f} min | Best Dice: {self.best_val_dice:.4f}")
        self._save_curves()
        return self.history

    # ── Private helpers ───────────────────────────────────────────────────

    def _train_epoch(self, loader: DataLoader, epoch: int) -> Dict:
        self.model.train()
        running = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "acc": 0.0}

        pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
        for batch in pbar:
            images = batch["image"].to(self.device)
            masks  = batch["mask"].to(self.device)

            self.optimizer.zero_grad()
            with autocast(enabled=self.mixed_precision):
                logits = self.model(images)
                loss   = self.criterion(logits, masks)

            self.scaler.scale(loss).backward()
            if self.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            preds = torch.sigmoid(logits).detach()
            running["loss"] += loss.item()
            running["dice"] += dice_score(preds, masks)
            running["iou"]  += iou_score(preds, masks)
            running["acc"]  += pixel_accuracy(preds, masks)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        n = len(loader)
        return {k: v / n for k, v in running.items()}

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader, epoch: int) -> Dict:
        self.model.eval()
        running = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "acc": 0.0}

        for batch in tqdm(loader, desc=f"Epoch {epoch:03d} [ Val ]", leave=False):
            images = batch["image"].to(self.device)
            masks  = batch["mask"].to(self.device)

            logits = self.model(images)
            loss   = self.criterion(logits, masks)
            preds  = torch.sigmoid(logits)

            running["loss"] += loss.item()
            running["dice"] += dice_score(preds, masks)
            running["iou"]  += iou_score(preds, masks)
            running["acc"]  += pixel_accuracy(preds, masks)

        n = len(loader)
        return {k: v / n for k, v in running.items()}

    def _log_epoch(self, epoch, train_m, val_m, lr):
        logger.info(
            f"Epoch {epoch:03d}/{self.epochs} | "
            f"Train loss: {train_m['loss']:.4f}  Dice: {train_m['dice']:.4f}  IoU: {train_m['iou']:.4f} | "
            f"Val   loss: {val_m['loss']:.4f}  Dice: {val_m['dice']:.4f}  IoU: {val_m['iou']:.4f} | "
            f"LR: {lr:.2e}"
        )

    def _save_checkpoint(self, epoch: int, metrics: Dict, tag: str = "best") -> None:
        ckpt = {
            "epoch":      epoch,
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics":    metrics,
            "config":     self.cfg,
        }
        path = self.checkpoint_dir / f"attention_unet_{tag}.pth"
        torch.save(ckpt, path)

    def _save_curves(self) -> None:
        """Save training/validation loss and Dice curves as a PNG."""
        epochs = range(1, len(self.history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Training Curves – Attention U-Net Fibroid Segmentation", fontsize=13)

        # Loss
        axes[0].plot(epochs, self.history["train_loss"], label="Train Loss", color="#E74C3C")
        axes[0].plot(epochs, self.history["val_loss"],   label="Val Loss",   color="#3498DB")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("BCE+Dice Loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Dice
        axes[1].plot(epochs, self.history["train_dice"], label="Train Dice", color="#E74C3C")
        axes[1].plot(epochs, self.history["val_dice"],   label="Val Dice",   color="#3498DB")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Dice Score")
        axes[1].set_title("Dice Score")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = self.checkpoint_dir / "training_curves.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Training curves saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Factory helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: Dict) -> torch.optim.Optimizer:
    train_cfg = cfg.get("training", {})
    lr    = train_cfg.get("learning_rate", 1e-4)
    wd    = train_cfg.get("weight_decay",  1e-4)
    name  = train_cfg.get("optimizer",     "adam")

    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(optimizer, cfg: Dict):
    train_cfg = cfg.get("training", {})
    name = train_cfg.get("scheduler", "cosine")

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg.get("scheduler_T_max", 100)
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )
    return None
