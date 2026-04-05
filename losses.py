"""
training/losses.py
───────────────────
Loss functions for binary medical image segmentation.

  • DiceLoss         – overlap-based loss, good for class imbalance
  • BCEDiceLoss      – weighted sum of BCE + Dice (default)
  • FocalDiceLoss    – Focal loss + Dice for heavily imbalanced data
  • dice_score()     – standalone metric function
  • iou_score()      – Intersection-over-Union metric
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Dice Loss
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Differentiable Dice Loss for binary segmentation.

        DiceLoss = 1 - (2 * |P ∩ T| + smooth) / (|P| + |T| + smooth)

    Parameters
    ----------
    smooth  : small constant to avoid division by zero (default 1.0)
    sigmoid : apply sigmoid to logits before computing loss
    """

    def __init__(self, smooth: float = 1.0, sigmoid: bool = True):
        super().__init__()
        self.smooth  = smooth
        self.sigmoid = sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (B, 1, H, W) – raw model output
        targets : (B, 1, H, W) – binary ground truth {0, 1}
        """
        if self.sigmoid:
            preds = torch.sigmoid(logits)
        else:
            preds = logits

        # Flatten spatial dims
        preds   = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            preds.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


# ─────────────────────────────────────────────────────────────────────────────
# Combined BCE + Dice Loss
# ─────────────────────────────────────────────────────────────────────────────

class BCEDiceLoss(nn.Module):
    """
    Weighted combination of Binary Cross-Entropy and Dice Loss.

        Loss = α * BCE + β * DiceLoss

    This combination provides:
      • BCE  → pixel-wise classification gradient (smooth, stable)
      • Dice → region-level overlap (handles class imbalance)

    Parameters
    ----------
    dice_weight : α (default 0.5)
    bce_weight  : β (default 0.5)
    smooth      : Dice smoothing constant
    pos_weight  : optional class weight for BCE (handles imbalance)
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight:  float = 0.5,
        smooth:      float = 1.0,
        pos_weight:  float = None,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight  = bce_weight
        self.dice_loss   = DiceLoss(smooth=smooth, sigmoid=True)

        pw = torch.tensor([pos_weight]) if pos_weight is not None else None
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce  = self.bce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


# ─────────────────────────────────────────────────────────────────────────────
# Focal + Dice Loss  (useful for very small fibroids)
# ─────────────────────────────────────────────────────────────────────────────

class FocalDiceLoss(nn.Module):
    """
    Focal Loss + Dice Loss combination.
    Focal loss down-weights easy examples, focusing on hard mis-classified pixels.

    Parameters
    ----------
    gamma       : focusing parameter (default 2.0)
    alpha       : class weight for positive class (default 0.75)
    dice_weight : weight for Dice component
    focal_weight: weight for Focal component
    """

    def __init__(
        self,
        gamma:        float = 2.0,
        alpha:        float = 0.75,
        dice_weight:  float = 0.5,
        focal_weight: float = 0.5,
        smooth:       float = 1.0,
    ):
        super().__init__()
        self.gamma        = gamma
        self.alpha        = alpha
        self.dice_weight  = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss    = DiceLoss(smooth=smooth, sigmoid=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # ── Focal component ───────────────────────────────────────────
        bce     = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs   = torch.sigmoid(logits)
        p_t     = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal   = alpha_t * (1 - p_t) ** self.gamma * bce
        focal   = focal.mean()

        # ── Dice component ────────────────────────────────────────────
        dice = self.dice_loss(logits, targets)

        return self.focal_weight * focal + self.dice_weight * dice


# ─────────────────────────────────────────────────────────────────────────────
# Metric functions (not differentiable – used during evaluation only)
# ─────────────────────────────────────────────────────────────────────────────

def dice_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> float:
    """
    Compute Dice similarity coefficient.

        DSC = (2 * |P ∩ T| + smooth) / (|P| + |T| + smooth)

    Parameters
    ----------
    preds   : (B, 1, H, W) float – probabilities or binary predictions
    targets : (B, 1, H, W) float – binary ground truth
    """
    preds   = (preds > 0.5).float().view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum().item()
    return (2.0 * intersection + smooth) / (preds.sum().item() + targets.sum().item() + smooth)


def iou_score(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> float:
    """
    Compute Intersection-over-Union (Jaccard index).

        IoU = |P ∩ T| / (|P ∪ T|) = |P ∩ T| / (|P| + |T| - |P ∩ T|)
    """
    preds   = (preds > 0.5).float().view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum().item()
    union        = preds.sum().item() + targets.sum().item() - intersection
    return (intersection + smooth) / (union + smooth)


def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Pixel-wise accuracy (correct pixels / total pixels)."""
    preds   = (preds > 0.5).float()
    correct = (preds == targets).float().sum().item()
    total   = targets.numel()
    return correct / total


def build_criterion(cfg: dict) -> nn.Module:
    """Build the loss function from config."""
    loss_cfg = cfg.get("loss", {})
    return BCEDiceLoss(
        dice_weight = loss_cfg.get("dice_weight", 0.5),
        bce_weight  = loss_cfg.get("bce_weight",  0.5),
        smooth      = loss_cfg.get("dice_smooth",  1.0),
    )
