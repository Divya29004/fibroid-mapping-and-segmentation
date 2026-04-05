"""
models/attention_unet.py
─────────────────────────
Attention U-Net for 2-D medical image segmentation.

Architecture overview
─────────────────────
                        ┌───────────────────────────┐
Input (1, H, W)         │      ENCODER (backbone)    │
 → Conv Block E1  ──────┤  64 → 128 → 256 → 512 feat │
   ↓ MaxPool            └───────────────────────────┘
 → Conv Block E2              │ skip connections
   ↓ MaxPool                  ↓
 → Conv Block E3         Attention Gate
   ↓ MaxPool               recalibrates skip
 → Bottleneck (1024)      before concatenation
                          ↓
                       DECODER
                  Up-conv + Attn-skip + Conv Block
                  (512 → 256 → 128 → 64)
                          ↓
                   1×1 Conv → Sigmoid → Mask

Key components
──────────────
• DoubleConv    : Conv→BN→ReLU × 2
• Down          : MaxPool + DoubleConv
• Up            : BilinearUpsample + DoubleConv
• AttentionGate : Soft-attention on skip features
• AttentionUNet : Full model gluing the above together
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Building Blocks
# ─────────────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv2d→BatchNorm→ReLU layers (the U-Net workhorse)."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None, dropout: float = 0.0):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        layers = [
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Down(nn.Module):
    """Encoder step: 2×2 MaxPool then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """
    Decoder step: bilinear upsampling → concatenate with attention-gated skip
    → DoubleConv.
    """

    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True, dropout: float = 0.0):
        super().__init__()
        if bilinear:
            self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2, dropout=dropout)
        else:
            self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims differ (edge case with odd input sizes)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                       diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class AttentionGate(nn.Module):
    """
    Soft-attention gate that filters the skip-connection features.

    Given:
      g  – gating signal from the coarser (deeper) level  (B, F_g, H, W)
      x  – skip-connection features from encoder          (B, F_l, H, W)

    It learns a spatial attention map α ∈ [0,1] and returns x * α.

    Reference: Oktay et al. (2018) "Attention U-Net"
               https://arxiv.org/abs/1804.03999
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        """
        Parameters
        ----------
        F_g   : channels in the gating signal (from decoder path)
        F_l   : channels in the skip connection (from encoder path)
        F_int : intermediate channel size (typically F_l // 2)
        """
        super().__init__()
        # 1×1 convolutions to project g and x into the same space
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        # ψ projects the combined feature to a single-channel attention map
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # Upsample g1 to match x1 spatial size if needed
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=True)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)        # attention map α
        return x * psi             # re-weighted skip features


class OutConv(nn.Module):
    """Final 1×1 convolution → single-channel probability map."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# Attention U-Net
# ─────────────────────────────────────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """
    Attention U-Net (Oktay et al., 2018).

    Parameters
    ----------
    in_channels  : number of input channels (1 for MRI grayscale)
    out_channels : number of output channels (1 for binary segmentation)
    features     : list of feature sizes for each encoder level
    bilinear     : use bilinear upsampling (True) vs transposed conv (False)
    dropout      : dropout probability inside DoubleConv blocks
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: list = None,
        bilinear: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.features     = features

        # ── Encoder ───────────────────────────────────────────────────
        self.inc   = DoubleConv(in_channels, features[0], dropout=dropout)     # E1
        self.down1 = Down(features[0], features[1], dropout=dropout)           # E2
        self.down2 = Down(features[1], features[2], dropout=dropout)           # E3
        self.down3 = Down(features[2], features[3], dropout=dropout)           # E4

        # ── Bottleneck ────────────────────────────────────────────────
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[3] * 2 // factor, dropout=dropout)

        # ── Attention Gates ───────────────────────────────────────────
        # Each gate sits between the decoder gating signal and the encoder skip
        self.attn1 = AttentionGate(
            F_g=features[3],
            F_l=features[3],
            F_int=features[3] // 2,
        )
        self.attn2 = AttentionGate(
            F_g=features[2],
            F_l=features[2],
            F_int=features[2] // 2,
        )
        self.attn3 = AttentionGate(
            F_g=features[1],
            F_l=features[1],
            F_int=features[1] // 2,
        )
        self.attn4 = AttentionGate(
            F_g=features[0],
            F_l=features[0],
            F_int=features[0] // 2,
        )

        # ── Decoder ───────────────────────────────────────────────────
        self.up1 = Up(features[3] * 2, features[3] // factor, bilinear, dropout)
        self.up2 = Up(features[3],     features[2] // factor, bilinear, dropout)
        self.up3 = Up(features[2],     features[1] // factor, bilinear, dropout)
        self.up4 = Up(features[1],     features[0],           bilinear, dropout)

        # ── Output ────────────────────────────────────────────────────
        self.outc = OutConv(features[0], out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C, H, W)

        Returns
        -------
        logits : (B, out_channels, H, W)  – raw logits (no sigmoid)
        """
        # ── Encode ────────────────────────────────────────────────────
        x1 = self.inc(x)        # (B, 64,  H,   W)
        x2 = self.down1(x1)     # (B, 128, H/2, W/2)
        x3 = self.down2(x2)     # (B, 256, H/4, W/4)
        x4 = self.down3(x3)     # (B, 512, H/8, W/8)
        x5 = self.down4(x4)     # (B, 1024,H/16,W/16) — bottleneck

        # ── Decode with attention-gated skips ─────────────────────────
        s4 = self.attn1(g=x5, x=x4)
        d4 = self.up1(x5, s4)   # (B, 512, H/8, W/8)

        s3 = self.attn2(g=d4, x=x3)
        d3 = self.up2(d4, s3)   # (B, 256, H/4, W/4)

        s2 = self.attn3(g=d3, x=x2)
        d2 = self.up3(d3, s2)   # (B, 128, H/2, W/2)

        s1 = self.attn4(g=d2, x=x1)
        d1 = self.up4(d2, s1)   # (B, 64,  H,   W)

        logits = self.outc(d1)  # (B, 1,   H,   W)
        return logits

    # ── Convenience methods ───────────────────────────────────────────────

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return binary mask (0/1) for input x."""
        with torch.no_grad():
            logits = self.forward(x)
            probs  = torch.sigmoid(logits)
            return (probs > threshold).float()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(cfg: dict) -> AttentionUNet:
    """Instantiate the model from a config dict."""
    m_cfg = cfg.get("model", {})
    model = AttentionUNet(
        in_channels  = m_cfg.get("in_channels",  1),
        out_channels = m_cfg.get("out_channels", 1),
        features     = m_cfg.get("features",     [64, 128, 256, 512]),
        dropout      = m_cfg.get("dropout",      0.2),
        bilinear     = True,
    )
    print(f"[AttentionUNet] Parameters: {model.count_parameters():,}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity-check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = AttentionUNet()
    dummy = torch.randn(2, 1, 256, 256)
    out   = model(dummy)
    print(f"Input : {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Parameters: {model.count_parameters():,}")
