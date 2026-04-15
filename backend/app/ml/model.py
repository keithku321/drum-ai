"""
model.py — CRNN Architecture for Drum Transcription

Architecture
────────────

    Input: (B, 1, n_mels, T)
      │
      ▼
    ┌───────────────────────────────┐
    │  CNN Encoder                  │   Extracts local spectral features.
    │                               │   Three ConvBlocks, each with:
    │  ConvBlock × 3                │     Conv2d → BN → ELU → Dropout2d
    │  + frequency-only MaxPool     │   Frequency dimension is halved after
    │                               │   each block; time dimension unchanged.
    └───────────┬───────────────────┘
                │ (B, 128, n_mels//8, T)
                │ reshape → (B, T, 128 * n_mels//8)
                │ Linear projection → (B, T, 256)
                ▼
    ┌───────────────────────────────┐
    │  BiGRU Stack (2 layers)       │   Captures long-range temporal context.
    │                               │   Bidirectional: forward + backward pass.
    │  Layer 1: BiGRU(256→128)      │   Output: (B, T, 256)  [128 × 2 dirs]
    │  Layer 2: BiGRU(256→128)      │   Output: (B, T, 256)
    │  + residual connection        │   Residual skips the GRU stack entirely
    └───────────┬───────────────────┘   so gradients flow directly to CNN.
                │ (B, T, 256)
                ▼
    ┌───────────────────────────────┐
    │  Classification Head          │
    │                               │
    │  LayerNorm → Dropout          │
    │  Linear(256 → n_classes)      │
    │  Sigmoid                      │   Multi-label: each class independently
    └───────────┬───────────────────┘   predicted in [0, 1].
                │
                ▼
    Output: (B, T, n_classes)   ← probability per instrument per frame

Design notes
────────────
  • ELU instead of ReLU: smoother gradient around zero, better for spectrograms.
  • Frequency-only pooling (kernel=(2,1)): preserves full time resolution
    through the CNN so the RNN sees a dense sequence.
  • BiGRU with residual: bidirectionality helps the model see upcoming onsets
    (important for cymbal build-ups); the residual stabilises deep training.
  • Sigmoid (not Softmax): instruments are independent — kick+hihat can
    both be 0.9 on the same frame.
  • No final activation in logit mode (`return_logits=True`) for numerical
    stability when using BCEWithLogitsLoss during training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    n_mels:       int         = 84     # must match MelConfig.n_mels
    n_classes:    int         = 4      # len(instruments)
    seq_len:      int         = 25     # must match MelConfig.seq_len

    # CNN
    cnn_channels: List[int]   = field(default_factory=lambda: [32, 64, 128])
    cnn_dropout:  float       = 0.1

    # RNN
    rnn_hidden:   int         = 128    # hidden units per direction
    rnn_layers:   int         = 2
    rnn_dropout:  float       = 0.3

    # Head
    head_dropout: float       = 0.3

    @property
    def cnn_freq_out(self) -> int:
        """Frequency dimension after all CNN frequency-pooling layers."""
        f = self.n_mels
        for _ in self.cnn_channels:
            f = f // 2
        return max(f, 1)

    @property
    def cnn_feature_dim(self) -> int:
        """Flattened feature dim fed into the linear projection."""
        return self.cnn_channels[-1] * self.cnn_freq_out

    @property
    def rnn_output_dim(self) -> int:
        """BiGRU output = hidden × 2 directions."""
        return self.rnn_hidden * 2


# ─── Building blocks ──────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    One CNN stage: Conv2d → BatchNorm → ELU → Dropout2d → MaxPool (freq only).

    The frequency dimension is halved; time dimension is unchanged.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch,
            kernel_size=3, padding=1, bias=False,  # bias=False since BN follows
        )
        self.bn      = nn.BatchNorm2d(out_ch)
        self.act     = nn.ELU(inplace=True)
        self.drop    = nn.Dropout2d(p=dropout)
        self.pool    = nn.MaxPool2d(kernel_size=(2, 1))  # halve freq, keep time

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, F, T)
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pool(x)
        return x   # (B, C_out, F//2, T)


class BiGRULayer(nn.Module):
    """
    Single bidirectional GRU layer with optional residual connection.

    Residual is applied when input and output dimensions match
    (i.e. input_size == hidden_size * 2).
    """

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout  = nn.Dropout(p=dropout)
        self.residual = (input_size == hidden_size * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_size)
        out, _ = self.gru(x)         # (B, T, hidden*2)
        out    = self.dropout(out)
        if self.residual:
            out = out + x            # skip connection
        return out


# ─── CRNN ─────────────────────────────────────────────────────────────────────

class CRNN(nn.Module):
    """
    Convolutional-Recurrent Neural Network for multi-label drum transcription.

    Parameters
    ----------
    cfg : ModelConfig
        Architecture hyperparameters.
    return_logits : bool
        If True, skip the final Sigmoid and return raw logits.
        Use True during training with BCEWithLogitsLoss (numerically stable);
        use False (default) during inference for probabilities.

    Input
    -----
    x : (batch, 1, n_mels, seq_len)

    Output
    ------
    (batch, seq_len, n_classes)  — probabilities in [0,1] or raw logits
    """

    def __init__(self, cfg: ModelConfig = ModelConfig(),
                 return_logits: bool = False):
        super().__init__()
        self.cfg           = cfg
        self.return_logits = return_logits

        # ── CNN encoder ──────────────────────────────────────────────────────
        cnn_blocks = []
        in_ch = 1
        for out_ch in cfg.cnn_channels:
            cnn_blocks.append(ConvBlock(in_ch, out_ch, dropout=cfg.cnn_dropout))
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_blocks)

        # ── Linear projection: CNN features → RNN input size ─────────────────
        # Projects (B, T, cnn_feature_dim) → (B, T, rnn_output_dim)
        # so the residual connection in BiGRULayer can be applied.
        self.proj = nn.Linear(cfg.cnn_feature_dim, cfg.rnn_output_dim)

        # ── BiGRU stack ───────────────────────────────────────────────────────
        rnn_layers = []
        for i in range(cfg.rnn_layers):
            rnn_layers.append(
                BiGRULayer(
                    input_size=cfg.rnn_output_dim,
                    hidden_size=cfg.rnn_hidden,
                    dropout=cfg.rnn_dropout if i < cfg.rnn_layers - 1 else 0.0,
                )
            )
        self.rnn = nn.Sequential(*rnn_layers)

        # ── Classification head ───────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.rnn_output_dim),
            nn.Dropout(p=cfg.head_dropout),
            nn.Linear(cfg.rnn_output_dim, cfg.n_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming init for Conv/Linear; orthogonal init for GRU weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="leaky_relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, p in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(p)
                    elif "bias" in name:
                        nn.init.zeros_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 1, n_mels, T)
        """
        B, C, n_freq, T = x.shape

        # ── CNN ───────────────────────────────────────────────────────────────
        feat = self.cnn(x)            # (B, C_last, n_freq//8, T)
        # Flatten frequency × channel, keep time last
        _, C2, F2, T2 = feat.shape
        feat = feat.permute(0, 3, 1, 2)          # (B, T, C_last, n_freq//8)
        feat = feat.reshape(B, T2, C2 * F2)      # (B, T, cnn_feature_dim)

        # ── Project to RNN dim ────────────────────────────────────────────────
        feat = self.proj(feat)        # (B, T, rnn_output_dim)
        feat = F.elu(feat)

        # ── RNN ───────────────────────────────────────────────────────────────
        # The Sequential wraps individual BiGRULayer modules, each of which
        # expects (B, T, D) and returns (B, T, D).
        rnn_out = feat
        for layer in self.rnn:
            rnn_out = layer(rnn_out)  # (B, T, rnn_output_dim)

        # ── Head ──────────────────────────────────────────────────────────────
        logits = self.head(rnn_out)   # (B, T, n_classes)

        if self.return_logits:
            return logits
        return torch.sigmoid(logits)


# ─── Model factory + parameter count ─────────────────────────────────────────

def build_model(n_mels: int = 84,
                n_classes: int = 4,
                seq_len: int = 25,
                return_logits: bool = True) -> CRNN:
    """
    Convenience factory — builds a CRNN with sensible defaults.

    Parameters
    ----------
    n_mels : int         Must match MelConfig.n_mels
    n_classes : int      len(instruments)
    seq_len : int        Must match MelConfig.seq_len
    return_logits : bool True for training, False for inference
    """
    cfg = ModelConfig(n_mels=n_mels, n_classes=n_classes, seq_len=seq_len)
    return CRNN(cfg, return_logits=return_logits)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: CRNN) -> str:
    cfg = model.cfg
    lines = [
        "─" * 55,
        f"  CRNN — Drum Transcription",
        "─" * 55,
        f"  Input          : (B, 1, {cfg.n_mels}, {cfg.seq_len})",
        f"  CNN channels   : {cfg.cnn_channels}",
        f"  CNN freq out   : {cfg.cnn_freq_out}  ({cfg.n_mels} → after {len(cfg.cnn_channels)} pools)",
        f"  CNN feature dim: {cfg.cnn_feature_dim}",
        f"  RNN            : BiGRU × {cfg.rnn_layers}  hidden={cfg.rnn_hidden}  → {cfg.rnn_output_dim}",
        f"  Output         : (B, {cfg.seq_len}, {cfg.n_classes})",
        f"  Parameters     : {count_parameters(model):,}",
        "─" * 55,
    ]
    return "\n".join(lines)


# ─── Loss ─────────────────────────────────────────────────────────────────────

class FocalBCELoss(nn.Module):
    """
    Focal Binary Cross-Entropy Loss for imbalanced multi-label classification.

    Standard BCE penalises every wrong prediction equally.
    Focal loss reduces the relative loss for well-classified examples so
    the model focuses on hard, uncertain examples — especially useful here
    because hi-hat fires 3-5× more often than kick or snare, making most
    "not-kick" frames easy negatives that dominate the gradient.

    L = -α · (1 − p_t)^γ · log(p_t)

    Parameters
    ----------
    gamma : float   Focusing exponent. 0 = standard BCE. 2 = typical focal.
    pos_weight : Tensor or None
        Per-class weight for positive samples (from DataLoader factory).
        Compensates for class imbalance in addition to focal weighting.
    """

    def __init__(self, gamma: float = 2.0,
                 pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        # logits, targets: (B, T, n_classes)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight.to(logits.device)
                       if self.pos_weight is not None else None,
            reduction="none",
        )
        prob = torch.sigmoid(logits).detach()
        p_t  = prob * targets + (1 - prob) * (1 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = (focal_weight * bce).mean()
        return loss
