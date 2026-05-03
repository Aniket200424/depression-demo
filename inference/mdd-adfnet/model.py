"""
MDD-ADFNet model architecture.

Copy these classes from mddwalachalgya.ipynb Cell 10:
  - DropPath
  - MultiScaleTemporalEncoder
  - AsymmetricCrossModalAttention
  - AdaptiveModalGate
  - TemporalPyramidPooling
  - ADFNet                   ← main model class

Add at top:
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

Config:
    A_DIM   = 128   (VGGish)
    V_DIM   = 45    (OpenFace AU + pose + gaze)
    MAX_LEN = 512
    N_FOLDS = 10
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── PUT YOUR MODEL CLASSES HERE ───────────────────────────────────────────────
# Copy from mddwalachalgya.ipynb Cell 10
class DropPath(nn.Module):
    """Stochastic depth."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand  = torch.rand(shape, device=x.device)
        rand  = torch.floor(rand + keep)
        return x * rand / keep


class MultiScaleTemporalEncoder(nn.Module):
    """MSTE: parallel dilated convs (d=1,2,4) + residual."""
    def __init__(self, in_dim, d_model, dropout=0.2):
        super().__init__()
        branch_dim = d_model // 3
        self.proj  = nn.Linear(in_dim, d_model)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, branch_dim, kernel_size=3,
                          dilation=2**i, padding=2**i),
                nn.GELU(),
                nn.Dropout(dropout)
            ) for i in range(3)
        ])
        self.remainder = d_model - branch_dim * 3
        self.residual_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x  = self.proj(x)
        xc = x.permute(0, 2, 1)
        outs = [b(xc).permute(0, 2, 1) for b in self.branches]
        if self.remainder > 0:
            outs.append(x[:, :, :self.remainder])
        out = torch.cat(outs, dim=-1)
        return self.norm(out + self.residual_proj(x))


class AsymmetricCrossModalAttention(nn.Module):
    """ACMA: asymmetric cross-attention + self-attention per modality."""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.a_cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.v_cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.a_self  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.v_self  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_v = nn.LayerNorm(d_model)
        self.drop   = nn.Dropout(dropout)

    def forward(self, a, v, mask=None):
        key_mask = (~mask) if mask is not None else None
        a_cross, _ = self.a_cross(a, v, v, key_padding_mask=key_mask)
        v_cross, _ = self.v_cross(v, a, a, key_padding_mask=key_mask)
        a_self,  _ = self.a_self(a, a, a, key_padding_mask=key_mask)
        v_self,  _ = self.v_self(v, v, v, key_padding_mask=key_mask)
        a_out = self.norm_a(a + self.drop(a_cross) + self.drop(a_self))
        v_out = self.norm_v(v + self.drop(v_cross) + self.drop(v_self))
        return a_out, v_out


class AdaptiveModalGate(nn.Module):
    """AMG: sigmoid gate over pooled features."""
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, a, v):
        g = self.gate(torch.cat([a, v], dim=-1))
        return g * a + (1 - g) * v, g


class TemporalPyramidPooling(nn.Module):
    """TPP: pool at multiple granularities (full / halves / quarters)."""
    def __init__(self, d_model, levels=(1, 2, 4)):
        super().__init__()
        self.levels = levels
        self.proj   = nn.Linear(d_model * len(levels), d_model)
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        pools = []
        for lvl in self.levels:
            seg = max(1, T // lvl)
            segs = []
            for s in range(lvl):
                chunk = x[:, s*seg:(s+1)*seg, :]
                if mask is not None:
                    m = mask[:, s*seg:(s+1)*seg].float().unsqueeze(-1)
                    valid = m.sum(dim=1).clamp(min=1)
                    segs.append((chunk * m).sum(dim=1) / valid)
                else:
                    segs.append(chunk.mean(dim=1))
            pools.append(torch.stack(segs, dim=1).mean(dim=1))
        concat = torch.cat(pools, dim=-1)
        return self.norm(self.proj(concat))


class FFN(nn.Module):
    def __init__(self, d_model, ff_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(x + self.net(x))


# ═════════════════════════════════════════════════════════════════
#  ADFNet — Full Model
# ═════════════════════════════════════════════════════════════════
class ADFNetBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_dim, dropout, dp_rate):
        super().__init__()
        self.attn  = AsymmetricCrossModalAttention(d_model, n_heads, dropout)
        self.ffn_a = FFN(d_model, ff_dim, dropout)
        self.ffn_v = FFN(d_model, ff_dim, dropout)
        self.dp    = DropPath(dp_rate)

    def forward(self, a, v, mask=None):
        a2, v2 = self.attn(a, v, mask)
        a = a + self.dp(a2 - a)
        v = v + self.dp(v2 - v)
        a = self.ffn_a(a)
        v = self.ffn_v(v)
        return a, v


class ADFNet(nn.Module):
    def __init__(self, a_dim, v_dim, d_model=128, n_heads=4,
                 n_layers=3, ff_dim=256, dropout=0.3, dp_rate=0.1,
                 n_classes=2):
        super().__init__()
        self.a_enc = MultiScaleTemporalEncoder(a_dim, d_model, dropout)
        self.v_enc = MultiScaleTemporalEncoder(v_dim, d_model, dropout)
        dp_rates = np.linspace(0, dp_rate, n_layers).tolist()
        self.blocks = nn.ModuleList([
            ADFNetBlock(d_model, n_heads, ff_dim, dropout, dp_rates[i])
            for i in range(n_layers)
        ])
        self.tpp_a = TemporalPyramidPooling(d_model)
        self.tpp_v = TemporalPyramidPooling(d_model)
        self.gate  = AdaptiveModalGate(d_model)
        self.head  = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, a, v, mask=None):
        a = self.a_enc(a)
        v = self.v_enc(v)
        for blk in self.blocks:
            a, v = blk(a, v, mask)
        a_pool = self.tpp_a(a, mask)
        v_pool = self.tpp_v(v, mask)
        fused, gate_w = self.gate(a_pool, v_pool)
        logits = self.head(fused)
        return logits, fused, gate_w
