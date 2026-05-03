"""
dvlog-tcn model architecture.

Copy these classes from depression_nb1_top3.ipynb:

From Cell 7 (SeGCaTCT helpers):
  - TemporalPyramidPooling

From Cell 11 (TCN):
  - CausalConv1d
  - TCNResidualBlock
  - TCN                  ← main model class

Add at top:
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

Remove all sanity-check/print code at the bottom of each cell.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── PUT YOUR MODEL CLASSES HERE ───────────────────────────────────────────────
# Copy TemporalPyramidPooling from Cell 7
# Copy CausalConv1d, TCNResidualBlock, TCN from Cell 11



class CausalConv1d(nn.Module):
    """Causal 1D conv: pads only on the left so output[t] only depends on input[<=t].
    But for sequence classification (not generation) we use symmetric padding."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1, dropout=0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn   = nn.BatchNorm1d(out_ch)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        return self.drop(self.act(self.bn(self.conv(x))))

class TCNResidualBlock(nn.Module):
    """Two stacked causal convs + residual + dropout."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.1):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch,  out_ch, kernel_size, dilation, dropout)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation, dropout)
        self.proj  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x):
        return self.conv2(self.conv1(x)) + self.proj(x)

class TCN(nn.Module):
    """Temporal Convolutional Network.
    Per-modality TCN encoders → concat → final TCN → temporal pyramid pool → head.
    """
    def __init__(self, a_dim=25, v_dim=136,
                 hidden=128, n_blocks=5, kernel_size=5,
                 dropout=0.2, max_len=300):
        super().__init__()
        self.a_dim = a_dim; self.v_dim = v_dim
        self.a_proj = nn.Conv1d(a_dim, hidden, 1)
        self.v_proj = nn.Conv1d(v_dim, hidden, 1)
        # Per-modality TCN stack with exponentially increasing dilation
        dilations = [2**i for i in range(n_blocks)]
        self.a_blocks = nn.ModuleList([
            TCNResidualBlock(hidden, hidden, kernel_size, d, dropout) for d in dilations])
        self.v_blocks = nn.ModuleList([
            TCNResidualBlock(hidden, hidden, kernel_size, d, dropout) for d in dilations])
        # Joint TCN after concat
        self.joint = nn.ModuleList([
            TCNResidualBlock(hidden*2 if i == 0 else hidden, hidden, kernel_size, d, dropout)
            for i, d in enumerate(dilations[:3])])
        self.tpp  = TemporalPyramidPooling(hidden, scales=(1,2,4,8))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden//2), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(hidden//2),
            nn.Linear(hidden//2, 2))
        self._init_weights()
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self, x, lengths):
        B, T, _ = x.shape
        # x: (B, T, A+V)  → split → permute to (B, C, T) for Conv1d
        a = x[:, :, :self.a_dim].transpose(1, 2)   # (B, A, T)
        v = x[:, :, self.a_dim:].transpose(1, 2)   # (B, V, T)
        a = self.a_proj(a); v = self.v_proj(v)     # (B, hidden, T)
        for blk in self.a_blocks: a = blk(a)
        for blk in self.v_blocks: v = blk(v)
        h = torch.cat([a, v], dim=1)                # (B, 2*hidden, T)
        for blk in self.joint: h = blk(h)
        h = h.transpose(1, 2)                       # (B, T, hidden)
        # Build mask
        mask = torch.zeros(B, T, dtype=torch.bool, device=x.device)
        for i, l in enumerate(lengths):
            l = int(l.item() if torch.is_tensor(l) else l)
            if l < T: mask[i, l:] = True
        return self.head(self.tpp(h, mask))
      

class TemporalPyramidPooling(nn.Module):
    def __init__(self, d, scales=(1,2,4,8)):
        super().__init__(); self.scales = scales
        self.proj = nn.Sequential(nn.Linear(d*len(scales), d), nn.LayerNorm(d), nn.GELU())
        self.sw   = nn.Parameter(torch.ones(len(scales)))
    def _mm(self, x, mask, s, e):
        e = min(e, x.size(1)); s = min(s, e-1); seg = x[:, s:e, :]
        if mask is None: return seg.mean(1)
        m = (~mask[:, s:e]).float().unsqueeze(-1)
        return (seg * m).sum(1) / m.sum(1).clamp(min=1.)
    def forward(self, x, mask=None):
        B, T, _ = x.shape; w = torch.softmax(self.sw, 0); pooled = []
        for i, sc in enumerate(self.scales):
            if sc == 1: f = self._mm(x, mask, 0, T)
            else:
                bins = [self._mm(x, mask, (b*T)//sc, max(((b+1)*T)//sc, (b*T)//sc+1))
                        for b in range(sc)]
                f = torch.stack(bins, 1).mean(1)
            pooled.append(f * w[i])
        return self.proj(torch.cat(pooled, -1))