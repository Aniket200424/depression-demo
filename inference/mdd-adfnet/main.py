"""MDD ADFNet inference service — fixed scaler application."""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List


class DropPath(nn.Module):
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


# ── App ───────────────────────────────────────────────────────
app = FastAPI(title="MDD ADFNet Inference")
DEVICE  = torch.device("cpu")
MAX_LEN = 300
MODELS  = []


def load_models():
    global MODELS
    weights_dir = "weights"
    if not os.path.exists(weights_dir):
        print("WARNING: weights directory not found"); return

    # Support both fold1_best.pt and fold_1_best.pt naming
    files = sorted(
        glob.glob(os.path.join(weights_dir, "fold*best.pt")) +
        glob.glob(os.path.join(weights_dir, "fold*_best.pt"))
    )
    if not files:
        print("WARNING: no .pt files found in weights/"); return

    for path in files:
        try:
            ck = torch.load(path, map_location=DEVICE, weights_only=False)

            model = ADFNet(a_dim=128, v_dim=45)
            state = ck.get("state_dict") or ck.get("model_state_dict") or ck
            model.load_state_dict(state)
            model = model.to(DEVICE).eval()

            # ── FIX: load per-fold scalers from checkpoint ──
            a_scaler = ck.get("a_scaler", None)
            v_scaler = ck.get("v_scaler", None)

            threshold = ck.get("threshold", 0.5)

            MODELS.append({
                "model":    model,
                "fold":     os.path.basename(path),
                "threshold":threshold,
                "a_scaler": a_scaler,   # StandardScaler fitted on training audio
                "v_scaler": v_scaler,   # StandardScaler fitted on training visual
            })
            print(f"Loaded {os.path.basename(path)}  "
                  f"threshold={threshold:.3f}  "
                  f"scaler={'YES' if a_scaler else 'NO'}")

        except Exception as e:
            print(f"Failed to load {path}: {e}")

    print(f"Total ADFNet models loaded: {len(MODELS)}")

load_models()


def preprocess(acoustic, visual, a_scaler, v_scaler):
    """FIX: use per-fold StandardScaler instead of per-sample z-norm."""
    a = np.array(acoustic, dtype=np.float32)   # (T, 128)
    v = np.array(visual,   dtype=np.float32)   # (T, 45)

    # Apply training-set scalers (same as notebook preprocessing)
    if a_scaler is not None:
        a = a_scaler.transform(a).astype(np.float32)
    else:
        # Fallback: per-sample z-norm if scaler not saved
        a = (a - a.mean(0)) / (a.std(0) + 1e-6)

    if v_scaler is not None:
        v = v_scaler.transform(v).astype(np.float32)
    else:
        v = (v - v.mean(0)) / (v.std(0) + 1e-6)

    # Replace NaN/Inf from scaler (can happen on zero-variance features)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

    T = min(len(a), len(v), MAX_LEN)
    a_pad = np.zeros((MAX_LEN, a.shape[1]), dtype=np.float32)
    v_pad = np.zeros((MAX_LEN, v.shape[1]), dtype=np.float32)
    a_pad[:T] = a[:T]
    v_pad[:T] = v[:T]

    mask = np.zeros(MAX_LEN, dtype=bool)
    mask[:T] = True

    a_t    = torch.tensor(a_pad).unsqueeze(0).to(DEVICE)
    v_t    = torch.tensor(v_pad).unsqueeze(0).to(DEVICE)
    mask_t = torch.tensor(mask, dtype=torch.bool).unsqueeze(0).to(DEVICE)
    return a_t, v_t, mask_t


class PredictRequest(BaseModel):
    acoustic: List[List[float]]
    visual:   List[List[float]]

class PredictResponse(BaseModel):
    depression:     bool
    confidence:     float
    risk_band:      str
    threshold_used: float
    label:          str
    per_fold:       List[dict]
    model_name:     str = "MDD ADFNet"
    dataset:        str = "LMVD (1823 clinical samples)"
    features_used:  str = "VGGish 128-dim + OpenFace AU+pose+gaze 45-dim"


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not MODELS:
        raise RuntimeError("No models loaded")

    per_fold = []
    with torch.no_grad():
        for entry in MODELS:
            # Each fold uses its own scaler
            a_t, v_t, mask_t = preprocess(
                req.acoustic, req.visual,
                entry["a_scaler"], entry["v_scaler"]
            )
            logits, _, _ = entry["model"](a_t, v_t, mask_t)
            prob = torch.softmax(logits.float(), dim=1)[0, 1].item()
            print(f"  {entry['fold']}: prob={prob:.4f}  thr={entry['threshold']:.3f}")
            per_fold.append({
                "fold":     entry["fold"],
                "prob":     round(prob, 4),
                "threshold":entry["threshold"],
                "decision": bool(prob >= entry["threshold"]),
            })

    avg_prob = float(np.mean([p["prob"] for p in per_fold]))
    avg_thr  = float(np.mean([p["threshold"] for p in per_fold]))
    decision = bool(avg_prob >= avg_thr)
    risk     = "High" if avg_prob >= 0.70 else ("Moderate" if avg_prob >= 0.50 else "Low")

    print(f"ADFNet final: avg_prob={avg_prob:.4f}  avg_thr={avg_thr:.3f}  decision={decision}")

    return PredictResponse(
        depression=decision,
        confidence=round(avg_prob, 4),
        risk_band=risk,
        threshold_used=round(avg_thr, 4),
        label="Depression" if decision else "Normal",
        per_fold=per_fold,
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(MODELS)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8011)
