"""D-Vlog TCN inference service. Loads 3 fold models, ensemble predicts."""
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="D-Vlog TCN Inference")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 300
A_DIM = 25
V_DIM = 136

# ── Model Definition (from notebook cell 11) ─────────────────
# Paste your TCN, TemporalPyramidPooling, CausalConv1d, TCNResidualBlock
# classes here. For brevity, showing the import pattern:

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





# ── Load 3 fold models ────────────────────────────────────────
WEIGHTS_DIR = os.getenv("WEIGHTS_DIR", "./weights")
MODELS = []

def load_models():
    global MODELS
    for fold in range(3):
        pt_path = os.path.join(WEIGHTS_DIR, f"tcn_fold{fold}.pt")
        if not os.path.exists(pt_path):
            print(f"WARNING: {pt_path} not found — skipping fold {fold}")
            continue
        ck = torch.load(pt_path, map_location=DEVICE, weights_only=False)
        arch_cfg = ck.get("arch", {})
        # Clean cfg for factory
        clean = {k: v for k, v in arch_cfg.items()
                 if k not in ("a_dim", "v_dim", "max_len", "tpp_scales")}
        model = TCN(a_dim=A_DIM, v_dim=V_DIM, **clean)
        # Strip compile prefix if present
        state = {k.replace("_orig_mod.", ""): v for k, v in ck["model_state"].items()}
        model.load_state_dict(state)
        model = model.to(DEVICE).eval()
        threshold = ck.get("threshold", 0.5)
        MODELS.append({"model": model, "fold": fold, "threshold": threshold})
        print(f"Loaded TCN fold {fold} — threshold={threshold:.3f}")
    print(f"Total TCN models loaded: {len(MODELS)}")

load_models()

# ── Preprocessing ─────────────────────────────────────────────
def preprocess(acoustic: List[List[float]], visual: List[List[float]]):
    a = np.array(acoustic, dtype=np.float32)
    v = np.array(visual, dtype=np.float32)
    # Per-sample z-norm
    a = (a - a.mean(0)) / (a.std(0) + 1e-6)
    v = (v - v.mean(0)) / (v.std(0) + 1e-6)
    T = min(len(a), len(v), MAX_LEN)
    seq = np.concatenate([a[:T], v[:T]], axis=1)
    pad = np.zeros((MAX_LEN - T, seq.shape[1]), dtype=np.float32)
    seq = np.concatenate([seq, pad], axis=0)
    x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    lengths = torch.tensor([T], dtype=torch.long).to(DEVICE)
    return x, lengths

# ── Inference ─────────────────────────────────────────────────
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
    model_name:     str = "D-Vlog TCN"
    dataset:        str = "D-Vlog (961 YouTube vlogs)"
    features_used:  str = "OpenSMILE eGeMAPS 25 LLDs + dlib 68 landmarks"

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not MODELS:
        raise RuntimeError("No models loaded")
    x, lengths = preprocess(req.acoustic, req.visual)
    per_fold = []
    with torch.no_grad():
        for entry in MODELS:
            logits = entry["model"](x, lengths)
            prob = torch.softmax(logits.float(), dim=1)[0, 1].item()
            per_fold.append({
                "fold": entry["fold"],
                "prob": round(prob, 4),
                "threshold": entry["threshold"],
                "decision": bool(prob >= entry["threshold"]),
            })
    # Average probability, average threshold
    avg_prob = float(np.mean([p["prob"] for p in per_fold]))
    avg_thr  = float(np.mean([p["threshold"] for p in per_fold]))
    decision = bool(avg_prob >= avg_thr)
    risk = "High" if avg_prob >= 0.70 else ("Moderate" if avg_prob >= 0.50 else "Low")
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
    uvicorn.run(app, host="0.0.0.0", port=8010)
