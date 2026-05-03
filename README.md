# 🧠 Depression Screening — Multimodal AI Analysis System

A containerized microservices platform for depression screening using dual deep learning models. The system analyzes video inputs to extract acoustic and visual features, then runs parallel inference pipelines for comprehensive risk assessment.

**⚠️ DISCLAIMER:** This is a research screening tool only. It is **NOT** a diagnostic tool. Depression diagnosis requires clinical assessment by a licensed mental health professional.

---

## 📋 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Components](#components)
- [Feature Extraction Pipeline](#feature-extraction-pipeline)
- [Inference Models](#inference-models)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [API Documentation](#api-documentation)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## Overview

This system provides an end-to-end depression screening pipeline by:

1. **Extracting multimodal features** from video input (audio + visual)
2. **Running dual inference models** in parallel:
   - **D-Vlog TCN** — Temporal Convolutional Network trained on YouTube vlogs
   - **MDD ADFNet** — Attention-based Deep Fusion Network trained on clinical LMVD dataset
3. **Generating comprehensive reports** combining both model predictions

### Key Features

- 🐳 **Docker containerization** — Each component runs in isolation
- ⚡ **Parallel processing** — Feature extraction and inference happen concurrently
- 🔄 **Multi-fold ensemble** — Both models use 3-fold cross-validation for robustness
- 📊 **Multi-model fusion** — Combined predictions with confidence scoring
- 🎯 **Risk stratification** — High/Moderate/Low risk tiers with clinical thresholds

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     FRONTEND (Streamlit)                        │
│                      Port 8501                                  │
│          User uploads video + selects report type               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                  GATEWAY (FastAPI)                              │
│                    Port 8000                                    │
│        Orchestrates feature extraction & inference              │
└──────────────┬──────────────────────┬──────────────────────────┘
               │                      │
        ┌──────▼──────┐      ┌────────▼────────┐
        │   AUDIO FX  │      │    VISUAL FX    │
        │ (Parallel)  │      │   (Parallel)    │
        └──────┬──────┘      └────────┬────────┘
               │ 2 services          │ 1 service
        ┌──────▼──────┐    ┌─────────▼─────────┐
        │ OpenSMILE   │    │    OpenFace       │
        │ :8001       │    │    :8004          │
        │ 25 LLDs     │    │  136 landmarks    │
        └─────────────┘    │  45 AU+pose+gaze  │
        ┌──────────────┐   └─────────┬─────────┘
        │   VGGish     │             │
        │   :8003      │             │
        │ 128-dim emb  │             │
        └─────────────┘             │
               │                    │
        ┌──────┴────────┬───────────┴─────────┐
        │               │                     │
        ▼               ▼                     ▼
   ┌──────────────┐ ┌──────────────────┐ ┌──────────────────┐
   │  D-Vlog TCN  │ │  MDD ADFNet      │ │  Report Agent    │
   │   :8010      │ │   :8011          │ │    :8020         │
   │              │ │                  │ │                  │
   │ Input:       │ │ Input:           │ │ Input: Both      │
   │ • Acoustic   │ │ • Acoustic       │ │ predictions      │
   │   (25-dim)   │ │   (128-dim)      │ │                  │
   │ • Visual     │ │ • Visual         │ │ Output:          │
   │   (136-dim)  │ │   (45-dim)       │ │ Clinical report  │
   │              │ │                  │ │ + recommendations│
   │ Output:      │ │ Output:          │ │                  │
   │ P(depression)│ │ P(depression)    │ │                  │
   └──────────────┘ └──────────────────┘ └──────────────────┘
        │                    │                      │
        └────────────────────┴──────────────────────┘
                             │
                             ▼
                    ┌──────────────────────┐
                    │  RESPONSE (JSON)     │
                    │ • Risk score         │
                    │ • Risk tier          │
                    │ • Model confidence   │
                    │ • Clinical report    │
                    └──────────────────────┘
```

---

## Components

### 1. **Frontend** (Streamlit)
- **Port:** 8501
- **Purpose:** User interface for video upload and result visualization
- **Features:**
  - Video upload (MP4, AVI, MOV, WebM)
  - Report type selection (summary, explanation, questions, disagreement analysis)
  - Real-time risk visualization with color-coded tiers
  - Model configuration display
- **File:** [frontend/app.py](frontend/app.py)

### 2. **Gateway** (FastAPI)
- **Port:** 8000
- **Purpose:** Central orchestrator that coordinates all services
- **Responsibilities:**
  - Receives video uploads from frontend
  - Manages parallel feature extraction requests
  - Routes features to appropriate inference models
  - Aggregates results and calls report agent
  - Handles error management and timeouts
- **File:** [gateway/main.py](gateway/main.py)

### 3. **Feature Extraction Services**

#### A. OpenSMILE (Audio - Acoustic LLDs)
- **Port:** 8001
- **Purpose:** Extract temporal acoustic features
- **Output:** Shape `(T, 25)` — 25 eGeMAPS Low-Level Descriptors
- **Models:** D-Vlog TCN consumes these features
- **File:** [feature-extraction/opensmile/](feature-extraction/opensmile/)

#### B. VGGish (Audio - Embeddings)
- **Port:** 8003
- **Purpose:** Extract high-level audio embeddings
- **Output:** Shape `(T, 128)` — VGGish embeddings
- **Models:** MDD ADFNet consumes these features
- **File:** [feature-extraction/vggish/](feature-extraction/vggish/)

#### C. OpenFace 2.0 (Visual - Facial Action Units & Landmarks)
- **Port:** 8004
- **Purpose:** Extract facial geometric and action unit features
- **Output:** 
  - **Landmarks:** Shape `(T, 136)` — 68 facial landmarks × 2 (x, y coordinates)
  - **AU+Pose+Gaze:** Shape `(T, 45)` — 17 action units (intensity + confidence) + 6 pose params + 4 gaze params
- **Models:** D-Vlog TCN uses landmarks; MDD ADFNet uses AU+pose+gaze
- **File:** [feature-extraction/openface/](feature-extraction/openface/)

### 4. **Inference Services**

#### A. D-Vlog TCN (Model 1)
- **Port:** 8010
- **Architecture:** Temporal Convolutional Network with dilated convolutions
- **Training Data:** YouTube vlogs (D-Vlog dataset)
- **Input Features:**
  - Acoustic: OpenSMILE (25 dims)
  - Visual: OpenFace landmarks (136 dims)
  - **Total input:** 161 dimensions
- **Output:** P(depression) ∈ [0, 1]
- **Ensemble:** 3-fold cross-validation (3 checkpoint files)
- **Files:** 
  - Weights: [inference/dvlog-tcn/weights/](inference/dvlog-tcn/weights/)
  - Code: [inference/dvlog-tcn/](inference/dvlog-tcn/)

#### B. MDD ADFNet (Model 2)
- **Port:** 8011
- **Architecture:** Attention-based Deep Fusion Network
- **Training Data:** LMVD clinical depression database
- **Input Features:**
  - Acoustic: VGGish embeddings (128 dims)
  - Visual: OpenFace AU+pose+gaze (45 dims)
  - **Total input:** 173 dimensions
- **Output:** P(depression) ∈ [0, 1]
- **Ensemble:** 10-fold cross-validation (10 checkpoint files)
- **Files:**
  - Weights: [inference/mdd-adfnet/weights/](inference/mdd-adfnet/weights/)
  - Code: [inference/mdd-adfnet/](inference/mdd-adfnet/)

### 5. **Report Agent**
- **Port:** 8020
- **Purpose:** Generate clinical-style reports combining both model predictions
- **Features:**
  - Risk stratification (Low/Moderate/High)
  - Evidence-based recommendations
  - Clinical disclaimers
  - Explanation of findings
- **File:** [report-agent/main.py](report-agent/main.py)

---

## Feature Extraction Pipeline

### Processing Flow

```
Input Video (MP4)
    │
    ├─────────────────────────────────────────┐
    │                                         │
    ▼                                         ▼
┌─────────────────────┐            ┌──────────────────────┐
│  Extract Audio      │            │  Extract Video Frames│
│  @ 16kHz (or orig)  │            │  @ 30fps (or orig)   │
│                     │            │                      │
│  Output: WAV file   │            │  Output: FRAMES      │
└──────────┬──────────┘            └──────────┬───────────┘
           │                                  │
    ┌──────┴──────┐                          │
    │             │                          │
    ▼             ▼                          ▼
┌─────────┐  ┌──────────┐          ┌──────────────────┐
│ OpenSMILE   │  VGGish  │          │    OpenFace      │
│ :8001   │  │  :8003   │          │      :8004       │
│         │  │          │          │                  │
│ (25)    │  │ (128)    │          │ (136) + (45)     │
└────┬────┘  └────┬─────┘          └────────┬─────────┘
     │           │                         │
     │           │                    ┌────┴──────┐
     │           │                    │           │
     ▼           ▼                    ▼           ▼
   [T,25]     [T,128]            [T,136]     [T,45]
   Features   Features           Landmarks   AU+Pose+Gaze
    │           │                    │           │
    └─────┬─────┘                    └─────┬─────┘
          │                                │
    ┌─────▼──────────┐            ┌───────▼──────────┐
    │  D-Vlog TCN    │            │  MDD ADFNet      │
    │  Concat→[T,161]│            │  Concat→[T,173]  │
    └────────────────┘            └───────────────────┘
```

### Temporal Alignment

All features are temporally synchronized:
- Each frame/window at time step `t` produces feature vectors
- Sequence length `T` depends on video duration:
  - OpenSMILE: typically 100ms windows → T ≈ (duration_sec × 10)
  - VGGish: 960ms windows → T ≈ (duration_sec / 0.96)
  - OpenFace: frame-by-frame (depends on FPS)

The system handles different temporal resolutions by resampling to a common timeline.

---

## Inference Models

### Model Comparison

| Aspect | D-Vlog TCN | MDD ADFNet |
|--------|-----------|-----------|
| **Dataset** | YouTube vlogs (spontaneous) | LMVD clinical (semi-structured) |
| **Audio Features** | OpenSMILE eGeMAPS (25) | VGGish embeddings (128) |
| **Visual Features** | Geometric landmarks (136) | Facial AUs + pose + gaze (45) |
| **Architecture** | Dilated 1D-CNN | Attention + Deep Fusion |
| **Ensemble** | 3-fold CV | 10-fold CV |
| **Temporal Pooling** | Temporal Pyramid Pooling | Attention + Mean |
| **Training Focus** | Naturalistic speech patterns | Clinical indicators |

### Output Interpretation

Each model produces:
- **Raw confidence:** P(depression) ∈ [0, 1]
- **Risk tier:**
  - **High:** confidence ≥ 0.70 → significant indicators detected
  - **Moderate:** 0.50 ≤ confidence < 0.70 → some indicators present
  - **Low:** confidence < 0.50 → few indicators detected

### Ensemble Strategy

Both predictions are combined using:
- **Weighted average** (optional) based on model calibration
- **Separate reporting** — individual model scores shown alongside combined assessment
- **Disagreement analysis** — when models disagree, investigation of feature importance

---

## Quick Start

### Prerequisites

- Docker & Docker Compose
- At least 8GB RAM
- 20GB disk space (for model weights)
- Python 3.8+ (for local development only)

### Installation & Startup

```bash
# 1. Clone or navigate to project
cd /path/to/depression-demo

# 2. Build all Docker images (first time only, ~5-10 min)
docker-compose build

# 3. Start all services
docker-compose up

# 4. Wait for healthy status
# All services should report "healthy" in Docker Dashboard

# 5. Open browser to frontend
open http://localhost:8501
```

### First Run

1. **Upload a video** (test videos recommended: 30-90 seconds)
2. **Select report type:** summary (fastest), or explanation/questions for details
3. **Click "Analyze Video"**
4. **Wait 1-2 minutes** for processing (depends on video length)
5. **View results** with risk assessment and clinical recommendations

### Stopping Services

```bash
# Stop all containers
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

---

## Project Structure

```
depression-demo/
├── README.md                          ← You are here
├── docker-compose.yml                 ← Service orchestration
├── .env                               ← Environment variables (GROQ_API_KEY, etc.)
│
├── frontend/                          ← Streamlit UI
│   ├── app.py                         ← Main UI application
│   ├── Dockerfile
│   └── requirements.txt
│
├── gateway/                           ← FastAPI orchestrator
│   ├── main.py                        ← Request routing & coordination
│   ├── Dockerfile
│   ├── requirements.txt
│   └── static/
│       └── index.html
│
├── feature-extraction/
│   ├── opensmile/                     ← Audio: Acoustic LLDs
│   │   ├── main.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── vggish/                        ← Audio: Embeddings
│   │   ├── main.py
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── openface/                      ← Visual: Landmarks + AUs
│       ├── main.py
│       ├── Dockerfile
│       └── requirements.txt
│
├── inference/
│   ├── dvlog-tcn/                     ← Model 1: D-Vlog TCN
│   │   ├── main.py                    ← API endpoint
│   │   ├── model.py                   ← Model architecture
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── weights/
│   │       ├── tcn_fold0.pt           ← 3-fold CV checkpoints
│   │       ├── tcn_fold1.pt
│   │       └── tcn_fold2.pt
│   └── mdd-adfnet/                    ← Model 2: MDD ADFNet
│       ├── main.py                    ← API endpoint
│       ├── model.py                   ← Model architecture
│       ├── Dockerfile
│       ├── requirements.txt
│       └── weights/
│           ├── fold1_best.pt          ← 10-fold CV checkpoints
│           ├── fold2_best.pt
│           ├── ... (fold 3-10)
│           └── fold10_best.pt
│
├── report-agent/                      ← Clinical report generator
│   ├── main.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── shared/                            ← Shared utilities
│   ├── constants.py                   ← Feature column definitions
│   └── utils.py                       ← Helper functions
│
└── models/                            ← Additional pre-trained models
    └── (various .pt files)
```

---

## API Documentation

### Gateway Endpoint

**POST /analyze**
```
Orchestrates the complete analysis pipeline
```

**Request:**
```json
{
  "video": "<binary video file>",
  "report_type": "summary | explanation | questions | disagreement"
}
```

**Response:**
```json
{
  "status": "success",
  "dvlog_result": {
    "confidence": 0.65,
    "risk_tier": "Moderate",
    "model": "D-Vlog TCN (3-fold ensemble)",
    "features_used": "OpenSMILE (25) + OpenFace Landmarks (136)"
  },
  "mdd_result": {
    "confidence": 0.72,
    "risk_tier": "High",
    "model": "MDD ADFNet (10-fold ensemble)",
    "features_used": "VGGish (128) + OpenFace AU+Pose+Gaze (45)"
  },
  "overall_risk": "High",
  "report": "<clinical report text>",
  "processing_time_seconds": 94
}
```

### Feature Extraction Endpoints

**POST /extract** (OpenSMILE, VGGish, OpenFace)
```
Extracts features from a video
```

**Request:**
```json
{
  "video": "<binary video file>"
}
```

**Response:**
```json
{
  "features": [[float, ...], ...],
  "shape": [T, D]
}
```

### Inference Endpoints

**POST /predict** (D-Vlog TCN, MDD ADFNet)
```
Runs inference on extracted features
```

**Request:**
```json
{
  "acoustic": [[float, ...], ...],
  "visual": [[float, ...], ...]
}
```

**Response:**
```json
{
  "confidence": 0.68,
  "risk_tier": "Moderate",
  "logits": [...]
}
```

---

## Configuration

### Environment Variables (.env)

```bash
# Shared by all services
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx       # For report generation

# Feature extraction services
OPENSMILE_TIMEOUT=300                   # Seconds
OPENFACE_BIN=/usr/local/bin/FeatureExtraction

# Inference services
TORCH_DEVICE=cuda                       # Or 'cpu'
DVLOG_TCN_CONFIDENCE_THRESHOLD=0.70
MDD_ADFNET_CONFIDENCE_THRESHOLD=0.50

# Gateway
GATEWAY_REQUEST_TIMEOUT=600             # Seconds (10 min max)

# Frontend
FRONTEND_MAX_UPLOAD_SIZE=500MB
```

### Service Configuration (docker-compose.yml)

```yaml
services:
  gateway:
    environment:
      - OPENSMILE_URL=http://audio-opensmile:8001
      - VGGISH_URL=http://audio-vggish:8003
      - OPENFACE_URL=http://visual-openface:8004
      - DVLOG_TCN_URL=http://dvlog-tcn:8010
      - MDD_ADFNET_URL=http://mdd-adfnet:8011
      - REPORT_URL=http://report-agent:8020
```

---

## Troubleshooting

### Services Won't Start

**Problem:** Containers exit immediately or logs show import errors

**Solution:**
```bash
# Check logs for specific service
docker-compose logs gateway
docker-compose logs dvlog-tcn

# Rebuild with no cache
docker-compose build --no-cache
docker-compose up
```

### GPU/CUDA Issues

**Problem:** Models run very slowly or CUDA out of memory

**Solution:**
```bash
# Force CPU-only mode
docker-compose down
docker-compose -f docker-compose.yml up -e TORCH_DEVICE=cpu

# Or modify .env
echo "TORCH_DEVICE=cpu" >> .env
```

### Feature Extraction Timeout

**Problem:** "OpenFace timeout" or "OpenSMILE timeout"

**Solution:**
- Check video duration (very long videos may timeout)
- Increase OPENFACE_TIMEOUT in .env
- Restart the specific service: `docker-compose restart openface`

### Port Conflicts

**Problem:** "Address already in use" error

**Solution:**
```bash
# Find and kill process on port 8501 (example)
lsof -i :8501
kill -9 <PID>

# Or modify docker-compose.yml ports
# Change "8501:8501" to "8502:8501"
```

### Model Weights Not Found

**Problem:** "weights/fold1_best.pt not found"

**Solution:**
```bash
# Verify weights exist
ls -lh inference/mdd-adfnet/weights/

# Download weights if missing
# (Instructions in specific model README)

# Rebuild containers
docker-compose build --no-cache
```

---

## Model Details

### D-Vlog TCN Architecture

**Input:** Concatenated sequence of acoustic + visual features → shape `[T, 161]`

```
Input [T, 161]
    ↓
Causal Conv1d layers (dilated convolutions)
    ↓
Residual connections
    ↓
Temporal Pyramid Pooling
    ↓
Fully connected layers
    ↓
Output: P(depression) ∈ [0, 1]
```

**Key characteristics:**
- Preserves temporal order (causal convolutions)
- Multi-scale temporal patterns (dilations)
- Ensemble of 3 folds averaging predictions

### MDD ADFNet Architecture

**Input:** Concatenated sequence of acoustic + visual features → shape `[T, 173]`

```
Input [T, 173]
    ↓
Audio stream: FC layers + attention
Visual stream: FC layers + attention
    ↓
Cross-modal fusion (attention mechanism)
    ↓
LSTM / GRU temporal modeling
    ↓
Multi-head attention pooling
    ↓
Output: P(depression) ∈ [0, 1]
```

**Key characteristics:**
- Separate audio/visual processing streams
- Cross-modal attention fusion
- 10-fold ensemble for robust predictions

---

## Clinical Interpretation

### Risk Tiers

| Tier | Score Range | Interpretation | Recommendation |
|------|-------------|-----------------|----------------|
| **High** | ≥ 0.70 | Significant depressive indicators | Clinical evaluation recommended |
| **Moderate** | 0.50-0.69 | Some indicators present | Consider professional consultation |
| **Low** | < 0.50 | Few indicators detected | Routine wellness monitoring |

### Feature Importance

**D-Vlog TCN** focuses on:
- Acoustic patterns: speech rate, pitch variation, energy
- Facial expressions: mouth corners, eyebrows, eye closure

**MDD ADFNet** focuses on:
- Action units: smile intensity, brow furrow, eye tightening
- Head pose: forward tilt, lateral tilt
- Gaze patterns: eye contact duration

---

## References & Attribution

- **D-Vlog Dataset:** [Reference paper on YouTube vlogs depression detection]
- **LMVD Dataset:** [Clinical depression multimodal video dataset]
- **OpenSMILE:** Eyben et al. (2016) - Open-source speech recognition system
- **VGGish:** [Transfer learning from YouTube video embeddings]
- **OpenFace 2.0:** [Open Source Face Behavior Analysis Toolkit]

---

## License

[Your License Here - e.g., MIT, Apache 2.0]

## Citation

If you use this system in research, please cite:

```bibtex
@software{depression_demo_2026,
  title={Depression Screening: Multimodal AI Analysis System},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/depression-demo}
}
```

## Contact & Support

For issues or questions:
- **GitHub Issues:** [Link to issues]
- **Email:** [Your email]
- **Documentation:** See individual service READMEs in subdirectories
```

---

## Project Layout

```
depression-demo/
├── docker-compose.yml          # orchestrates all 5 services
├── setup.sh                    # one-shot build + start + health wait
├── test_pipeline.py            # CLI smoke-tester
├── models/
│   └── fold2_best.pt           # ← PUT YOUR CHECKPOINT HERE
├── shared/
│   └── utils.py                # temporal alignment helpers
├── gateway/                    # port 8000  (UI + orchestration)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py
│   └── static/index.html
├── audio_agent/                # port 8001  (OpenSMILE eGeMAPS)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
├── vision_agent/               # port 8002  (OpenFace landmarks)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
├── model_agent/                # port 8003  (SeGCaTCT inference)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── segacact.py             # exact architecture from your notebook
│   └── main.py
└── wellness_agent/             # port 8004  (recommendations)
    ├── Dockerfile
    ├── requirements.txt
    └── main.py
```

---

## Model Config (Fold-2)

| Param | Value |
|-------|-------|
| a_dim | 25 (eGeMAPS LLD) |
| v_dim | 136 (68×2D landmarks) |
| d_model | 256 |
| n_heads | 8 |
| n_layers | 4 |
| ff_dim | 512 |
| dropout | 0.15 |
| drop_path_rate | 0.2 |
| tpp_scales | (1,2,4,8) |
| max_len | 400 frames |
| TTA passes | 5 |

The checkpoint loader auto-detects format:
- raw `state_dict`
- dict with `"model_state"` key  (train_fold2 default)
- dict with `"best_state"` key   (save_checkpoint)

---

## Wellness Tiers

| P(dep) | Risk | Strategy |
|--------|------|----------|
| < 35% | 🟢 Low | Preventive (sleep, exercise, gratitude) |
| 35–60% | 🟡 Moderate | Active coping + professional nudge |
| > 60% | 🔴 High | Crisis resources + strong referral |

---

## Useful Commands

```bash
docker compose logs -f               # tail all agents
docker compose logs -f model_agent   # tail one agent
docker compose restart model_agent   # reload after checkpoint swap
docker compose down                  # stop all
docker compose down -v               # stop + delete shared volume

python test_pipeline.py --synthetic          # health check + wellness test
python test_pipeline.py --video clip.mp4     # full end-to-end test
```

---

> **Disclaimer** — This is a research demo. Output is not a clinical diagnosis.
> Please consult a qualified mental health professional.
