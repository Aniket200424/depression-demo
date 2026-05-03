"""OpenFace feature extraction service.
Runs OpenFace FeatureExtraction once per video, returns TWO feature sets:
  - landmarks: (T, 136) = x_0..x_67 + y_0..y_67  → for D-Vlog TCN
  - au_pose_gaze: (T, 45) = 35 AUs + 6 pose + 4 gaze → for MDD ADFNet
"""
import os, subprocess, tempfile, glob
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(title="OpenFace Feature Extractor")

# Path to OpenFace binary (adjust for your Docker image)
OPENFACE_BIN = os.getenv("OPENFACE_BIN", "/opt/OpenFace/build/bin/FeatureExtraction")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.7"))

# Column groups
LANDMARK_COLS = [f"x_{i}" for i in range(68)] + [f"y_{i}" for i in range(68)]  # 136

AU_R_COLS = ["AU01_r","AU02_r","AU04_r","AU05_r","AU06_r","AU07_r","AU09_r",
             "AU10_r","AU12_r","AU14_r","AU15_r","AU17_r","AU20_r","AU23_r",
             "AU25_r","AU26_r","AU45_r"]  # 17
AU_C_COLS = ["AU01_c","AU02_c","AU04_c","AU05_c","AU06_c","AU07_c","AU09_c",
             "AU10_c","AU12_c","AU14_c","AU15_c","AU17_c","AU20_c","AU23_c",
             "AU25_c","AU26_c","AU28_c","AU45_c"]  # 18
POSE_COLS = ["pose_Tx","pose_Ty","pose_Tz","pose_Rx","pose_Ry","pose_Rz"]  # 6
GAZE_COLS = ["gaze_0_x","gaze_0_y","gaze_0_z","gaze_1_x"]  # 4
AU_POSE_GAZE_COLS = AU_R_COLS + AU_C_COLS + POSE_COLS + GAZE_COLS  # 45


def run_openface(video_path: str, output_dir: str) -> str:
    """Run OpenFace FeatureExtraction on a video. Returns path to output CSV."""
    cmd = [
        OPENFACE_BIN,
        "-f", video_path,
        "-out_dir", output_dir,
        "-2Dfp",      # 2D landmarks
        "-3Dfp",      # 3D landmarks
        "-pdmparams",
        "-pose",       # head pose
        "-aus",        # action units
        "-gaze",       # gaze direction
        "-quiet",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"OpenFace failed: {result.stderr[:500]}")
    
    # Find the output CSV
    csvs = glob.glob(os.path.join(output_dir, "*.csv"))
    if not csvs:
        raise RuntimeError("OpenFace produced no CSV output")
    return csvs[0]


def parse_openface_csv(csv_path: str, conf_threshold: float = 0.7):
    """Parse OpenFace CSV into landmark and AU+pose+gaze arrays."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    
    # Filter by confidence
    if "confidence" in df.columns:
        df = df[df["confidence"] >= conf_threshold]
    
    if len(df) < 5:
        raise ValueError(f"Too few confident frames: {len(df)} (threshold={conf_threshold})")
    
    # Extract landmarks (136 dims)
    lmk_cols_present = [c for c in LANDMARK_COLS if c in df.columns]
    if len(lmk_cols_present) < 136:
        # Fallback: try space-prefixed columns
        lmk_cols_present = [c for c in df.columns if c.strip() in LANDMARK_COLS]
    
    if len(lmk_cols_present) >= 136:
        landmarks = df[lmk_cols_present[:136]].values.astype(np.float32)
    else:
        # Zero-fill if landmarks not available
        landmarks = np.zeros((len(df), 136), dtype=np.float32)
    
    # Extract AU + pose + gaze (45 dims)
    apg_cols_present = [c for c in AU_POSE_GAZE_COLS if c in df.columns]
    if len(apg_cols_present) >= 45:
        au_pose_gaze = df[apg_cols_present[:45]].values.astype(np.float32)
    else:
        # Try with stripped column names
        col_map = {c.strip(): c for c in df.columns}
        apg_cols_mapped = [col_map[c] for c in AU_POSE_GAZE_COLS if c in col_map]
        if len(apg_cols_mapped) >= 45:
            au_pose_gaze = df[apg_cols_mapped[:45]].values.astype(np.float32)
        else:
            au_pose_gaze = np.zeros((len(df), 45), dtype=np.float32)
    
    # Replace NaN with 0
    landmarks = np.nan_to_num(landmarks)
    au_pose_gaze = np.nan_to_num(au_pose_gaze)
    
    return landmarks, au_pose_gaze


@app.post("/extract")
async def extract(video: UploadFile = File(...)):
    """Extract OpenFace features. Returns both landmark and AU+pose+gaze arrays."""
    video_bytes = await video.read()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save video
        video_path = os.path.join(tmpdir, "input.mp4")
        with open(video_path, "wb") as f:
            f.write(video_bytes)
        
        # Run OpenFace
        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            csv_path = run_openface(video_path, output_dir)
            landmarks, au_pose_gaze = parse_openface_csv(csv_path, CONF_THRESHOLD)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    T = len(landmarks)
    return {
        "landmarks": landmarks.tolist(),
        "au_pose_gaze": au_pose_gaze.tolist(),
        "shape_landmarks": [T, 136],
        "shape_au_pose_gaze": [T, 45],
        "n_frames": T,
        "conf_threshold": CONF_THRESHOLD,
    }


@app.get("/health")
def health():
    exists = os.path.exists(OPENFACE_BIN)
    return {"status": "ok" if exists else "openface binary not found",
            "openface_path": OPENFACE_BIN,
            "binary_exists": exists}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
