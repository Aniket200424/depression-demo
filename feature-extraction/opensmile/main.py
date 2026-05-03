"""OpenSMILE feature extraction service.
Extracts 25 eGeMAPS Low-Level Descriptors per second of audio.
Output: (T, 25) where T = number of seconds in the video.
"""
import os, subprocess, tempfile
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(title="OpenSMILE Feature Extractor")

try:
    import opensmile
    USE_PYTHON_LIB = True
except ImportError:
    USE_PYTHON_LIB = False
    OPENSMILE_BIN = os.getenv("OPENSMILE_BIN", "/usr/local/bin/SMILExtract")

FRAME_SIZE = 0.06   # seconds (matches D-Vlog paper)
FRAME_STEP = 0.01   # seconds (matches D-Vlog paper)


def extract_audio_from_video(video_path: str, audio_path: str):
    """Extract audio track from video using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn",                     # no video
        "-acodec", "pcm_s16le",    # WAV format
        "-ar", "16000",            # 16kHz sample rate
        "-ac", "1",                # mono
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[:300]}")


def extract_opensmile_python(audio_path: str) -> np.ndarray:
    """Extract eGeMAPS LLDs using the opensmile Python library."""
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        sampling_rate=16000,
    )
    df = smile.process_file(audio_path)
    features = df.values.astype(np.float32)  # (n_frames, 25)
    
    if features.shape[1] != 25:
        # eGeMAPSv02 LLDs should be 25 dims; if not, take first 25 or pad
        if features.shape[1] > 25:
            features = features[:, :25]
        else:
            pad = np.zeros((features.shape[0], 25 - features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, pad], axis=1)
    
    # Average within each 1-second window (matching D-Vlog paper: 1 vector per second)
    # opensmile outputs at frame-level; we aggregate to 1 per second
    sample_rate = 1.0 / FRAME_STEP  # frames per second = 100
    n_frames_per_sec = int(sample_rate)
    T = features.shape[0] // n_frames_per_sec
    if T < 1:
        T = 1
        per_sec = features.mean(axis=0, keepdims=True)
    else:
        # Reshape and mean
        trimmed = features[:T * n_frames_per_sec]
        per_sec = trimmed.reshape(T, n_frames_per_sec, 25).mean(axis=1)
    
    return per_sec.astype(np.float32)


def extract_opensmile_cli(audio_path: str, output_path: str) -> np.ndarray:
    """Extract eGeMAPS LLDs using the SMILExtract command-line tool."""
    config = os.getenv("OPENSMILE_CONFIG", 
                       "/usr/local/share/opensmile/config/egemaps/v02/eGeMAPSv02.conf")
    cmd = [
        OPENSMILE_BIN,
        "-C", config,
        "-I", audio_path,
        "-lldcsvoutput", output_path,
        "-timestampcsvlld", "1",
        "-headercsvlld", "1",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"SMILExtract failed: {result.stderr[:300]}")
    
    import pandas as pd
    df = pd.read_csv(output_path, sep=";")
    # Drop timestamp columns
    feat_cols = [c for c in df.columns if c.strip() not in ("frameIndex", "frameTime", "name")]
    features = df[feat_cols].values.astype(np.float32)
    
    # Take first 25 columns (eGeMAPS LLDs)
    features = features[:, :25] if features.shape[1] >= 25 else np.pad(
        features, ((0, 0), (0, 25 - features.shape[1])))
    
    # Aggregate to 1 vector per second
    fps = int(1.0 / FRAME_STEP)
    T = max(1, features.shape[0] // fps)
    trimmed = features[:T * fps]
    per_sec = trimmed.reshape(T, fps, 25).mean(axis=1) if T > 0 else features.mean(0, keepdims=True)
    
    return per_sec.astype(np.float32)


@app.post("/extract")
async def extract(video: UploadFile = File(...)):
    """Extract 25 eGeMAPS LLDs per second from video audio track."""
    video_bytes = await video.read()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, "input.mp4")
        audio_path = os.path.join(tmpdir, "audio.wav")
        lld_path   = os.path.join(tmpdir, "lld.csv")
        
        with open(video_path, "wb") as f:
            f.write(video_bytes)
        
        try:
            # Extract audio from video
            extract_audio_from_video(video_path, audio_path)
            
            # Extract features
            if USE_PYTHON_LIB:
                features = extract_opensmile_python(audio_path)
            else:
                features = extract_opensmile_cli(audio_path, lld_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    features = np.nan_to_num(features)
    T, D = features.shape
    
    return {
        "features": features.tolist(),
        "shape": [T, D],
        "sample_rate_hz": "1 vector per second",
        "feature_set": "eGeMAPSv02 LLDs (25 dims)",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": "python-lib" if USE_PYTHON_LIB else "cli",
        "opensmile_available": USE_PYTHON_LIB or os.path.exists(OPENSMILE_BIN),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
