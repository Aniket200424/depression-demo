"""VGGish feature extraction service.
Extracts 128-dim VGGish embeddings per ~1-second audio segment.
Output: (T, 128) where T ≈ duration in seconds.
"""
import os, subprocess, tempfile
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(title="VGGish Feature Extractor")

# Try torch hub VGGish first, fall back to tensorflow
BACKEND = None
vggish_model = None

def load_vggish():
    """Load VGGish model. Tries PyTorch (harritaylor/torchvggish) first,
    then TensorFlow hub."""
    global BACKEND, vggish_model
    
    # Option 1: PyTorch VGGish (preferred — lighter, faster)
    try:
        import torch
        vggish_model = torch.hub.load("harritaylor/torchvggish", "vggish")
        vggish_model.eval()
        if not torch.cuda.is_available():
            vggish_model = vggish_model.cpu()
        BACKEND = "torch"
        print("VGGish loaded via PyTorch (torchvggish)")
        return
    except Exception as e:
        print(f"PyTorch VGGish failed: {e}")
    
    # Option 2: TensorFlow Hub
    try:
        import tensorflow as tf
        import tensorflow_hub as hub
        vggish_model = hub.load("https://tfhub.dev/google/vggish/1")
        BACKEND = "tensorflow"
        print("VGGish loaded via TensorFlow Hub")
        return
    except Exception as e:
        print(f"TF VGGish failed: {e}")
    
    print("WARNING: No VGGish backend available. Will return zeros.")
    BACKEND = "none"

load_vggish()


def extract_audio_from_video(video_path: str, audio_path: str):
    """Extract mono 16kHz WAV from video."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[:300]}")


def extract_vggish_torch(audio_path: str) -> np.ndarray:
    """Extract VGGish features using PyTorch backend."""
    import torch
    with torch.no_grad():
        embeddings = vggish_model.forward(audio_path)
        # torchvggish returns (T, 128) tensor, one embedding per ~0.96s
        return embeddings.cpu().numpy().astype(np.float32)


def extract_vggish_tf(audio_path: str) -> np.ndarray:
    """Extract VGGish features using TensorFlow backend."""
    import tensorflow as tf
    import soundfile as sf
    
    wav, sr = sf.read(audio_path, dtype="int16")
    if sr != 16000:
        raise ValueError(f"Expected 16kHz, got {sr}Hz")
    wav = wav.astype(np.float32) / 32768.0  # normalize to [-1, 1]
    
    embeddings = vggish_model(wav)
    return embeddings.numpy().astype(np.float32)


def extract_vggish_dummy(audio_path: str) -> np.ndarray:
    """Fallback: return zeros if no VGGish backend available."""
    import soundfile as sf
    wav, sr = sf.read(audio_path, dtype="float32")
    duration_sec = len(wav) / sr
    T = max(1, int(duration_sec))
    return np.zeros((T, 128), dtype=np.float32)


@app.post("/extract")
async def extract(video: UploadFile = File(...)):
    """Extract 128-dim VGGish embeddings from video audio track."""
    video_bytes = await video.read()
    
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, "input.mp4")
        audio_path = os.path.join(tmpdir, "audio.wav")
        
        with open(video_path, "wb") as f:
            f.write(video_bytes)
        
        try:
            extract_audio_from_video(video_path, audio_path)
            
            if BACKEND == "torch":
                features = extract_vggish_torch(audio_path)
            elif BACKEND == "tensorflow":
                features = extract_vggish_tf(audio_path)
            else:
                features = extract_vggish_dummy(audio_path)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    features = np.nan_to_num(features)
    T, D = features.shape
    
    return {
        "features": features.tolist(),
        "shape": [T, D],
        "backend": BACKEND,
        "feature_set": "VGGish 128-dim embeddings (~1 per second)",
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if BACKEND != "none" else "no backend loaded",
        "backend": BACKEND,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
