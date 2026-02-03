"""
Configuration settings for Voice Authenticity Detection System.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, UPLOADS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Audio processing
SAMPLE_RATE = 16000
N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 40
N_MELS = 128
MAX_DURATION_SEC = 10  # Max audio duration for analysis

# Supported formats
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# Model paths
DEFAULT_MODEL_PATH = MODELS_DIR / "voice_authenticity_model.pt"
FEATURE_SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"

# Thresholds
CONFIDENCE_THRESHOLD = 0.6
MIN_AUDIO_LENGTH_SEC = 0.5
