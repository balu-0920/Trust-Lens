"""Central settings. Everything can be overridden with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Where you drop your trained models (see models/README.txt)
IMAGE_MODEL_DIR = Path(os.getenv("IMAGE_MODEL_DIR", BASE_DIR / "models" / "image"))
AUDIO_MODEL_DIR = Path(os.getenv("AUDIO_MODEL_DIR", BASE_DIR / "models" / "audio"))

# ---- image model (same values as images-finetune.ipynb) ----
IMG_SIZE = 224
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]
IMAGE_THRESHOLD = float(os.getenv("IMAGE_THRESHOLD", 0.5))   # sigmoid(logit) >= thr -> FAKE

# ---- audio model (same values as audio.ipynb) ----
SR = 16000
MAX_SEC = 5.0
MAX_LEN = int(SR * MAX_SEC)
MIN_VOICED_SEC = 0.5
AUDIO_THRESHOLD_DEFAULT = 0.5       # overridden by inference_config.json if present
MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", 180))  # only analyse the first N seconds

# ---- video ----
VIDEO_FRAMES = int(os.getenv("VIDEO_FRAMES", 16))              # frames sampled per video
MAX_VIDEO_FRAMES = 64

# ---- uploads ----
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", 300))
