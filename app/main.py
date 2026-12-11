"""FastAPI backend + static frontend.

Run with:   python run.py        (or)   uvicorn app.main:app --port 8000
"""
import logging
import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .audio_model import AudioDetector
from .image_model import ImageDetector
from .video import analyse_video

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("deepfake")

image_det = ImageDetector()
audio_det = AudioDetector()
_infer_lock = threading.Lock()          # one prediction at a time keeps CPU usage predictable

STATIC_DIR = config.BASE_DIR / "static"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading models ...")
    image_det.load()
    audio_det.load()
    log.info("Image model ready: %s | Audio model ready: %s", image_det.ready, audio_det.ready)
    if not image_det.ready:
        log.warning("IMAGE MODEL NOT LOADED: %s", image_det.error)
    if not audio_det.ready:
        log.warning("AUDIO MODEL NOT LOADED: %s", audio_det.error)
    yield


app = FastAPI(title="Deepfake Detector", lifespan=lifespan)


# ------------------------------------------------------------------- helpers
def _save_upload(upload: UploadFile, allowed_ext: set, kind: str) -> str:
    """Stream the upload to a temp file (enforcing the size limit). Returns the path."""
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in allowed_ext:
        raise HTTPException(400, f"Unsupported {kind} type '{ext or '?'}'. Allowed: {', '.join(sorted(allowed_ext))}")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File too large (limit {config.MAX_UPLOAD_MB} MB).")
                out.write(chunk)
    except Exception:
        os.unlink(path)
        raise
    if size == 0:
        os.unlink(path)
        raise HTTPException(400, "The uploaded file is empty.")
    return path


def _require(detector, name):
    if not detector.ready:
        raise HTTPException(503, f"The {name} model is not loaded. {detector.error or ''} "
                                 f"Put the model files in the models/ folder and restart the server.")


# ----------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {
        "image_model": {"ready": image_det.ready, "path": image_det.path, "error": image_det.error},
        "audio_model": {"ready": audio_det.ready, "path": audio_det.path, "error": audio_det.error,
                        "vad": "silero" if audio_det.use_silero else "energy-fallback"},
        "device": str(image_det.device),
        "video_frames_default": config.VIDEO_FRAMES,
    }


@app.post("/api/predict/image")
def predict_image(file: UploadFile = File(...), crop_face: bool = Form(False)):
    _require(image_det, "image")
    path = _save_upload(file, IMAGE_EXT, "image")
    try:
        data = Path(path).read_bytes()
        with _infer_lock:
            return image_det.predict_image_bytes(data, crop_face=crop_face)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("image prediction failed")
        raise HTTPException(400, f"Could not process this image: {e}")
    finally:
        os.unlink(path)


@app.post("/api/predict/video")
def predict_video(file: UploadFile = File(...), n_frames: int = Form(config.VIDEO_FRAMES),
                  crop_face: bool = Form(True)):
    _require(image_det, "image")
    path = _save_upload(file, VIDEO_EXT, "video")
    try:
        with _infer_lock:
            return analyse_video(image_det, path, n_frames=n_frames, crop_face=crop_face)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("video prediction failed")
        raise HTTPException(500, f"Video analysis failed: {e}")
    finally:
        os.unlink(path)


@app.post("/api/predict/audio")
def predict_audio(file: UploadFile = File(...)):
    _require(audio_det, "audio")
    path = _save_upload(file, AUDIO_EXT, "audio")
    try:
        with _infer_lock:
            return audio_det.predict_file(path)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("audio prediction failed")
        raise HTTPException(400, f"Could not process this audio file: {e}. "
                                 f"(mp3/m4a/aac may need ffmpeg installed; WAV/FLAC always work.)")
    finally:
        os.unlink(path)


# ------------------------------------------------------------------ frontend
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
