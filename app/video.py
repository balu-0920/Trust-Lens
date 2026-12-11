"""Video detection: sample frames evenly, run the image model on each, aggregate."""
import base64
import io

import cv2
import numpy as np
from PIL import Image

from . import config
from .faces import crop_largest_face


def _frame_indices(total, n):
    if total <= 0:
        return []
    n = max(1, min(n, total))
    # centre of n equal segments -> avoids black first/last frames
    return sorted({int((i + 0.5) * total / n) for i in range(n)})


def _thumb_b64(img: Image.Image, width=160):
    img = img.copy()
    img.thumbnail((width, width * 2))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def read_frames(video_path: str, n_frames: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file. Try MP4 (H.264) / WebM / MOV / AVI.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frames = []  # (frame_index, PIL.Image)

    if total > 0:
        for idx in _frame_indices(total, n_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append((idx, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    if not frames:  # some containers report no frame count: read sequentially and subsample
        cap.release()
        cap = cv2.VideoCapture(video_path)
        allf, i = [], 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            allf.append((i, bgr))
            i += 1
            if i > 6000:      # safety cap
                break
        total = len(allf)
        for idx in _frame_indices(total, n_frames):
            bgr = allf[idx][1]
            frames.append((idx, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    cap.release()
    if not frames:
        raise ValueError("No frames could be decoded from this video.")
    return frames, total, fps


def analyse_video(detector, video_path: str, n_frames=None, crop_face=True):
    n_frames = int(n_frames or config.VIDEO_FRAMES)
    n_frames = max(1, min(n_frames, config.MAX_VIDEO_FRAMES))
    frames, total, fps = read_frames(video_path, n_frames)

    prepared, face_flags = [], []
    for _, img in frames:
        if crop_face:
            cropped, found = crop_largest_face(img)
        else:
            cropped, found = img, None
        prepared.append(cropped)
        face_flags.append(found)

    probs = detector.predict_pil_batch(prepared)
    thr = config.IMAGE_THRESHOLD

    per_frame = []
    for (idx, img), p, found, crop in zip(frames, probs, face_flags, prepared):
        per_frame.append({
            "frame": idx,
            "time_sec": round(idx / fps, 2) if fps > 0 else None,
            "prob_fake": round(float(p), 4),
            "verdict": "fake" if p >= thr else "real",
            "face_found": found,
            "thumb": _thumb_b64(crop),
        })

    probs = np.array(probs, dtype=float)
    mean_p = float(probs.mean())
    frac_fake = float((probs >= thr).mean())
    return {
        "verdict": "fake" if mean_p >= thr else "real",
        "prob_fake": round(mean_p, 4),          # mean P(fake) across the sampled frames
        "median_prob_fake": round(float(np.median(probs)), 4),
        "max_prob_fake": round(float(probs.max()), 4),
        "fake_frame_ratio": round(frac_fake, 4),
        "frames_analysed": len(per_frame),
        "frames_with_face": int(sum(1 for f in face_flags if f)) if crop_face else None,
        "total_frames": total,
        "fps": round(fps, 2),
        "threshold": thr,
        "face_crop": crop_face,
        "frames": per_frame,
    }
