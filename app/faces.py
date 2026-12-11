"""Optional face cropping with OpenCV's built-in Haar cascade (no extra downloads)."""
import logging

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("deepfake.faces")
_cascade = None
_disabled = False


def _get_cascade():
    global _cascade, _disabled
    if _cascade is None and not _disabled:
        try:
            c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if c.empty():
                raise RuntimeError("cascade file could not be loaded")
            _cascade = c
        except Exception as e:
            _disabled = True
            log.warning("Face detection unavailable (%s). Reinstall OpenCV: "
                        "pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python "
                        "&& pip install opencv-python-headless. Using full images instead.", e)
    return _cascade


def crop_largest_face(pil_img: Image.Image, margin=0.25):
    """Returns (cropped PIL image, True) or (original image, False) if no face is found."""
    cascade = _get_cascade()
    if cascade is None:
        return pil_img, False
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_side = max(40, int(min(h, w) * 0.08))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    if len(faces) == 0:
        return pil_img, False
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(fw * margin), int(fh * margin)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w, x + fw + mx), min(h, y + fh + my)
    return Image.fromarray(rgb[y0:y1, x0:x1]), True