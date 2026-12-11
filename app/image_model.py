"""Image model: EfficientNet-B4 binary classifier (label 1 = FAKE, 0 = REAL).

The architecture and preprocessing are copied from images-finetune.ipynb so the
checkpoint you saved there (best_finetuned.pt) loads without any changes.
"""
import io
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image

from . import config

log = logging.getLogger("deepfake.image")


class DeepfakeClassifier(nn.Module):
    def __init__(self, freeze_blocks=5, dropout=0.4):
        super().__init__()
        base = tvm.efficientnet_b4(weights=None)          # weights come from your checkpoint
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(1792, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 1))
        self.freeze_blocks = freeze_blocks

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.head(x).squeeze(1)                    # raw logit, shape (B,)


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoints saved from Kaggle can contain numpy scalars (e.g. val_auc),
        # which the safe loader rejects. It is your own file, so this is fine.
        log.warning("weights_only load failed, retrying with weights_only=False (own file).")
        return torch.load(path, map_location="cpu", weights_only=False)


class ImageDetector:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.path = None
        self.error = None
        self.tf = T.Compose([
            T.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(config.IMG_MEAN, config.IMG_STD),
        ])

    # ------------------------------------------------------------------ loading
    @staticmethod
    def find_checkpoint():
        d = config.IMAGE_MODEL_DIR
        if not d.exists():
            return None
        files = sorted([p for p in d.rglob("*") if p.suffix.lower() in (".pt", ".pth")])
        # prefer a file with "finetuned" in the name if there are several
        files.sort(key=lambda p: ("finetuned" not in p.name.lower(), p.name))
        return files[0] if files else None

    def load(self):
        ckpt_path = self.find_checkpoint()
        if ckpt_path is None:
            self.error = f"No .pt/.pth file found in {config.IMAGE_MODEL_DIR}"
            return False
        try:
            ckpt = _load_checkpoint(ckpt_path)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model = DeepfakeClassifier()
            try:
                model.load_state_dict(sd, strict=True)
            except Exception:
                # fallback used in the notebook: match tensors by position / shape
                keep = lambda kv: not kv[0].endswith("num_batches_tracked")
                ck = [kv for kv in sd.items() if keep(kv)]
                me = [kv for kv in model.state_dict().items() if keep(kv)]
                if len(ck) != len(me) or any(a[1].shape != b[1].shape for a, b in zip(ck, me)):
                    raise RuntimeError("Checkpoint does not match the EfficientNet-B4 architecture.")
                model.load_state_dict({mk: cv for (mk, _), (_, cv) in zip(me, ck)}, strict=False)
            self.model = model.to(self.device).eval()
            self.path, self.error = str(ckpt_path), None
            log.info("Image model loaded from %s on %s", ckpt_path, self.device)
            return True
        except Exception as e:                       # keep the server alive, report the problem
            self.error = f"Failed to load {ckpt_path.name}: {e}"
            log.exception("image model load failed")
            return False

    @property
    def ready(self):
        return self.model is not None

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def predict_pil_batch(self, images, batch_size=16):
        """images: list[PIL.Image] -> np.ndarray of P(fake)."""
        probs = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self.tf(im.convert("RGB")) for im in images[i:i + batch_size]]).to(self.device)
            probs.append(torch.sigmoid(self.model(x).float()).cpu().numpy())
        return np.concatenate(probs) if probs else np.array([])

    def predict_image_bytes(self, data: bytes, crop_face=False):
        img = Image.open(io.BytesIO(data)).convert("RGB")
        face_found = None
        if crop_face:
            from .faces import crop_largest_face
            img, face_found = crop_largest_face(img)
        p = float(self.predict_pil_batch([img])[0])
        thr = config.IMAGE_THRESHOLD
        return {
            "verdict": "fake" if p >= thr else "real",
            "prob_fake": round(p, 4),
            "threshold": thr,
            "face_cropped": face_found,
        }
