# Deepfake Detector (image · video · audio)

A small web app that runs your two fine-tuned models:

| Tab   | Model                                   | Input                     | Output                        |
|-------|-----------------------------------------|---------------------------|-------------------------------|
| Image | EfficientNet-B4 (`images-finetune.ipynb`) | photo of a face           | real vs AI-generated          |
| Video | the same image model                    | video, split into frames  | per-frame scores + overall    |
| Audio | Wav2Vec2 (`audio.ipynb`)                | speech audio file         | real human vs AI-cloned voice |

Backend: FastAPI + PyTorch. Frontend: plain HTML/CSS/JS served by the same server (no Node.js needed).

## 1. Put your models in place

```
models/
├── image/
│   └── best_finetuned.pt            <- from images-finetune.ipynb
└── audio/
    ├── model.safetensors            <- contents of deepfake_voice_model.zip
    ├── config.json
    ├── preprocessor_config.json
    └── inference_config.json
```

## 2. Install (Python 3.10, 3.11 or 3.12)

**Windows (PowerShell / CMD)**
```
cd deepfake-detector
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**
```
cd deepfake-detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

No NVIDIA GPU? Install the smaller CPU build of PyTorch first, then the rest:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Run

```
python run.py
```
Your browser opens at http://127.0.0.1:8000. In the page header, both model pills should be green ("ready").
If one is red, hover over it to see why.

## Notes

* **mp3 / m4a / aac audio** may need [ffmpeg](https://ffmpeg.org/download.html) on your PATH. WAV and FLAC work without it.
* **Video**: 16 frames are sampled evenly by default (change in the UI, or `VIDEO_FRAMES=32`). With "crop to face" on,
  a face is found in each frame (OpenCV Haar cascade) and only that crop goes to the model.
* **Audio**: only the first 3 minutes are analysed (`MAX_AUDIO_SECONDS`). Silence is trimmed with Silero VAD exactly like in training.
* Thresholds: image uses 0.5 (`IMAGE_THRESHOLD`), audio uses `threshold_fake` from `inference_config.json`.

### Settings (environment variables, all optional)
`PORT`, `HOST`, `OPEN_BROWSER=0`, `VIDEO_FRAMES`, `MAX_AUDIO_SECONDS`, `MAX_UPLOAD_MB`, `IMAGE_THRESHOLD`,
`IMAGE_MODEL_DIR`, `AUDIO_MODEL_DIR`.

### API (if you want to call it from code)
```
curl -F "file=@face.jpg"  http://127.0.0.1:8000/api/predict/image
curl -F "file=@clip.mp4" -F "n_frames=16" http://127.0.0.1:8000/api/predict/video
curl -F "file=@voice.wav" http://127.0.0.1:8000/api/predict/audio
curl http://127.0.0.1:8000/api/health
```
Interactive docs: http://127.0.0.1:8000/docs

## Troubleshooting

| Problem | Fix |
|---|---|
| Pill says "not loaded" | Check the file names/locations in step 1, then restart `python run.py`. |
| `Architecture mismatch` for the image model | The checkpoint must come from the notebook (EfficientNet-B4 + the custom head). |
| Port already in use | `PORT=8001 python run.py` (Windows CMD: `set PORT=8001` then `python run.py`). |
| Audio: "no speech detected" | The clip has no voice (or very little). That is intended behaviour. |
| Slow video analysis | Normal on CPU. Lower the frame count in the UI. |
