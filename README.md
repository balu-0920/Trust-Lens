# TruthLens – Image and Video Deepfake Detection

TruthLens is an AI-powered media analysis project designed to identify potentially manipulated or AI-generated visual content. This repository currently contains the image and video detection components, including face processing, deep learning-based image classification, and video frame analysis.

## Features

### 1. Image Deepfake Detection
- Uses an EfficientNet-B4-based deep learning model for image classification.
- Processes uploaded images for authenticity analysis.
- Includes face detection and face-cropping functionality.
- Generates prediction results based on the trained model.

### 2. Video Deepfake Detection
- Uses OpenCV to process uploaded video files.
- Extracts frames from videos for analysis.
- Analyzes selected frames using the image detection pipeline.
- Aggregates frame-level predictions to produce a video-level result.

### 3. Backend Integration
- Built using FastAPI.
- Provides backend endpoints for image and video analysis.
- Integrates face processing, image inference, and video processing modules.

### 4. Web Interface
- Includes a basic frontend built with HTML, CSS, and JavaScript.
- Provides an interface for interacting with the detection functionality.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, EfficientNet-B4 |
| Image Processing | OpenCV |
| Face Processing | Face detection and cropping |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Model Development | Jupyter Notebook |

## Project Structure

```text
Trust-Lens/
│
├── app/
│   ├── config.py
│   ├── faces.py
│   ├── image_model.py
│   ├── video.py
│   └── main.py
│
├── Notebooks/
│   └── images/
│       ├── image-finetune2.ipynb
│       └── truth.ipynb
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── requirements.txt
├── README.md
└── run.py
```

## Getting Started

### Prerequisites

- Python 3.10 or compatible Python version
- pip
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/balu-0920/Trust-Lens.git
cd Trust-Lens
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Model Weights

The trained model checkpoint is not included in this repository. Place the required EfficientNet-B4 checkpoint in the location expected by the model configuration before running inference.

### 5. Run the Application

```bash
python run.py
```

Refer to the application configuration and startup output for the backend address.

## Model Development

The image model development notebooks are available under `Notebooks/images/`.

They contain the image-model experimentation and fine-tuning work associated with the visual deepfake detection pipeline.

## Current Scope

This repository currently focuses on:

- Image-based deepfake detection.
- Video frame extraction and analysis.
- Face detection and preprocessing.
- Backend integration for visual media analysis.

Audio deepfake detection is not included in this current contribution and will be integrated separately.

## Future Improvements

- Integrate audio deepfake detection.
- Improve multimodal analysis across image, video, and audio.
- Enhance prediction reporting and explainability.
- Evaluate model performance on diverse real-world datasets.
- Improve frontend integration and user experience.

## Disclaimer

TruthLens is an ongoing project. Model predictions should be treated as automated assessments rather than definitive proof that media is authentic or manipulated.
