# Veritas AI — Multi-Modal Deepfake Video, AI-Video & Voice Cloning Detection System

Veritas AI is a production-grade, Windows CPU-compatible and cloud-deployable multi-modal forensic web application built with **FastAPI + ONNX Runtime + OpenCV + SciPy + MoviePy** on the backend, **PyTorch-to-ONNX** for model training, and a **single-file Synthora-styled HTML/CSS/JS** frontend.

## Architecture Overview

- **`backend/forensics_engine.py` (`DeepfakeForensicsEngine`)**:
  - **Visual Face-Swap & Lip-Sync Branch**: Haar Cascade primary face detection (15% margin, `256×256`), `visual_detector.onnx` (`1.0 - sigmoid(logit)`), spatial heuristics (perimeter seam & `medianBlur(3)` noise-residual mismatch, interior skin luma & YCrCb chroma over-smoothing, mouth ROI Sobel gradient ratio vs. upper-face, ocular asymmetry), and `COLORMAP_TURBO` Grad-CAM + `COLORMAP_INFERNO` artifact difference masks.
  - **Full-Frame Generative AI / Diffusion & Temporal Shimmer Branch**: 2D FFT log & linear high-frequency drop-off (`high_energy / mid_energy`), scene-wide Laplacian over-smoothing, camera sensor noise suppression (`noise_std < 3.2`), and consecutive-frame Laplacian texture shimmer normalized by luminance shift.
  - **Frame & Timestamp Localization**: Uniform sampling up to 16 frames with per-frame `anomaly_score`, `flagged` (`>= 0.45`), and top 6 explanatory frames.
  - **Acoustic Spoof & Voice Cloning Branch**: `16 kHz` mono PCM extraction (`scipy.io.wavfile` / `ffmpeg` / `moviepy`), 64-band log Mel-spectrogram (`1×64×128`), `audio_detector.onnx`, 4 acoustic spoof markers (vocoder HF cutoff `>= 5.5 kHz`, spectral flatness, spectral flux, ZCR variance), `0.5s` segment scoring, and Time-Frequency Grad-CAM (`magma` + `turbo`).
  - **Late Fusion**: `0.65 * S_v + 0.35 * S_a` (auto-fallback for silent or audio-only inputs) with single-modality safeguard (`S_v >= 0.56` or `S_a >= 0.65`).
- **`backend/main.py`**: FastAPI server serving `frontend/index.html` on `/` plus `/api/health`, `/api/sample-demo?profile=0..5`, `/api/analyze-multimodal`, and `/api/analyze-audio`.
- **`frontend/index.html`**: Single-file Synthora-styled UI with zero build step required, 8 interactive modal views, Live Forensic Scanner (Video + Audio switcher, `#gradcamCanvas` viewport, sample selector `0–5`, clickable frame timeline chips, batch multi-file ranking, session history, HTML/JSON audit export, 5-step pipeline, and 2×2 confusion matrix).
- **`training/`**: `dataset_prep.py`, `train_visual_detector.py` (`VisualForensicClassifier` -> `backend/models/visual_detector.onnx`), and `train_audio_detector.py` (`AudioForensicCNN` -> `backend/models/audio_detector.onnx`) with zero `torchvision`/`torchaudio` dependencies.

---

## Quick Start — Windows 10/11 (PowerShell / VS Code)

### Option A: One-Click Launcher
```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows.ps1
```

### Option B: Manual Setup (Windows Application Control Safe)
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
py -3.11 -m venv backend\venv
.\backend\venv\Scripts\python.exe -m pip install --upgrade pip
.\backend\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

---

## Quick Start — GitHub Codespaces / Linux / macOS

```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
python -m pip install -r backend/requirements.txt
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## Training Custom ONNX Models (Optional)

Veritas AI works out-of-the-box on CPU without pre-trained `.onnx` weights via its calibrated forensic heuristics. To train and auto-export `.onnx` weights:

```bash
python -m pip install -r training/requirements-train.txt
python training/dataset_prep.py --video_dir /path/to/Celeb-DF-v2 --output_dir training/data/processed/visual
python training/train_visual_detector.py --data_dir training/data/processed/visual --epochs 15
python training/train_audio_detector.py --data_dir training/data/processed/audio --epochs 20
```
Exported models are automatically placed in `backend/models/visual_detector.onnx` and `backend/models/audio_detector.onnx`.

---

## Cloud Deployment (Docker & Render Blueprint)

### Local Docker
```bash
docker build -t veritas-ai .
docker run -p 8000:8000 veritas-ai
```

### One-Click Render Deployment + Custom Domain HTTPS
1. Push this repository to GitHub.
2. In the Render Dashboard, choose **New + -> Blueprint** and select your repository (`render.yaml` is auto-detected).
3. Render builds the Docker container (`ffmpeg` + `libglib2.0-0` + headless OpenCV), verifies `/api/health`, and provisions free TLS/HTTPS.
4. Under **Settings -> Custom Domains**, attach your domain and add the CNAME/A DNS records for automatic HTTPS.
