"""
Veritas AI — Acoustic Voice-Cloning Detector Training & ONNX Export (Windows Application Control Safe).

Architecture: AudioForensicCNN
  - 4-block 2D CNN (Conv2d + BatchNorm2d + ReLU + MaxPool2d)
  - AdaptiveAvgPool2d((4, 4)) on 1x64x128 z-normalized log Mel-spectrograms
  - Linear(128*4*4, 64) -> ReLU -> Dropout -> Linear(64, 1)

Zero torchaudio & zero scikit-learn DLL dependencies (uses pure-NumPy ROC-AUC & accuracy).
Auto-exports trained model to: ../backend/models/audio_detector.onnx (opset 14, dynamic batch axis).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def compute_roc_auc(y_true: List[float], y_prob: List[float]) -> float:
    """Pure-NumPy exact ROC-AUC (Mann-Whitney U statistic) — avoids blocked sklearn DLLs on Windows."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pos = yt == 1.0
    neg = yt == 0.0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(yp)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(yp) + 1, dtype=np.float64)
    # Average ranks for ties
    _, inv, counts = np.unique(yp, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    u_stat = float(np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0)
    return u_stat / float(n_pos * n_neg)


def build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(20.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_pts = np.array([mel_to_hz(float(m)) for m in mel_pts])
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)

    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (freqs - f_l) / max(f_c - f_l, 1e-6)
        down = (f_r - freqs) / max(f_r - f_c, 1e-6)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))
    return fb


class AudioSpectrogramDataset(Dataset):
    """Loads 16 kHz WAV files from {root}/{fake,real}/ and computes 1x64x128 z-normalized log Mel-spectrograms."""

    def __init__(self, root_dir: str, target_sr: int = 16000) -> None:
        self.root = Path(root_dir)
        self.target_sr = target_sr
        self.fb = build_mel_filterbank(sr=target_sr, n_fft=512, n_mels=64)
        self.class_to_idx = {"fake": 0, "real": 1}
        self.samples: List[Tuple[Path, int]] = []

        for cls_name, idx in self.class_to_idx.items():
            cls_dir = self.root / cls_name
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.rglob("*.wav")):
                self.samples.append((p, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _wav_to_mel(self, path: Path) -> np.ndarray:
        sr, data = wavfile.read(str(path))
        arr = np.asarray(data)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            pcm = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
        else:
            pcm = arr.astype(np.float32)

        if sr != self.target_sr and sr > 0:
            gcd = math.gcd(int(sr), int(self.target_sr))
            pcm = signal.resample_poly(pcm, self.target_sr // gcd, sr // gcd).astype(np.float32)

        if pcm.size < 512:
            pcm = np.pad(pcm, (0, 512 - pcm.size))

        _, _, zxx = signal.stft(pcm, fs=self.target_sr, nperseg=512, noverlap=256)
        power = np.abs(zxx) ** 2 + 1e-10
        log_mel = np.log(np.dot(self.fb, power) + 1e-6).astype(np.float32)
        resized = cv2.resize(log_mel, (128, 64), interpolation=cv2.INTER_AREA)
        norm = (resized - float(np.mean(resized))) / (float(np.std(resized)) + 1e-5)
        return norm[None, :, :]  # 1x64x128

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        mel = self._wav_to_mel(path)
        return torch.from_numpy(mel), torch.tensor([float(label)], dtype=torch.float32)


class AudioForensicCNN(nn.Module):
    """4-block 2D CNN + AdaptiveAvgPool2d((4, 4)) for 1x64x128 Mel-spectrogram spoof detection."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def export_onnx(model: nn.Module, export_path: Path) -> None:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 1, 64, 128, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["mel_spectrogram"],
        output_names=["logits"],
        dynamic_axes={"mel_spectrogram": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(export_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(export_path), **export_kwargs)
    print(f"[ONNX] Exported audio detector to {export_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AudioForensicCNN and export to ONNX.")
    parser.add_argument("--data_dir", type=str, default="data/processed/audio", help="Dataset root containing train/ and val/.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--export_path", type=str, default="../backend/models/audio_detector.onnx")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training on device: {device}")
    train_ds = AudioSpectrogramDataset(str(Path(args.data_dir) / "train"))
    val_ds = AudioSpectrogramDataset(str(Path(args.data_dir) / "val"))
    print(f"[INFO] Loaded {len(train_ds)} train clips, {len(val_ds)} val clips.")

    if len(train_ds) == 0:
        raise RuntimeError(f"No training .wav files found under {args.data_dir}/train/{{fake,real}}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AudioForensicCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    export_target = (Path(__file__).resolve().parent / args.export_path).resolve()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for mels, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            mels, labels = mels.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(mels)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs_size(mels)
        train_loss /= max(1, len(train_ds))

        val_loss = 0.0
        y_true: List[float] = []
        y_prob: List[float] = []
        model.eval()
        with torch.no_grad():
            for mels, labels in val_loader:
                mels, labels = mels.to(device), labels.to(device)
                logits = model(mels)
                val_loss += criterion(logits, labels).item() * mels.size(0)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                y_prob.extend(probs.tolist())
                y_true.extend(labels.cpu().numpy().flatten().tolist())

        val_loss /= max(1, len(val_ds))
        auc = compute_roc_auc(y_true, y_prob)
        preds = [1.0 if p >= 0.5 else 0.0 for p in y_prob]
        acc = sum(1 for a, b in zip(preds, y_true) if a == b) / max(1, len(y_true))
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={acc*100:.2f}% | val_auc={auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            export_onnx(model, export_target)

    if not export_target.exists():
        export_onnx(model, export_target)


def imgs_size(t: torch.Tensor) -> int:
    return int(t.size(0))


if __name__ == "__main__":
    main()