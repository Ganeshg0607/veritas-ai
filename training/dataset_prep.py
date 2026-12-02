"""
Veritas AI — Visual Dataset Preparation Pipeline (Celeb-DF v2 / FF++ / Custom).

Recursively scans --video_dir for .mp4 files using lowercase path matching
(supporting Celeb-DF v2: Celeb-real, YouTube-real, Celeb-synthesis),
extracts 15%-margin 256x256 face crops into:
    data/processed/visual/{train,val}/{real,fake}/
with an 80/20 video-level split, and writes dataset_manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm


def classify_video_label(v_path: str) -> str:
    """Infer 'real' or 'fake' label from lowercase path (Celeb-DF v2 & standard folder layouts)."""
    filename = v_path.lower()
    if any(tok in filename for tok in ("celeb-synthesis", "fake", "synthesis", "manipulated", "deepfake", "faceswap")):
        return "fake"
    if any(tok in filename for tok in ("celeb-real", "youtube-real", "real", "original", "authentic")):
        return "real"
    return "unknown"


def extract_face_crop(frame_bgr: np.ndarray, face_cascade: cv2.CascadeClassifier) -> np.ndarray:
    """Detect primary face with 15% margin and resize to 256x256 (centered square-crop fallback)."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        pad_x = int(fw * 0.15)
        pad_y = int(fh * 0.15)
        x1 = max(0, int(x) - pad_x)
        y1 = max(0, int(y) - pad_y)
        x2 = min(w, int(x + fw) + pad_x)
        y2 = min(h, int(y + fh) + pad_y)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size > 0:
            return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)

    side = min(h, w)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    crop = frame_bgr[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)


def process_video(
    video_path: Path,
    out_dir: Path,
    face_cascade: cv2.CascadeClassifier,
    frames_per_video: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return 0

    n_samples = min(frames_per_video, total)
    indices = list(dict.fromkeys(np.linspace(0, total - 1, n_samples, dtype=int).tolist()))
    saved = 0
    stem = video_path.stem

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        face = extract_face_crop(frame, face_cascade)
        out_path = out_dir / f"{stem}_f{idx:05d}.jpg"
        cv2.imwrite(str(out_path), face, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 256x256 face crops from deepfake video datasets.")
    parser.add_argument("--video_dir", type=str, required=True, help="Root folder containing .mp4 videos (e.g. Celeb-DF-v2).")
    parser.add_argument("--output_dir", type=str, default="data/processed/visual", help="Output dataset root.")
    parser.add_argument("--frames_per_video", type=int, default=12, help="Frames to sample per video.")
    parser.add_argument("--val_ratio", type=float, default=0.20, help="Validation split ratio (default 0.20).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split.")
    args = parser.parse_args()

    video_root = Path(args.video_dir)
    out_root = Path(args.output_dir)

    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)

    discovered: List[Tuple[Path, str]] = []
    for root, _, files in os.walk(video_root):
        for fname in files:
            if fname.lower().endswith(".mp4"):
                v_path = os.path.join(root, fname)
                label = classify_video_label(v_path)
                if label in ("real", "fake"):
                    discovered.append((Path(v_path), label))

    if not discovered:
        print(f"[WARN] No labeled .mp4 videos found under {video_root}")
        return

    rng = random.Random(args.seed)
    real_vids = [p for p, lbl in discovered if lbl == "real"]
    fake_vids = [p for p, lbl in discovered if lbl == "fake"]
    rng.shuffle(real_vids)
    rng.shuffle(fake_vids)

    splits: List[Tuple[Path, str, str]] = []
    for label, vids in (("real", real_vids), ("fake", fake_vids)):
        n_val = max(1, int(len(vids) * args.val_ratio)) if len(vids) > 1 else 0
        for i, vp in enumerate(vids):
            split = "val" if i < n_val else "train"
            splits.append((vp, label, split))

    for split in ("train", "val"):
        for label in ("real", "fake"):
            (out_root / split / label).mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "dataset_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["video_path", "label", "split", "frames_extracted"])
        for vp, label, split in tqdm(splits, desc="Extracting 256x256 face crops"):
            dest = out_root / split / label
            count = process_video(vp, dest, face_cascade, args.frames_per_video)
            writer.writerow([str(vp), label, split, count])

    print(f"[DONE] Processed {len(splits)} videos. Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
