r"""
Veritas AI — ASVspoof 2019 LA Dataset Preparation Script.

Reads your existing ASVspoof2019 LA folder directly (no manual sorting needed!):
  - ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
  - ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt
  - ASVspoof2019_LA_train/flac/*.flac
  - ASVspoof2019_LA_dev/flac/*.flac

Converts balanced bonafide (real) and spoof (fake) .flac files into 16 kHz mono .wav files under:
  data/processed/audio/{train,val}/{real,fake}/

Usage (Windows PowerShell from veritas-ai/training/):
  ..\backend\venv\Scripts\python.exe prepare_asvspoof2019.py --la_dir "C:\Users\Mahesh\OneDrive\Desktop\GC\LA"
"""

from __future__ import annotations

import argparse
import random
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile
from tqdm import tqdm

try:
    import soundfile as sf  # optional fast .flac reader
except ImportError:
    sf = None


def parse_protocol(protocol_path: Path) -> List[Tuple[str, str]]:
    """Parse ASVspoof 2019 CM protocol lines -> list of (utterance_id, 'real'|'fake')."""
    entries: List[Tuple[str, str]] = []
    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utt_id = parts[1]
            key = parts[-1].lower()
            if key == "bonafide":
                entries.append((utt_id, "real"))
            elif key == "spoof":
                entries.append((utt_id, "fake"))
    return entries


def convert_flac_to_wav(src_flac: Path, dst_wav: Path, target_sr: int = 16000) -> bool:
    """Convert .flac to 16 kHz mono 16-bit PCM .wav via soundfile or ffmpeg."""
    if dst_wav.exists() and dst_wav.stat().st_size > 64:
        return True

    if sf is not None:
        try:
            data, sr = sf.read(str(src_flac), dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if sr == target_sr:
                pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
                wavfile.write(str(dst_wav), target_sr, pcm16)
                return True
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_flac),
        "-ar", str(target_sr),
        "-ac", "1",
        "-acodec", "pcm_s16le",
        str(dst_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and dst_wav.exists()


def prepare_split(
    split_name: str,
    protocol_path: Path,
    flac_dir: Path,
    out_root: Path,
    max_per_class: int,
    seed: int,
) -> None:
    entries = parse_protocol(protocol_path)
    reals = [u for u, lbl in entries if lbl == "real"]
    fakes = [u for u, lbl in entries if lbl == "fake"]

    rng = random.Random(seed)
    rng.shuffle(reals)
    rng.shuffle(fakes)

    # Balance real & fake counts so the classifier does not overfit to the majority spoof class
    cap = min(max_per_class, len(reals), len(fakes)) if max_per_class > 0 else min(len(reals), len(fakes))
    selected = [(u, "real") for u in reals[:cap]] + [(u, "fake") for u in fakes[:cap]]

    (out_root / split_name / "real").mkdir(parents=True, exist_ok=True)
    (out_root / split_name / "fake").mkdir(parents=True, exist_ok=True)

    ok_count = 0
    missing = 0
    for utt_id, label in tqdm(selected, desc=f"Converting {split_name} ({cap} real + {cap} fake)"):
        src = flac_dir / f"{utt_id}.flac"
        if not src.exists():
            missing += 1
            continue
        dst = out_root / split_name / label / f"{utt_id}.wav"
        if convert_flac_to_wav(src, dst):
            ok_count += 1

    print(f"[{split_name.upper()}] Converted {ok_count}/{len(selected)} clips (missing={missing})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ASVspoof 2019 LA .flac files into Veritas AI training folders.")
    parser.add_argument("--la_dir", type=str, required=True, help='Path to LA folder (e.g. "C:\\Users\\Mahesh\\OneDrive\\Desktop\\GC\\LA")')
    parser.add_argument("--output_dir", type=str, default="data/processed/audio", help="Output folder for train/val WAVs")
    parser.add_argument("--max_train_per_class", type=int, default=2500, help="Balanced clips per class for train (default 2500)")
    parser.add_argument("--max_val_per_class", type=int, default=600, help="Balanced clips per class for val (default 600)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    la_root = Path(args.la_dir)
    out_root = Path(args.output_dir)
    proto_dir = la_root / "ASVspoof2019_LA_cm_protocols"

    prepare_split(
        split_name="train",
        protocol_path=proto_dir / "ASVspoof2019.LA.cm.train.trn.txt",
        flac_dir=la_root / "ASVspoof2019_LA_train" / "flac",
        out_root=out_root,
        max_per_class=args.max_train_per_class,
        seed=args.seed,
    )
    prepare_split(
        split_name="val",
        protocol_path=proto_dir / "ASVspoof2019.LA.cm.dev.trl.txt",
        flac_dir=la_root / "ASVspoof2019_LA_dev" / "flac",
        out_root=out_root,
        max_per_class=args.max_val_per_class,
        seed=args.seed + 1,
    )
    print(f"\n[DONE] Audio dataset ready at: {out_root.resolve()}")
    print("Next step: python train_audio_detector.py --data_dir data/processed/audio --epochs 20")


if __name__ == "__main__":
    main()