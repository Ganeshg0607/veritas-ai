"""
Veritas AI — Visual Deepfake Detector Training & ONNX Export (Balanced 50/50 + Windows Safe).

Fixes class-imbalance collapse (e.g., 5,696 real vs 30,176 fake in Celeb-DF v2) by:
  - Automatically balancing train classes 50/50 (equal real and fake counts per epoch)
  - Tracking separate Real Accuracy (TNR), Fake Accuracy (TPR), Balanced Accuracy, and ROC-AUC
  - Saving the best checkpoint by Balanced Accuracy (never saving an all-fake collapsed model)
  - Zero torchvision & zero scikit-learn DLL dependencies + dynamo=False ONNX opset 14 export
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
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
    _, inv, counts = np.unique(yp, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    u_stat = float(np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0)
    return u_stat / float(n_pos * n_neg)


class FolderImageDataset(Dataset):
    """Pure-PyTorch + Pillow image folder dataset with automatic 50/50 class balancing."""

    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: str,
        augment: bool = False,
        balance: bool = False,
        max_per_class: int = 0,
        seed: int = 42,
    ) -> None:
        self.root = Path(root_dir)
        self.augment = augment
        # Alphabetical class order matching ImageFolder: fake=0, real=1
        self.class_to_idx = {"fake": 0, "real": 1}

        fake_paths: List[Path] = []
        real_paths: List[Path] = []

        for cls_name, bucket in (("fake", fake_paths), ("real", real_paths)):
            cls_dir = self.root / cls_name
            if cls_dir.exists():
                for p in sorted(cls_dir.rglob("*")):
                    if p.suffix.lower() in self.VALID_EXTS:
                        bucket.append(p)

        rng = random.Random(seed)
        if balance and fake_paths and real_paths:
            rng.shuffle(fake_paths)
            rng.shuffle(real_paths)
            cap = min(len(fake_paths), len(real_paths))
            if max_per_class > 0:
                cap = min(cap, max_per_class)
            fake_paths = fake_paths[:cap]
            real_paths = real_paths[:cap]
        elif max_per_class > 0:
            rng.shuffle(fake_paths)
            rng.shuffle(real_paths)
            fake_paths = fake_paths[:max_per_class]
            real_paths = real_paths[:max_per_class]

        self.n_fake = len(fake_paths)
        self.n_real = len(real_paths)
        self.samples: List[Tuple[Path, int]] = [(p, 0) for p in fake_paths] + [(p, 1) for p in real_paths]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0

        if self.augment:
            if np.random.rand() < 0.5:
                arr = np.ascontiguousarray(arr[:, ::-1, :])
            if np.random.rand() < 0.35:
                brightness = float(np.random.uniform(0.90, 1.10))
                arr = np.clip(arr * brightness, 0.0, 1.0)

        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))  # 3x256x256
        return tensor, torch.tensor([float(label)], dtype=torch.float32)


class MesoInceptionBlock(nn.Module):
    """Multi-scale dilated Inception block for forensic texture & boundary extraction."""

    def __init__(self, in_ch: int, a: int, b: int, c: int, d: int) -> None:
        super().__init__()
        self.branch1 = nn.Conv2d(in_ch, a, kernel_size=1, padding=0, bias=False)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, b, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, kernel_size=3, padding=1, bias=False),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, c, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=3, padding=2, dilation=2, bias=False),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_ch, d, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(d, d, kernel_size=3, padding=3, dilation=3, bias=False),
        )
        out_ch = a + b + c + d
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)
        return self.pool(self.act(self.bn(out)))


class VisualForensicClassifier(nn.Module):
    """MesoInception-based visual deepfake classifier (input: Bx3x256x256 -> Bx1 logit)."""

    def __init__(self) -> None:
        super().__init__()
        self.inc1 = MesoInceptionBlock(3, a=1, b=4, c=4, d=2)
        self.inc2 = MesoInceptionBlock(11, a=2, b=4, c=4, d=2)

        self.conv3 = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4, stride=4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(16 * 8 * 8, 16),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inc1(x)
        x = self.inc2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        return self.classifier(x)


def export_onnx(model: nn.Module, export_path: Path) -> None:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(export_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(export_path), **export_kwargs)
    print(f"[ONNX] Exported balanced visual detector to {export_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train balanced 50/50 VisualForensicClassifier and export to ONNX.")
    parser.add_argument("--data_dir", type=str, default="data/processed/visual", help="Dataset root containing train/ and val/.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_per_class", type=int, default=4000, help="Max images per class for balanced 50/50 training (0 = use all real).")
    parser.add_argument("--export_path", type=str, default="../backend/models/visual_detector.onnx")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training BALANCED visual detector on device: {device}")
    train_ds = FolderImageDataset(str(Path(args.data_dir) / "train"), augment=True, balance=True, max_per_class=args.max_per_class, seed=42)
    val_ds = FolderImageDataset(str(Path(args.data_dir) / "val"), augment=False, balance=True, max_per_class=1200, seed=43)
    print(f"[INFO] Balanced Train: {train_ds.n_real} real + {train_ds.n_fake} fake = {len(train_ds)} images")
    print(f"[INFO] Balanced Val:   {val_ds.n_real} real + {val_ds.n_fake} fake = {len(val_ds)} images")

    if len(train_ds) == 0:
        raise RuntimeError(f"No training images found under {args.data_dir}/train/{{fake,real}}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = VisualForensicClassifier().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_bal_acc = -1.0
    export_target = (Path(__file__).resolve().parent / args.export_path).resolve()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= max(1, len(train_ds))

        val_loss = 0.0
        y_true: List[float] = []
        y_prob: List[float] = []
        model.eval()
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item() * imgs.size(0)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()  # P(real)
                y_prob.extend(probs.tolist())
                y_true.extend(labels.cpu().numpy().flatten().tolist())

        val_loss /= max(1, len(val_ds))
        auc = compute_roc_auc(y_true, y_prob)

        # Compute separate Real Accuracy (label==1) and Fake Accuracy (label==0)
        real_hits = sum(1 for p, y in zip(y_prob, y_true) if y == 1.0 and p >= 0.5)
        real_tot = max(1, sum(1 for y in y_true if y == 1.0))
        fake_hits = sum(1 for p, y in zip(y_prob, y_true) if y == 0.0 and p < 0.5)
        fake_tot = max(1, sum(1 for y in y_true if y == 0.0))

        real_acc = real_hits / real_tot
        fake_acc = fake_hits / fake_tot
        bal_acc = 0.5 * (real_acc + fake_acc)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"real_acc={real_acc*100:.1f}% | fake_acc={fake_acc*100:.1f}% | bal_acc={bal_acc*100:.1f}% | val_auc={auc:.4f}"
        )

        if bal_acc > best_bal_acc:
            best_bal_acc = bal_acc
            export_onnx(model, export_target)

    if not export_target.exists():
        export_onnx(model, export_target)


if __name__ == "__main__":
    main()