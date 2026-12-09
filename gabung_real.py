"""Gabungkan foto webcam asli (real_data/) ke generated_dataset_v3.

Jalankan di Colab SETELAH buat_dataset_v3.py dan SEBELUM train_yolo.py:
  !python gabung_real.py --real real_data --out generated_dataset_v3 --rep 8

- Setiap 5 foto, 1 foto masuk val (tanpa augmentasi) -> metrik val ASLI untuk kelas lemah.
- Sisanya masuk train, digandakan --rep kali dengan variasi cahaya, blur, dan flip.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--real", type=Path, default=Path("real_data"))
ap.add_argument("--out", type=Path, default=Path("generated_dataset_v3"))
ap.add_argument("--rep", type=int, default=8)
a = ap.parse_args()
random.seed(0)
np.random.seed(0)

files = sorted((a.real / "images").glob("*.jpg"))
if not files:
    raise SystemExit("real_data/images kosong")


def save(img, lines, split, stem):
    cv2.imwrite(str(a.out / "images" / split / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (a.out / "labels" / split / f"{stem}.txt").write_text("".join(lines))


def variant(img, lines):
    img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-30, 30))
    if random.random() < 0.4:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        new = []
        for ln in lines:
            c, x, y, w, h = ln.split()
            new.append(f"{c} {1 - float(x):.6f} {y} {w} {h}\n")
        lines = new
    return img, lines


ntr = nva = 0
for i, f in enumerate(files):
    lbl = a.real / "labels" / (f.stem + ".txt")
    if not lbl.exists():
        continue
    lines = lbl.read_text().splitlines(keepends=True)
    img = cv2.imread(str(f))
    if img is None:
        continue
    if i % 5 == 4:
        save(img, lines, "val", f"real_{f.stem}")
        nva += 1
    else:
        save(img, lines, "train", f"real_{f.stem}")
        ntr += 1
        for j in range(a.rep):
            vi, vl = variant(img, lines)
            save(vi, vl, "train", f"real_{f.stem}_v{j}")
            ntr += 1
print(f"Ditambahkan: train={ntr}, val={nva}")
