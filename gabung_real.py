"""Gabungkan foto webcam asli (real_data/) ke generated_dataset_v3.

Jalankan di Colab SETELAH buat_dataset_v3.py dan SEBELUM train_yolo.py:
  !python gabung_real.py --real real_data --out generated_dataset_v3 --rep 8

- Id kelas diambil dari NAMA FILE (Merek_waktu.jpg) dan dicocokkan dengan dataset.yaml di --out,
  jadi id label selalu mengikuti kelas dataset yang sedang dipakai (tidak bisa bergeser).
- Per merek, setiap 5 foto, 1 foto masuk val (tanpa augmentasi) -> metrik val ASLI.
- Sisanya masuk train, digandakan --rep kali dengan variasi cahaya, blur, dan flip.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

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

yaml_path = a.out / "dataset.yaml"
if not yaml_path.exists():
    raise SystemExit(f"{yaml_path} tidak ada. Jalankan buat_dataset_v3.py dulu.")
names = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["names"]
name2id = {n: int(i) for i, n in names.items()}
print("kelas dataset:", {int(i): n for i, n in names.items()})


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
urut = {}      # merek -> jumlah foto yang sudah diproses (untuk aturan val per merek)
ringkas = {}   # merek -> [train, val]
dilewati = []
for f in files:
    merek = f.stem.rsplit("_", 1)[0]
    if merek not in name2id:
        dilewati.append(f.name)
        continue
    lbl = a.real / "labels" / (f.stem + ".txt")
    if not lbl.exists():
        continue
    cid = name2id[merek]
    lines = []
    for ln in lbl.read_text().splitlines():
        p = ln.split()
        if len(p) == 5:
            lines.append(f"{cid} {p[1]} {p[2]} {p[3]} {p[4]}\n")
    if not lines:
        continue
    img = cv2.imread(str(f))
    if img is None:
        continue
    j = urut.get(merek, 0)
    urut[merek] = j + 1
    r = ringkas.setdefault(merek, [0, 0])
    if j % 5 == 4:
        save(img, lines, "val", f"real_{f.stem}")
        nva += 1
        r[1] += 1
    else:
        save(img, lines, "train", f"real_{f.stem}")
        ntr += 1
        r[0] += 1
        for k in range(a.rep):
            vi, vl = variant(img, lines)
            save(vi, vl, "train", f"real_{f.stem}_v{k}")
            ntr += 1
            r[0] += 1
for m, (t, v) in sorted(ringkas.items()):
    print(f"  {m:<20} id={name2id[m]}  train={t:<4} val={v}")
if dilewati:
    print(f"DILEWATI {len(dilewati)} foto (merek tidak ada di dataset.yaml), contoh: {dilewati[:3]}")
print(f"Ditambahkan: train={ntr}, val={nva}")
