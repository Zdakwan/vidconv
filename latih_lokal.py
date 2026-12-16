"""latih_lokal.py - fine-tune model di CPU laptop memakai foto asli dengan label yang sudah benar.

Jalankan (folder vidconv, .venv aktif, Streamlit dihentikan, laptop dicolok):
    python latih_lokal.py 8        # 8 epoch (default 8)

Yang dilakukan:
1. Membuang semua foto 'real*' lama di generated_dataset_v3 (termasuk label Kapal Api yang salah).
2. Memasukkan ulang real_data dengan kotak yang sudah diperbaiki. ID kelas diambil dari NAMA FILE
   dan nama kelas model, jadi tidak tergantung nomor di file label. Setiap foto ke-5 per kelas
   menjadi val (tanpa augmentasi), sisanya train x4 dengan variasi cahaya/blur/flip.
3. Memakai sebagian foto sintetis (1.200 train, 300 val) supaya cepat di CPU.
4. Fine-tune dari models/best.pt di imgsz 416 (backbone dibekukan supaya lebih cepat).
5. Hasil disimpan di models/best_baru.pt. models/best.pt TIDAK ditimpa.
"""
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
IMGSZ, REP, N_SINT_TRAIN, N_SINT_VAL = 416, 4, 1200, 300
random.seed(0)

ds = Path("generated_dataset_v3")
if not (ds / "images/train").exists():
    raise SystemExit("generated_dataset_v3 tidak ada. Buat dulu dengan buat_dataset_v3.py.")
if not Path("models/best.pt").exists():
    raise SystemExit("models/best.pt tidak ada.")

shutil.copy2("models/best.pt", "models/best_sebelum_latih_lokal.pt") if not Path("models/best_sebelum_latih_lokal.pt").exists() else None
model = YOLO("models/best.pt")
names = [model.names[i] for i in sorted(model.names)]
print("kelas model:", names)


def norm(s):
    return s.lower().replace("_", "")


def kelas_dari_nama(nama):
    s = norm(nama)
    if s.startswith("toracafe"):
        s = "torabika"
    for i, n in enumerate(names):
        if s.startswith(norm(n)):
            return i
    return None


# 1. buang foto real* lama --------------------------------------------------------------
dibuang = 0
for sub in ("images", "labels"):
    for sp in ("train", "val"):
        for f in (ds / sub / sp).glob("real*"):
            f.unlink()
            dibuang += 1
print("foto/label real* lama dibuang:", dibuang)


# 2. masukkan real_data yang sudah benar ------------------------------------------------
def variasi(img, baris):
    img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-30, 30))
    if random.random() < 0.4:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        baru = []
        for ln in baris:
            c, x, y, w, h = ln.split()[:5]
            baru.append(f"{c} {1 - float(x):.6f} {y} {w} {h}")
        baris = baru
    return img, baris


def simpan(img, baris, sp, stem):
    cv2.imwrite(str(ds / "images" / sp / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (ds / "labels" / sp / f"{stem}.txt").write_text("\n".join(baris) + "\n")


per_kelas, lewati = {}, 0
for f in sorted(Path("real_data/images").glob("*.jpg")):
    lb = Path("real_data/labels") / (f.stem + ".txt")
    k = kelas_dari_nama(f.name)
    if not lb.exists() or k is None:
        lewati += 1
        continue
    baris = []
    for ln in lb.read_text().splitlines():
        p = ln.split()
        if len(p) >= 5:
            baris.append(" ".join([str(k)] + p[1:5]))
    if baris:
        per_kelas.setdefault(k, []).append((f, baris))

n_tr = n_va = 0
for k, lst in per_kelas.items():
    for i, (f, baris) in enumerate(lst):
        img = cv2.imread(str(f))
        if img is None:
            continue
        if i % 5 == 4:
            simpan(img, baris, "val", f"realfix_{f.stem}")
            n_va += 1
        else:
            simpan(img, baris, "train", f"realfix_{f.stem}")
            n_tr += 1
            for j in range(REP):
                vi, vb = variasi(img, baris)
                simpan(vi, vb, "train", f"realfix_{f.stem}_v{j}")
                n_tr += 1
print("foto asli per kelas:", {names[k]: len(v) for k, v in sorted(per_kelas.items())},
      "| dilewati (nama tak dikenal/tanpa label):", lewati)
print(f"realfix ditambahkan: train={n_tr}, val={n_va}")

# 3. daftar train/val ---------------------------------------------------------------------
def daftar(sp, n_sint):
    semua = sorted((ds / "images" / sp).glob("*.jpg"))
    real = [p for p in semua if p.name.startswith("realfix_")]
    sint = [p for p in semua if not p.name.startswith("realfix_")]
    random.shuffle(sint)
    return [str(p.resolve()) for p in real + sint[:n_sint]]


tr, va = daftar("train", N_SINT_TRAIN), daftar("val", N_SINT_VAL)
(ds / "lokal_train.txt").write_text("\n".join(tr) + "\n", encoding="utf-8")
(ds / "lokal_val.txt").write_text("\n".join(va) + "\n", encoding="utf-8")
data = {"path": str(ds.resolve()), "train": str((ds / "lokal_train.txt").resolve()),
        "val": str((ds / "lokal_val.txt").resolve()), "names": {i: n for i, n in enumerate(names)}}
yaml_path = ds / "latih_lokal.yaml"
yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
print(f"gambar latih {len(tr)} | val {len(va)} | epoch {EPOCHS} | imgsz {IMGSZ}")

# 4. latih ------------------------------------------------------------------------------------
model.train(data=str(yaml_path), epochs=EPOCHS, imgsz=IMGSZ, batch=16, freeze=10, workers=0, device="cpu",
            project=str(Path("runs_lokal").resolve()), name="ft_lokal", exist_ok=True, plots=False)

# 5. simpan tanpa menimpa best.pt --------------------------------------------------------
best = Path(model.trainer.save_dir) / "weights" / "best.pt"
shutil.copy2(best, "models/best_baru.pt")
print("\n[OK] Model baru: models/best_baru.pt  (models/best.pt belum diubah)")
print("Cadangan model lama: models/best_sebelum_latih_lokal.pt")
