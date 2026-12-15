"""diag_imgsz.py - mencari tahu kenapa detektor menghasilkan "tidak ada kotak".

Hanya membaca. Jalankan di folder vidconv (.venv aktif):
    python diag_imgsz.py

Yang dicek:
1. imgsz yang dipakai saat model dilatih (tersimpan di best.pt).
2. Baris predict/imgsz yang SEKARANG ada di src/detector.py.
3. Berapa foto terdeteksi YOLO murni (tanpa OOD) pada imgsz 320, 416, 480, 640.
"""
import glob
import re
import time

import cv2
from ultralytics import YOLO

m = YOLO("models/best.pt")
ta = (getattr(m, "ckpt", None) or {}).get("train_args", {}) or {}
print("== 1. Model ==")
print("kelas            :", len(m.names), list(m.names.values()))
print("imgsz saat latih :", ta.get("imgsz", "(tidak tercatat)"))

print("\n== 2. Isi src/detector.py yang menyangkut ukuran input ==")
try:
    for i, ln in enumerate(open("src/detector.py", encoding="utf-8", errors="ignore"), 1):
        if re.search(r"imgsz|img_sz|\.predict\(|onnx", ln, re.I):
            print(f"{i}: {ln.rstrip()[:150]}")
except FileNotFoundError:
    print("src/detector.py tidak ditemukan")

files = sorted(glob.glob("real_data/images/*.jpg"))[:10] + sorted(glob.glob("dataset/*/*.jpg"))[:10]
files = [f for f in files if cv2.imread(f) is not None]
print(f"\n== 3. YOLO murni (conf 0,05) pada {len(files)} foto ==")
for sz in (320, 416, 480, 640):
    hit, confs, t0 = 0, [], time.time()
    for f in files:
        r = m.predict(cv2.imread(f), conf=0.05, imgsz=sz, agnostic_nms=True, verbose=False)[0]
        if len(r.boxes):
            hit += 1
            confs.append(float(r.boxes.conf.max()))
    ms = 1000 * (time.time() - t0) / max(1, len(files))
    rata = sum(confs) / len(confs) if confs else 0.0
    print(f"imgsz={sz}: terdeteksi {hit}/{len(files)} | yakin rata-rata {rata:.2f} | {ms:.0f} ms/foto")

print("\nBaca hasilnya: imgsz dengan 'terdeteksi' tertinggi dan yakin tertinggi = ukuran yang cocok dengan model.")
