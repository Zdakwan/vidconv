"""Ambil frame latar dari webcam (TANPA sachet) untuk melatih model.

Jalankan: python ambil_latar.py
Selama 60 detik, gerakkan kamera pelan ke meja, dinding, rak, dan ruangan sekitar.
Tangan boleh masuk frame, tapi JANGAN ada sachet atau kemasan minuman.
"""
import os
import time

import cv2

OUT = "latar"
DURASI = 60      # detik
JEDA = 0.7       # detik antar foto

os.makedirs(OUT, exist_ok=True)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
print("Hentikan Streamlit (Ctrl+C) dulu kalau masih jalan.")
print("Mulai 5 detik lagi. Gerakkan kamera ke berbagai latar. JANGAN tampilkan sachet.")
time.sleep(5)

mulai = time.time()
terakhir = 0.0
n = len([f for f in os.listdir(OUT) if f.lower().endswith(".jpg")])
while time.time() - mulai < DURASI:
    ok, frame = cap.read()
    if not ok:
        continue
    if time.time() - terakhir >= JEDA and frame.mean() > 25:   # lewati frame gelap
        cv2.imwrite(os.path.join(OUT, f"latar_{n:03d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        n += 1
        terakhir = time.time()
cap.release()
print(f"Selesai. Total foto di folder '{OUT}': {n}")