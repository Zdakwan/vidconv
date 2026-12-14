"""Ambil foto sachet asli dari webcam + gambar kotak label (format YOLO).

Pakai:  python ambil_sachet.py Luwak_White_Coffe
Kontrol (jendela preview):
  SPASI = bekukan frame, lalu gambar kotak di sekeliling sachet
          (seret mouse, ENTER/SPASI = simpan, C = batal)
  Q     = selesai
Hasil: real_data/images/*.jpg dan real_data/labels/*.txt
"""
import sys
import time
from pathlib import Path

import cv2

# 7 kelas, urutan alfabet = urutan id di buat_dataset_v3.py / dataset.yaml
CLASSES = ["Good_Day", "Indocafe", "Kapal_Api", "Kopi_Luwak",
           "Luwak_White_Coffe", "Maxtea", "Torabika"]

# peringatan bila dataset/ di laptop berisi kelas yang berbeda dari daftar di atas
_d = Path("dataset")
if _d.is_dir():
    _ada = sorted(p.name for p in _d.iterdir() if p.is_dir())
    if _ada and _ada != CLASSES:
        print("PERINGATAN: kelas di dataset/ =", _ada, "\n            berbeda dari CLASSES di skrip ini.")

if len(sys.argv) < 2 or sys.argv[1] not in CLASSES:
    print("Pakai: python ambil_sachet.py <Merek>\nPilihan:", ", ".join(CLASSES))
    sys.exit(1)

merek = sys.argv[1]
cid = CLASSES.index(merek)
img_dir, lbl_dir = Path("real_data/images"), Path("real_data/labels")
img_dir.mkdir(parents=True, exist_ok=True)
lbl_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera tidak bisa dibuka. Hentikan Streamlit dulu.")
    sys.exit(1)

n = len(list(img_dir.glob(f"{merek}_*.jpg")))
print(f"Merek: {merek} | sudah ada {n} foto. Variasikan jarak, sudut, tangan, latar.")
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    view = frame.copy()
    cv2.putText(view, f"{merek}: {n} foto | SPASI=ambil Q=selesai", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("ambil_sachet", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        x, y, w, h = cv2.selectROI("ambil_sachet", frame, showCrosshair=False)
        if w < 20 or h < 20:
            print("batal")
            continue
        H, W = frame.shape[:2]
        stem = f"{merek}_{int(time.time() * 1000)}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        (lbl_dir / f"{stem}.txt").write_text(
            f"{cid} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
        n += 1
        print(f"tersimpan {n}")
cap.release()
cv2.destroyAllWindows()
print(f"Selesai. Total foto {merek}: {n}")
