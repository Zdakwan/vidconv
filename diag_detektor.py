"""diag_detektor.py - mencari di tahap mana kotak YOLO hilang di ProductDetector.

Hanya membaca. Jalankan di folder vidconv (.venv aktif):
    python diag_detektor.py
Hasil juga disimpan di hasil_detektor.txt
"""
import glob
import inspect

import cv2
from ultralytics import YOLO

from src.config import CLASS_NAMES
from src.detector import ProductDetector

OUT = open("hasil_detektor.txt", "w", encoding="utf-8")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")
    OUT.flush()


raw_model = YOLO("models/best.pt")
det = ProductDetector("models/best.pt", list(CLASS_NAMES))
thr = open("ood_thresh.txt", encoding="utf-8").read().strip() if glob.glob("ood_thresh.txt") else "(tidak ada)"
P("ood_thresh.txt :", thr)
P("detect()       :", inspect.signature(det.detect))
P("guardrail      :", type(det.ood_guard).__name__ if getattr(det, "ood_guard", None) is not None else None)

files = sorted(glob.glob("real_data/images/*.jpg"))[:8] + sorted(glob.glob("dataset/*/*.jpg"))[:6]
P(f"\n== {len(files)} foto: YOLO murni vs ProductDetector ==")
P(f"{'foto':<34} {'YOLO':<26} {'tanpa OOD':<10} {'dengan OOD':<11} ood_skor")
for f in files:
    im = cv2.imread(f)
    if im is None:
        continue
    r = raw_model.predict(im, conf=0.05, imgsz=640, agnostic_nms=True, verbose=False)[0]
    if not len(r.boxes):
        P(f"{f[-34:]:<34} tidak ada kotak")
        continue
    b = max(r.boxes, key=lambda x: float(x.conf[0]))
    cls, conf = int(b.cls[0]), float(b.conf[0])
    x1, y1, x2, y2 = [max(0, int(v)) for v in b.xyxy[0].tolist()]
    yolo_txt = f"{raw_model.names[cls]} {conf:.2f}"

    def jalan(use_ood):
        try:
            d, u = det.detect(im, confidence_threshold=0.25, use_ood=use_ood)
            return f"{len(d)}d/{len(u)}u"
        except Exception as e:
            return f"ERR {type(e).__name__}"

    skor = "-"
    try:
        crop = im[y1:y2, x1:x2]
        skor = f"{float(det.ood_guard.score(crop, cls)):.3f}"
    except Exception as e:
        skor = f"ERR {type(e).__name__}"
    P(f"{f[-34:]:<34} {yolo_txt:<26} {jalan(False):<10} {jalan(True):<11} {skor}")

P("\n(d = deteksi, u = unknown. Kolom 'tanpa OOD' menunjukkan apakah kotak hilang sebelum atau sesudah guardrail.)")

P("\n== Isi detect() (maks. 160 baris) ==")
try:
    for i, ln in enumerate(inspect.getsource(ProductDetector.detect).splitlines()[:160], 1):
        P(f"{i:>3}| {ln}")
except Exception as e:
    P("gagal membaca sumber:", e)
OUT.close()
