import sys, time, cv2
import numpy as np
from ultralytics import YOLO

m = YOLO("models/best.pt")


def ambil_frame():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    print("Hentikan Streamlit (Ctrl+C) dulu kalau masih jalan.")
    print("Arahkan sachet ke kamera (jarak 30-50 cm). Foto diambil 6 detik lagi...")
    t = time.time()
    frame = None
    while time.time() - t < 6:
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame


frame = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else ambil_frame()
assert frame is not None, "gambar/kamera tidak terbaca"
cv2.imwrite("diag_frame.jpg", frame)
H, W = frame.shape[:2]
print(f"ukuran frame: {W}x{H} | kecerahan rata-rata: {frame.mean():.0f} (0=hitam, 255=putih)")


def kanvas(img, k):
    h, w = img.shape[:2]
    rng = np.random.RandomState(0)
    g = rng.randint(80, 170, (h * k, w * k, 3), dtype=np.uint8)
    y, x = (h * k - h) // 2, (w * k - w) // 2
    g[y:y + h, x:x + w] = img
    return g


varian = [("asli", frame), ("zoomout2x", kanvas(frame, 2)), ("zoomout3x", kanvas(frame, 3))]
for nama, img in varian:
    hh, ww = img.shape[:2]
    for sz in (416, 640):
        r = m.predict(img, conf=0.01, imgsz=sz, agnostic_nms=True, verbose=False)[0]
        top = sorted(r.boxes, key=lambda b: -float(b.conf[0]))[:3]
        if not top:
            print(f"{nama:<10} imgsz={sz}: tidak ada kotak")
        for b in top:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            print(f"{nama:<10} imgsz={sz}: {m.names[int(b.cls[0])]:<18} conf={float(b.conf[0]):.2f} "
                  f"lebar={100 * (x2 - x1) / ww:.0f}% tinggi={100 * (y2 - y1) / hh:.0f}%")
        cv2.imwrite(f"diag_{nama}_{sz}.jpg", r.plot())
print("\nGambar hasil: diag_frame.jpg dan diag_<variasi>_<ukuran>.jpg")