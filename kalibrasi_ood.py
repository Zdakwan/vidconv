import shutil
from pathlib import Path
import cv2
import numpy as np
from src.config import CLASS_NAMES, MODELS_DIR
from src.detector import ProductDetector

model_path = MODELS_DIR / "best.pt"
ood_path = MODELS_DIR / "ood_bank.npz"
backup_path = MODELS_DIR / "ood_bank.npz.bak"

detector = ProductDetector(model_path, CLASS_NAMES, ood_path)
if detector.ood_guard is None:
    raise RuntimeError("models/ood_bank.npz tidak ditemukan.")

print("\n=== PILIH MEREK UNTUK KALIBRASI OOD ===")
for idx, name in enumerate(detector.class_names):
    jumlah_lama = len(detector.ood_guard.bank.get(idx, []))
    print(f"[{idx}] {name} (vektor saat ini: {jumlah_lama})")

target_id = int(input("\nMasukkan nomor merek (0-9): ").strip())
target_name = detector.class_names[target_id]

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak dapat dibuka.")

crops = []
print(f"\n[INSTRUKSI] Arahkan sachet {target_name} ke kamera.")
print("- Tekan SPASI untuk merekam sampel otomatis dari kotak deteksi (target 15 sampel)")
print("- Tekan M jika kotak belum muncul untuk seleksi manual dengan mouse")
print("- Tekan ENTER atau Q jika sudah selesai\n")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    disp = frame.copy()
    h, w = frame.shape[:2]
    face_boxes = detector.human_guardrail.detect_faces(frame)
    raw_boxes = detector._predict_raw(frame, 0.12)

    best_box = None
    best_conf = 0.0
    for x1, y1, x2, y2, conf, cls_id in raw_boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if detector.human_guardrail.should_drop(frame.shape, (x1, y1, x2, y2), face_boxes):
            continue
        if (x2 - x1) * (y2 - y1) < 1500:
            continue
        if conf > best_conf:
            best_conf = conf
            best_box = (x1, y1, x2, y2)

    if best_box is not None:
        bx1, by1, bx2, by2 = best_box
        cv2.rectangle(disp, (bx1, by1), (bx2, by2), (0, 220, 0), 2)
        cv2.putText(disp, f"Siap rekam ({best_conf:.2f})", (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)

    cv2.putText(disp, f"{target_name}: {len(crops)}/15 sampel", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.imshow("Kalibrasi OOD Bank", disp)

    key = cv2.waitKey(1) & 0xFF
    if key == 32 and best_box is not None:  # SPASI
        crop = detector._crop(frame, *best_box)
        if crop is not None and crop.size > 0:
            crops.append(crop)
            print(f"[+] Tersimpan sampel {len(crops)}/15")
    elif key in (ord("m"), ord("M")):
        roi = cv2.selectROI("Kalibrasi OOD Bank", frame, fromCenter=False, showCrosshair=True)
        rx, ry, rw, rh = [int(v) for v in roi]
        if rw > 10 and rh > 10:
            crops.append(frame[ry : ry + rh, rx : rx + rw])
            print(f"[+] Tersimpan sampel manual {len(crops)}/15")
    elif key in (13, ord("q"), ord("Q")) or len(crops) >= 15:
        break

cap.release()
cv2.destroyAllWindows()

if not crops:
    print("[BATAL] Tidak ada sampel yang disimpan.")
else:
    shutil.copy2(ood_path, backup_path)
    new_embs = detector.ood_guard.embed(crops)
    old_embs = detector.ood_guard.bank.get(target_id)
    detector.ood_guard.bank[target_id] = np.vstack([old_embs, new_embs]) if old_embs is not None else new_embs
    detector.ood_guard.save(ood_path)

    cek_skor = [detector.ood_guard.score(c, target_id) for c in crops]
    print(f"\n[OK] {len(crops)} vektor baru ditambahkan ke {target_name} (backup: {backup_path.name}).")
    print(f"[INFO] Skor OOD baru pada sampel webcam {target_name}: min={min(cek_skor):.3f}, rata-rata={np.mean(cek_skor):.3f}")
