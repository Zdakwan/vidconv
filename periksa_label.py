"""periksa_label.py - memeriksa dan memperbaiki kotak label foto di real_data.

Pakai (folder vidconv, .venv aktif):
    python periksa_label.py mantap        # hanya foto yang namanya memuat 'mantap'
    python periksa_label.py               # (tanpa argumen = 'mantap')

Kontrol di jendela:
    SPASI = kotak sudah benar, lanjut      B = mundur satu foto
    R     = gambar ulang kotak (seret mouse, ENTER simpan, C batal)
    D     = buang foto ini (dipindah ke real_data/dibuang, bisa dikembalikan)
    Q     = selesai
Label lama dicadangkan dulu ke real_data/labels_cadangan (jangan di-commit).
"""
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

pola = (sys.argv[1] if len(sys.argv) > 1 else "mantap").lower()
img_dir, lbl_dir = Path("real_data/images"), Path("real_data/labels")
cad, buang = Path("real_data/labels_cadangan"), Path("real_data/dibuang")
cad.mkdir(exist_ok=True)
buang.mkdir(exist_ok=True)

files = [f for f in sorted(img_dir.glob("*.jpg")) if pola in f.stem.lower()]
if not files:
    raise SystemExit(f"Tidak ada foto bernama '*{pola}*' di real_data/images")

kotak = Counter()
for f in files:
    lb = lbl_dir / (f.stem + ".txt")
    if lb.exists():
        kotak[" ".join(lb.read_text().split()[1:5])] += 1
print(f"{len(files)} foto. Kotak yang paling sering dipakai:")
for k, n in kotak.most_common(3):
    print(f"  {n} foto memakai kotak '{k}' (cx cy w h)")
print("Kalau hampir semua sama, itu kotak tetap (bukan hasil gambar), periksa satu per satu.\n")

i = 0
while 0 <= i < len(files):
    f = files[i]
    lb = lbl_dir / (f.stem + ".txt")
    im = cv2.imread(str(f))
    if im is None:
        i += 1
        continue
    # foto HP bisa sangat besar: perkecil agar seluruh foto muat di layar
    s = min(1.0, 680 / im.shape[0], 1000 / im.shape[1])
    imd = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s))) if s < 1 else im
    H, W = imd.shape[:2]
    baris = lb.read_text().strip().splitlines() if lb.exists() else []
    cid = baris[0].split()[0] if baris else None
    view = imd.copy()
    for ln in baris:
        _, cx, cy, w, h = ln.split()[:5]
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        cv2.rectangle(view, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 255, 0), 2)
    cv2.putText(view, f"{i + 1}/{len(files)} {f.name[:38]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(view, "SPASI=benar  R=gambar ulang  D=buang  B=mundur  Q=selesai", (8, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imshow("periksa_label", view)
    k = cv2.waitKey(0) & 0xFF
    if k == ord("q"):
        break
    elif k == ord(" "):
        i += 1
    elif k == ord("b"):
        i = max(0, i - 1)
    elif k == ord("r"):
        if cid is None:
            print("  foto ini belum punya label, id kelas tidak diketahui; lewati")
            i += 1
            continue
        x, y, w, h = cv2.selectROI("periksa_label", imd, showCrosshair=False)
        if w >= 20 and h >= 20:
            if lb.exists() and not (cad / lb.name).exists():
                shutil.copy2(lb, cad / lb.name)
            lb.write_text(f"{cid} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
            print(f"  diperbaiki: {f.name}")
            i += 1
    elif k == ord("d"):
        shutil.move(str(f), str(buang / f.name))
        if lb.exists():
            shutil.move(str(lb), str(buang / lb.name))
        print(f"  dibuang: {f.name}")
        files.pop(i)
cv2.destroyAllWindows()
print("Selesai.")
