"""perbaiki_ood.py - menambah potongan foto webcam asli ke bank OOD, mengecek
tahap penyaringan kotak, memperbarui models/ood_bank.npz, dan menyetel ambang OOD.
"""
import glob
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.config import CLASS_NAMES
from src.detector import ProductDetector

OUT = open("hasil_perbaiki_ood.txt", "w", encoding="utf-8")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")
    OUT.flush()


det = ProductDetector("models/best.pt", list(CLASS_NAMES))
names = det.class_names
g = det.ood_guard
if g is None:
    raise SystemExit("Guardrail OOD tidak aktif (ood_bank.npz tidak terbaca).")


def kelas_dari_nama(path, id_label):
    stem = os.path.basename(path).rsplit(".", 1)[0].lower()
    # Urutkan dari nama kelas terpanjang agar Luwak_White_Coffe tidak tertukar Kopi_Luwak
    indexed_names = sorted(enumerate(names), key=lambda x: len(x[1]), reverse=True)
    for i, n in indexed_names:
        if stem.startswith(n.lower()):
            return i
    datar = stem.replace("_", "").replace(" ", "")
    for i, n in indexed_names:
        if datar.startswith(n.lower().replace("_", "")):
            return i
    return id_label if 0 <= id_label < len(names) else None


# ---- 1. Baca foto asli + kotak label dari real_data --------------------------------
per_kelas = {}
for f in sorted(glob.glob("real_data/images/*.jpg")):
    lb = Path(f).parent.parent / "labels" / (Path(f).stem + ".txt")
    if not lb.exists():
        continue
    baris = lb.read_text(encoding="utf-8").strip().splitlines()
    if not baris:
        continue
    c, cx, cy, w, h = baris[0].split()[:5]
    im = cv2.imread(f)
    if im is None:
        continue
    H, W = im.shape[:2]
    cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
    crop = det._crop(im, int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2))
    k = kelas_dari_nama(f, int(float(c)))
    if crop is None or k is None:
        continue
    per_kelas.setdefault(k, []).append((f, im, crop))

pakai, uji = {}, {}
for k, lst in per_kelas.items():
    uji[k] = [x for i, x in enumerate(lst) if i % 5 == 4]
    pakai[k] = [x for i, x in enumerate(lst) if i % 5 != 4]
P("Foto asli per kelas (dipakai/ditahan untuk uji):",
  {names[k]: f"{len(pakai[k])}/{len(uji[k])}" for k in sorted(per_kelas)})

# ---- 2. Cek tahap pembuangan kotak (tanpa OOD) -------------------------------------
P("\n== 1. Kotak hilang di tahap mana (tanpa OOD) ==")
sampel = [x[1] for k in uji for x in uji[k]][:8]
orig_drop = det.human_guardrail.should_drop
for i, im in enumerate(sampel, 1):
    d1, _ = det.detect(im, confidence_threshold=0.25, use_ood=False)
    dr = dict(det.last_diag["drops"])
    det.human_guardrail.should_drop = lambda *a, **k: False
    d2, _ = det.detect(im, confidence_threshold=0.25, use_ood=False)
    det.human_guardrail.should_drop = orig_drop
    P(f"foto {i}: normal {len(d1)}d | tanpa penjaga manusia {len(d2)}d | drops={ {k: v for k, v in dr.items() if v} }")


# ---- 3. Skor OOD foto asli yang ditahan: sebelum dan sesudah -----------------------
def skor_uji():
    out = []
    for k in uji:
        if k in g.bank:
            out += [float(g.score(x[2], k)) for x in uji[k]]
    return np.array(out)


def skor_asing():
    out = []
    for f in sorted(glob.glob("ood_test/*.jpg")):
        im = cv2.imread(f)
        if im is None:
            continue
        e = g.embed([im])[0]
        out.append(max(float((b @ e).max()) for b in g.bank.values()))
    return np.array(out)


sebelum, asing_sebelum = skor_uji(), skor_asing()
P("\n== 2. Skor OOD foto asli yang ditahan (bank LAMA) ==")
if len(sebelum):
    P(f"jumlah {len(sebelum)} | min {sebelum.min():.3f} | median {np.median(sebelum):.3f} | maks {sebelum.max():.3f}")
if len(asing_sebelum):
    P(f"objek asing ood_test ({len(asing_sebelum)}): median {np.median(asing_sebelum):.3f} | maks {asing_sebelum.max():.3f}")

# ---- 4. Tambah potongan asli (termasuk Kapal_Api) ke bank --------------------------
bank_asli = {k: np.array(v) for k, v in g.bank.items()}
for k, lst in pakai.items():
    crops = [x[2] for x in lst]
    crops = crops + [cv2.flip(c, 1) for c in crops]
    emb = np.asarray(g.embed(crops))
    if emb.ndim != 2:
        raise SystemExit(f"bentuk embedding tak terduga: {emb.shape}")
    g.bank[k] = np.vstack([g.bank[k], emb]) if k in g.bank else emb

sesudah, asing_sesudah = skor_uji(), skor_asing()
P("\n== 3. Setelah potongan asli ditambahkan ==")
if len(sesudah):
    P(f"foto ditahan: min {sesudah.min():.3f} | median {np.median(sesudah):.3f} | maks {sesudah.max():.3f}")
if len(asing_sesudah):
    P(f"objek asing : median {np.median(asing_sesudah):.3f} | maks {asing_sesudah.max():.3f}")

# ---- 5. Simpan bank OOD & otomatis perbarui ood_thresh.txt jika membaik ------------
if len(sesudah) and len(sebelum) and np.median(sesudah) >= np.median(sebelum):
    if not os.path.exists("models/ood_bank_lama.npz"):
        shutil.copy("models/ood_bank.npz", "models/ood_bank_lama.npz")
    g.save("models/ood_bank.npz")
    P("\n[OK] models/ood_bank.npz diperbarui (cadangan: models/ood_bank_lama.npz)")
    p10 = float(np.percentile(sesudah, 10))
    ambang_baru = round(max(0.50, min(0.66, p10 - 0.02)), 2)
    Path("ood_thresh.txt").write_text(f"{ambang_baru:.2f}\n", encoding="utf-8")
    P(f"[OK] ood_thresh.txt otomatis disetel ke {ambang_baru:.2f} (p10 foto asli = {p10:.3f})")
else:
    g.bank = bank_asli
    P("\n[TIDAK DISIMPAN] skor foto ditahan tidak naik; bank lama tetap dipakai.")

OUT.close()
