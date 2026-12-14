"""Pembuat dataset YOLO v3 (sachet dekat, latar nyata, tangan).

Beda dari v2:
- skala bungkus 8%-95% lebar frame (v2 hanya 6%-44%), jadi close-up ikut terlatih
- latar dari foto nyata (--bg-dir, mis. frame webcam) dicampur dengan latar sintetis
- penghalang berbentuk jari/tangan di tepi bungkus
- bungkus boleh terpotong di tepi frame
- gambar latar kosong sebagai contoh negatif (menekan kotak palsu seukuran frame)
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.dataset_generator import _make_background, _write_yolo_label

IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Folder varian di dataset_split -> kelas merek. UBAH di sini kalau tim memutuskan lain.
MAPPING = {
    "good_day_cappucino": "Good_Day",
    "good_day_coolin": "Good_Day",
    "kapal_api_special_mix": "Kapal_Api",
    "luwak_white_coffe": "Luwak_White_Coffe",
    "tora_cafe_chocolate": "Torabika",
    "tora_moka": "Torabika",
    "torabika_cappucino": "Torabika",
    "energen_coklat": "Energen",
    "energen_kacang_hijau": "Energen",
    "indocafe_coffeemix": "Indocafe",
    "indocafe_coffeemix_mild": "Indocafe",
    "indocafe_coffeemix_rich_strong": "Indocafe",
    "maxtea_jahe": "Maxtea",
    "maxtea_tarik": "Maxtea",
}
EXCLUDE = ("energen", "indocafe", "maxtea", "good", "kapal", "luwak", "tora", "nutri", "gadjah")
SKIN = [(105, 140, 190), (90, 125, 175), (130, 165, 215), (80, 110, 160)]
fallback_count = [0, 0]


def group_key(path: Path):
    m = re.match(r"(.+?)_(?:jpg|png|jpeg)\.rf\.", path.name, re.I)
    return (path.parent.name, m.group(1) if m else path.stem)


def collect_sources(split_dir: Path, single_dir: Path):
    seen, by_class = {}, {}
    for var, cls in MAPPING.items():
        for sp in ("train", "val"):
            d = split_dir / sp / var
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in IMG:
                    h = hashlib.md5(f.read_bytes()).hexdigest()
                    seen.setdefault(h, set()).add(cls)
                    by_class.setdefault(cls, {})[h] = f
    plan, dropped = {}, 0
    for cls, items in by_class.items():
        files = [f for h, f in items.items() if len(seen[h]) == 1]
        dropped += len(items) - len(files)
        plan[cls] = {"files": files, "single": False}
    if single_dir.is_dir():
        for folder in sorted(single_dir.iterdir()):
            if folder.is_dir() and folder.name not in plan:
                imgs = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMG]
                if imgs:
                    plan[folder.name] = {"files": imgs, "single": len(imgs) < 5}
    print(f"foto dibuang karena identik di beberapa merek: {dropped}")
    return plan


def split_groups(files, ratio=0.2):
    groups = {}
    for f in files:
        groups.setdefault(group_key(f), []).append(f)
    keys = sorted(groups)
    random.shuffle(keys)
    nval = max(1, int(len(keys) * ratio)) if len(keys) >= 5 else 0
    val = [f for k in keys[:nval] for f in groups[k]]
    train = [f for k in keys[nval:] for f in groups[k]]
    return train, val


def grabcut_cadangan(img):
    """Cadangan bila pemotongan latar polos gagal: GrabCut dengan kotak awal (margin 6%).
    Mengembalikan (potongan, mask) atau None bila hasilnya tidak masuk akal."""
    h, w = img.shape[:2]
    s = min(1.0, 320.0 / max(h, w))
    small = cv2.resize(img, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    sh, sw = small.shape[:2]
    mx, my = int(sw * 0.06), int(sh * 0.06)
    gm = np.zeros((sh, sw), np.uint8)
    try:
        cv2.grabCut(small, gm, (mx, my, sw - 2 * mx, sh - 2 * my),
                    np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = (((gm == 1) | (gm == 3)) * 255).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = ((lab == k) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    frac = float(filled.mean()) / 255.0
    if frac < 0.20 or frac > 0.97:
        return None
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_NEAREST)
    x, y, bw, bh = cv2.boundingRect(filled)
    if bw < 16 or bh < 16:
        return None
    return img[y:y + bh, x:x + bw], filled[y:y + bh, x:x + bw]


def _cadangan_atau_utuh(img, full):
    res = grabcut_cadangan(img)
    if res is not None:
        return res
    fallback_count[0] += 1
    return img, full


def extract_foreground(img):
    """Potong bungkus dari latar polos; kalau gagal, pakai seluruh gambar."""
    h, w = img.shape[:2]
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
                             img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0).astype(np.int16)
    diff = np.abs(img.astype(np.int16) - bg).sum(axis=2)
    mask = ((diff > 60) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    full = np.full((h, w), 255, np.uint8)
    fallback_count[1] += 1
    if n <= 1:
        return _cadangan_atau_utuh(img, full)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = ((lab == k) * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    frac = float(filled.mean()) / 255.0
    if frac < 0.10 or frac > 0.95:
        return _cadangan_atau_utuh(img, full)
    x, y, bw, bh = cv2.boundingRect(filled)
    return img[y:y + bh, x:x + bw], filled[y:y + bh, x:x + bw]


def augment(img, mask, canvas):
    cw, ch = canvas
    h, w = img.shape[:2]
    # campuran jauh (8-45% lebar) dan dekat (40-95% lebar)
    frac = random.uniform(0.08, 0.45) if random.random() < 0.65 else random.uniform(0.40, 0.95)
    tw = max(24, int(cw * frac))
    th = max(24, int(tw * h / w))
    if th > ch * 0.98:
        th = int(ch * 0.98)
        tw = max(24, int(th * w / h))
    obj = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_AREA)
    if random.random() < 0.5:
        obj, alpha = cv2.flip(obj, 1), cv2.flip(alpha, 1)
    angle = random.uniform(-35, 35) if random.random() < 0.7 else random.uniform(0, 360)
    M = cv2.getRotationMatrix2D((tw / 2, th / 2), angle, random.uniform(0.9, 1.1))
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    rw, rh = int(th * sin + tw * cos), int(th * cos + tw * sin)
    M[0, 2] += rw / 2 - tw / 2
    M[1, 2] += rh / 2 - th / 2
    obj = cv2.warpAffine(obj, M, (rw, rh), borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(alpha, M, (rw, rh), borderValue=0)
    src = np.float32([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]])
    shift = min(rw, rh) * random.uniform(0.02, 0.10)
    dst = src + np.float32(np.random.uniform(-shift, shift, (4, 2)))
    P = cv2.getPerspectiveTransform(src, dst)
    obj = cv2.warpPerspective(obj, P, (rw, rh), borderValue=(0, 0, 0))
    alpha = cv2.warpPerspective(alpha, P, (rw, rh), borderValue=0)
    obj = cv2.convertScaleAbs(obj, alpha=random.uniform(0.65, 1.45), beta=random.uniform(-45, 45))
    if random.random() < 0.45:
        k = random.choice([3, 5])
        obj = cv2.GaussianBlur(obj, (k, k), 0)
    if random.random() < 0.6:
        noise = np.random.normal(0, random.uniform(4, 18), obj.shape).astype(np.int16)
        obj = np.clip(obj.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    return obj, alpha


def paste(bg, obj, alpha, allow_out=0.25):
    """Tempel bungkus; boleh terpotong di tepi (maks 25%). Kembalikan (gambar, bbox) atau None."""
    H, W = bg.shape[:2]
    oh, ow = obj.shape[:2]
    s = min(1.0, (W * 1.05) / ow, (H * 1.05) / oh)
    if s < 1.0:
        obj = cv2.resize(obj, (max(8, int(ow * s)), max(8, int(oh * s))))
        alpha = cv2.resize(alpha, (obj.shape[1], obj.shape[0]))
        oh, ow = obj.shape[:2]
    mx, my = int(ow * allow_out), int(oh * allow_out)
    x = random.randint(-mx, max(-mx, W - ow + mx))
    y = random.randint(-my, max(-my, H - oh + my))
    x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + ow), min(H, y + oh)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    o = obj[y1 - y:y2 - y, x1 - x:x2 - x]
    a = alpha[y1 - y:y2 - y, x1 - x:x2 - x]
    solid_all = int((alpha > 20).sum())
    solid_vis = int((a > 20).sum())
    if solid_all == 0 or solid_vis / solid_all < 0.7:
        return None
    m = (a.astype(np.float32) / 255.0)[..., None]
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    bg[y1:y2, x1:x2] = (o.astype(np.float32) * m + roi * (1 - m)).astype(np.uint8)
    pts = cv2.findNonZero((a > 20).astype(np.uint8))
    if pts is None:
        return None
    bx, by, bw, bh = cv2.boundingRect(pts)
    return bg, (x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh)


def get_background(size, bg_files, p_real=0.6):
    if bg_files and random.random() < p_real:
        im = cv2.imread(str(random.choice(bg_files)))
        if im is not None:
            h, w = im.shape[:2]
            s = random.uniform(0.5, 1.0)
            ch_, cw_ = max(32, int(h * s)), max(32, int(w * s))
            y, x = random.randint(0, h - ch_), random.randint(0, w - cw_)
            out = cv2.resize(im[y:y + ch_, x:x + cw_], (size, size))
            if random.random() < 0.5:
                out = cv2.flip(out, 1)
            return cv2.convertScaleAbs(out, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-30, 30))
    return _make_background(size, size)


def add_fingers(img, bbox):
    """Jari/tangan sintetis di tepi bungkus (label tetap seluruh bungkus, seperti kondisi nyata)."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 40 or bh < 40:
        return img
    mask = np.zeros(img.shape[:2], np.uint8)
    for _ in range(random.randint(1, 3)):
        side = random.choice("LRB")
        if side == "L":
            cx, cy = x1 + random.randint(-int(bw * 0.02), int(bw * 0.12)), random.randint(y1 + bh // 4, y2 - bh // 4)
        elif side == "R":
            cx, cy = x2 - random.randint(-int(bw * 0.02), int(bw * 0.12)), random.randint(y1 + bh // 4, y2 - bh // 4)
        else:
            cx, cy = random.randint(x1 + bw // 4, x2 - bw // 4), y2 - random.randint(-int(bh * 0.02), int(bh * 0.10))
        axes = (max(6, int(bw * random.uniform(0.07, 0.14))), max(6, int(bh * random.uniform(0.15, 0.30))))
        cv2.ellipse(mask, (int(cx), int(cy)), axes, random.uniform(0, 180), 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    skin = np.full_like(img, random.choice(SKIN))
    m = (mask.astype(np.float32) / 255.0)[..., None]
    return (img.astype(np.float32) * (1 - m) + skin.astype(np.float32) * m).astype(np.uint8)


def make_sample(path: Path, size: int, bg_files, hand_prob: float):
    img = cv2.imread(str(path))
    if img is None:
        return None
    crop, mask = extract_foreground(img)
    obj, alpha = augment(crop, mask, (size, size))
    res = paste(get_background(size, bg_files), obj, alpha)
    if res is None:
        return None
    out, bbox = res
    if bbox[2] - bbox[0] < 16 or bbox[3] - bbox[1] < 16:
        return None
    if random.random() < hand_prob:
        out = add_fingers(out, bbox)
    return out, bbox


def make_negative(path: Path, size: int):
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    s = random.uniform(0.6, 1.0)
    ch_, cw_ = int(h * s), int(w * s)
    y, x = random.randint(0, h - ch_), random.randint(0, w - cw_)
    crop = cv2.resize(img[y:y + ch_, x:x + cw_], (size, size))
    if random.random() < 0.5:
        crop = cv2.flip(crop, 1)
    return cv2.convertScaleAbs(crop, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-30, 30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", type=Path, default=Path("dataset_split"))
    ap.add_argument("--single-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--neg-dir", type=Path, default=None)
    ap.add_argument("--bg-dir", type=Path, default=Path("latar"))
    ap.add_argument("--out", type=Path, default=Path("generated_dataset_v3"))
    ap.add_argument("--train-per-class", type=int, default=300)
    ap.add_argument("--val-per-class", type=int, default=60)
    ap.add_argument("--single-train", type=int, default=250)
    ap.add_argument("--neg-variants", type=int, default=8)
    ap.add_argument("--bg-negatives", type=int, default=150)
    ap.add_argument("--hand-prob", type=float, default=0.4)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    bg_files = []
    if a.bg_dir and a.bg_dir.is_dir():
        bg_files = sorted(f for f in a.bg_dir.iterdir() if f.suffix.lower() in IMG)
    print(f"foto latar nyata: {len(bg_files)}" + ("" if bg_files else "  (TIDAK ADA, memakai latar sintetis saja)"))

    plan = collect_sources(a.split_dir, a.single_dir)
    names = sorted(plan)
    for sp in ("train", "val"):
        (a.out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (a.out / "labels" / sp).mkdir(parents=True, exist_ok=True)

    for cid, cls in enumerate(names):
        info = plan[cls]
        if info["single"]:
            sets = {"train": (info["files"], a.single_train), "val": ([], 0)}
        else:
            tr, va = split_groups(info["files"])
            sets = {"train": (tr, a.train_per_class), "val": (va, a.val_per_class)}
        written = {"train": 0, "val": 0}
        for sp, (files, n) in sets.items():
            if not files:
                continue
            tries = 0
            while written[sp] < n and tries < n * 4:
                tries += 1
                res = make_sample(random.choice(files), a.size, bg_files, a.hand_prob)
                if res is None:
                    continue
                img, bbox = res
                stem = f"{cls}_{sp}_{written[sp]:04d}"
                cv2.imwrite(str(a.out / "images" / sp / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                _write_yolo_label(a.out / "labels" / sp / f"{stem}.txt", cid, bbox, a.size, a.size)
                written[sp] += 1
        print(f"{cid:>2} {cls:<20} sumber={len(info['files']):<5} train={written['train']:<4} val={written['val']:<3}"
              + ("  (foto sedikit, lemah)" if info["single"] else ""))

    if bg_files:
        for j in range(a.bg_negatives):
            sp = "val" if j % 6 == 0 else "train"
            img = get_background(a.size, bg_files, p_real=1.0)
            stem = f"bgneg_{j:04d}"
            cv2.imwrite(str(a.out / "images" / sp / f"{stem}.jpg"), img)
            (a.out / "labels" / sp / f"{stem}.txt").write_text("", encoding="utf-8")
        print(f"gambar latar kosong (negatif): {a.bg_negatives}")

    if a.neg_dir and a.neg_dir.is_dir():
        allneg = sorted(f for f in a.neg_dir.iterdir()
                        if f.suffix.lower() in IMG and not any(x in f.name.lower() for x in EXCLUDE))
        hold = allneg[::3]
        use = [f for f in allneg if f not in hold]
        (a.out / "ood_holdout.txt").write_text("\n".join(str(f) for f in hold), encoding="utf-8")
        count = 0
        for f in use:
            for j in range(a.neg_variants):
                sp = "val" if j >= a.neg_variants - 2 else "train"
                img = make_negative(f, a.size)
                if img is None:
                    continue
                stem = f"neg_{f.stem[:20].replace(' ', '_')}_{j}"
                cv2.imwrite(str(a.out / "images" / sp / f"{stem}.jpg"), img)
                (a.out / "labels" / sp / f"{stem}.txt").write_text("", encoding="utf-8")
                count += 1
        print(f"negatif objek asing: {count} dari {len(use)} foto (ditahan untuk uji: {len(hold)}, lihat ood_holdout.txt)")

    yaml_data = {"path": str(a.out.resolve()), "train": "images/train", "val": "images/val",
                 "names": {i: n for i, n in enumerate(names)}}
    (a.out / "dataset.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    pct = 100 * fallback_count[0] / max(1, fallback_count[1])
    print(f"kelas ({len(names)}): {names}")
    print(f"foto yang gagal dipotong (GrabCut pun gagal, dipakai utuh): {pct:.0f}%")


if __name__ == "__main__":
    main()