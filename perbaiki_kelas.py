"""Samakan config dan label foto asli dengan kelas yang ada di dataset/ (urutan alfabet).

  python perbaiki_kelas.py                -> tambal src/config.py + tampilkan id label real_data
  python perbaiki_kelas.py --remap 5:4    -> ubah id label di real_data/labels (lama:baru)

Daftar kelas dibaca dari subfolder dataset/ (hasil susun_dataset_pt.py), jadi otomatis
mengikuti kelas yang tersisa. Urutan id = urutan alfabet, sama dengan buat_dataset_v3.py.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def baca_kelas(dataset: Path):
    if not dataset.is_dir():
        raise SystemExit(f"Folder {dataset} tidak ada. Jalankan susun_dataset_pt.py dulu.")
    return sorted(d.name for d in dataset.iterdir()
                  if d.is_dir() and any(f.suffix.lower() in IMG for f in d.iterdir()))


def tambal_config(path: Path, kelas):
    if not path.is_file():
        print(f"[config] TIDAK ADA: {path}")
        return
    s = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in s else "\n"
    baru = "DEFAULT_CLASS_NAMES = [" + nl + "".join(f'    "{k}",{nl}' for k in kelas) + "]"
    s2, n = re.subn(r"DEFAULT_CLASS_NAMES\s*=\s*\[.*?\]", lambda _m: baru, s, count=1, flags=re.S)
    if n == 0:
        print("[config] DEFAULT_CLASS_NAMES tidak ditemukan, tidak diubah.")
    elif s2 == s:
        print(f"[config] sudah {len(kelas)} kelas, tidak ada perubahan.")
    else:
        path.write_bytes(s2.encode("utf-8"))
        print(f"[config] DEFAULT_CLASS_NAMES diubah ke {len(kelas)} kelas.")


def laporan_id(files):
    c = Counter()
    for f in files:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                c[ln.split()[0]] += 1
    return dict(c)


def remap(files, peta):
    ubah = 0
    for f in files:
        baris, dirty = [], False
        for ln in f.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if p and p[0] in peta:
                p[0] = peta[p[0]]
                ln = " ".join(p)
                dirty = True
                ubah += 1
            baris.append(ln)
        if dirty:
            f.write_text("\n".join(baris) + "\n", encoding="utf-8")
    return ubah


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--config", type=Path, default=Path("src/config.py"))
    ap.add_argument("--labels", type=Path, default=Path("real_data/labels"))
    ap.add_argument("--remap", nargs="*", default=[], help="pasangan lama:baru, mis. 5:4")
    a = ap.parse_args()

    kelas = baca_kelas(a.dataset)
    print(f"[kelas] {len(kelas)} kelas dari {a.dataset}:")
    for i, k in enumerate(kelas):
        print(f"   {i} = {k}")
    tambal_config(a.config, kelas)

    files = sorted(a.labels.glob("*.txt")) if a.labels.is_dir() else []
    print(f"\n[label] {len(files)} file di {a.labels}")
    if files:
        print("[label] id sekarang:", laporan_id(files))
        if "Luwak_White_Coffe" in kelas:
            print(f"[label] id yang benar untuk Luwak_White_Coffe = {kelas.index('Luwak_White_Coffe')}")
        if a.remap:
            peta = dict(x.split(":") for x in a.remap)
            n = remap(files, peta)
            print(f"[label] {n} baris diubah dengan peta {peta}")
            print("[label] id sesudah:", laporan_id(files))


if __name__ == "__main__":
    main()
