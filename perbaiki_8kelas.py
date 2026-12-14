"""Perbaiki proyek untuk 8 kelas (urutan alfabet).

  python perbaiki_8kelas.py                 -> tambal src/config.py + tampilkan id label real_data
  python perbaiki_8kelas.py --remap 6:5     -> ubah id label di real_data/labels (lama:baru, boleh banyak)

Urutan id baru: 0 Energen, 1 Good_Day, 2 Indocafe, 3 Kapal_Api,
4 Kopi_Luwak, 5 Luwak_White_Coffe, 6 Maxtea, 7 Torabika
"""
import argparse
import re
from collections import Counter
from pathlib import Path

KELAS = ["Energen", "Good_Day", "Indocafe", "Kapal_Api",
         "Kopi_Luwak", "Luwak_White_Coffe", "Maxtea", "Torabika"]


def tambal_config(path: Path):
    if not path.is_file():
        print(f"[config] TIDAK ADA: {path}")
        return
    s = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in s else "\n"
    baru = "DEFAULT_CLASS_NAMES = [" + nl + "".join(f'    "{k}",{nl}' for k in KELAS) + "]"
    s2, n = re.subn(r"DEFAULT_CLASS_NAMES\s*=\s*\[.*?\]", lambda _m: baru, s, count=1, flags=re.S)
    if n == 0:
        print("[config] DEFAULT_CLASS_NAMES tidak ditemukan, tidak diubah.")
    elif s2 == s:
        print("[config] sudah 8 kelas, tidak ada perubahan.")
    else:
        path.write_bytes(s2.encode("utf-8"))
        print(f"[config] DEFAULT_CLASS_NAMES diubah ke {len(KELAS)} kelas.")


def baca_label(folder: Path):
    return sorted(folder.glob("*.txt")) if folder.is_dir() else []


def laporan_id(files):
    c = Counter()
    for f in files:
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                c[ln.split()[0]] += 1
    return c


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
    ap.add_argument("--config", type=Path, default=Path("src/config.py"))
    ap.add_argument("--labels", type=Path, default=Path("real_data/labels"))
    ap.add_argument("--remap", nargs="*", default=[], help="pasangan lama:baru, mis. 6:5")
    a = ap.parse_args()

    tambal_config(a.config)

    files = baca_label(a.labels)
    print(f"\n[label] {len(files)} file di {a.labels}")
    if files:
        print("[label] id sekarang:", dict(laporan_id(files)))
        if a.remap:
            peta = dict(x.split(":") for x in a.remap)
            n = remap(files, peta)
            print(f"[label] {n} baris diubah dengan peta {peta}")
            print("[label] id sesudah:", dict(laporan_id(files)))
        else:
            print("[label] id baru yang benar untuk Luwak_White_Coffe = 5 "
                  "(kalau di atas terbaca 6, jalankan lagi dengan --remap 6:5)")
    for i, k in enumerate(KELAS):
        print(f"   {i} = {k}")


if __name__ == "__main__":
    main()
