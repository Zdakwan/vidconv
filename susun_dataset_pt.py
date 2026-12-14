"""Susun dataset/ (satu folder per merek) dari dataset_real/ (folder per PT)."""
import argparse
import re
import shutil
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ATURAN = [
    ("luwak white", "Luwak_White_Coffe"),
    ("luwak", "Kopi_Luwak"),
    ("energen", "Energen"),
    ("tora", "Torabika"),
    ("good day", "Good_Day"),
    ("kapal api", "Kapal_Api"),
    ("indocafe", "Indocafe"),
    ("maxtea", "Maxtea"),
]

DIBUANG = ["Kopi_Gadjah", "Nutrisari"]


def norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", s.lower()).strip()


def kelas_dari(nama_folder: str):
    n = norm(nama_folder)
    for kunci, kelas in ATURAN:
        if kunci in n:
            return kelas
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_real")
    ap.add_argument("--dst", default="dataset")
    ap.add_argument("--bersih", action="store_true", help="hapus dst lama dulu")
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    if not src.is_dir():
        raise SystemExit(f"Folder sumber tidak ada: {src}")
    if a.bersih and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    hitung, dilewati = {}, []
    for folder in sorted({p.parent for p in src.rglob("*") if p.suffix.lower() in EXT}):
        kelas = kelas_dari(folder.name)
        if kelas is None:
            dilewati.append(str(folder.relative_to(src)))
            continue
        out = dst / kelas
        out.mkdir(exist_ok=True)
        awalan = re.sub(r"\W+", "_", norm(folder.name))[:30]
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in EXT:
                nama_baru = f.name if f.name.startswith(f"{awalan}_") else f"{awalan}__{f.name}"
                shutil.copy2(f, out / nama_baru)
                hitung[kelas] = hitung.get(kelas, 0) + 1

    print("\n== Jumlah foto per kelas ==")
    for k, v in sorted(hitung.items()):
        print(f"{k:20s} {v}")
    print(f"\nTotal kelas: {len(hitung)}  ->  {sorted(hitung)}")
    if dilewati:
        print("\nFolder DILEWATI (tidak cocok aturan):")
        for d in dilewati:
            print("  -", d)
    print("\nKelas lama dibuang:", ", ".join(DIBUANG))


if __name__ == "__main__":
    main()
