"""Diagnosis pemotongan sachet dari latar (extract_foreground) per kelas.

  python cek_potong.py                    -> 40 foto acak per kelas dari dataset/
  python cek_potong.py --n 80

Keluaran:
  - tabel persen gagal per kelas
  - cek_potong_out/<Kelas>.jpg : 12 contoh. Kotak MERAH = gagal (foto utuh dipakai),
    kotak HIJAU = berhasil (hasil potongan). Lihat juga yang hijau: potongan harus
    hanya berisi sachet, bukan kerikil/kain di sekelilingnya.
Hanya membaca dataset/, tidak mengubah apa pun selain folder cek_potong_out/.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import buat_dataset_v3 as b3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("cek_potong_out"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    random.seed(a.seed)
    a.out.mkdir(exist_ok=True)

    tot_gagal = tot = 0
    print(f"{'kelas':<20}{'gagal':>8}{'dari':>6}{'persen':>9}")
    for folder in sorted(p for p in a.src.iterdir() if p.is_dir()):
        files = [f for f in folder.iterdir() if f.suffix.lower() in b3.IMG]
        sample = random.sample(files, min(a.n, len(files)))
        gagal, tiles = 0, []
        for f in sample:
            img = cv2.imread(str(f))
            if img is None:
                continue
            before = b3.fallback_count[0]
            crop, _ = b3.extract_foreground(img)
            failed = b3.fallback_count[0] > before
            gagal += failed
            if len(tiles) < 12:
                t = cv2.resize(crop, (200, 200))
                color = (0, 0, 255) if failed else (0, 200, 0)
                cv2.rectangle(t, (0, 0), (199, 199), color, 6)
                tiles.append(t)
        n = len(sample)
        tot_gagal += gagal
        tot += n
        print(f"{folder.name:<20}{gagal:>8}{n:>6}{100 * gagal / max(1, n):>8.0f}%")
        if tiles:
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
            cv2.imwrite(str(a.out / f"{folder.name}.jpg"), np.vstack(rows))
    print(f"{'TOTAL':<20}{tot_gagal:>8}{tot:>6}{100 * tot_gagal / max(1, tot):>8.0f}%")
    print(f"\nMontase tersimpan di: {a.out}\\")


if __name__ == "__main__":
    main()
