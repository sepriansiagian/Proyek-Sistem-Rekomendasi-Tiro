"""Hapus output eksperimen lama agar eksperimen baru dimulai dari bersih.

    python scripts/clean_outputs.py --dry-run   # lihat apa yang akan dihapus
    python scripts/clean_outputs.py             # hapus sungguhan

PERINGATAN: Tidak menghapus outputs/w6/ karena dipakai untuk reproduksi baseline.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Folder yang aman untuk dibersihkan
CLEANABLE = [
    ROOT / "outputs" / "cp3",
    ROOT / "outputs" / "protocol",
    ROOT / "experiments" / "runs",
]

# Folder yang tidak boleh dihapus
PROTECTED = [
    ROOT / "outputs" / "w6",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="Tampilkan apa yang akan dihapus tanpa benar-benar menghapus")
    args = parser.parse_args()

    targets = [p for p in CLEANABLE if p.exists()]

    if not targets:
        print("Tidak ada folder output yang perlu dibersihkan.")
        return

    print(f"{'[DRY RUN] ' if args.dry_run else ''}Folder yang akan dibersihkan:\n")
    for path in targets:
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        print(f"  {path.relative_to(ROOT)}  ({size / 1_048_576:.1f} MB)")

    print(f"\nFolder yang dilindungi (tidak akan dihapus):")
    for path in PROTECTED:
        print(f"  {path.relative_to(ROOT)}")

    if args.dry_run:
        print("\nDry run selesai. Jalankan tanpa --dry-run untuk menghapus.")
        return

    confirm = input("\nLanjutkan penghapusan? [y/N] ").strip().lower()
    if confirm != "y":
        print("Dibatalkan.")
        sys.exit(0)

    for path in targets:
        shutil.rmtree(path)
        print(f"  Dihapus: {path.relative_to(ROOT)}")

    print("\nSelesai.")


if __name__ == "__main__":
    main()
