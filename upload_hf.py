"""Unggah checkpoint delta.safetensors dan konfig.json (TANPA outer.csv) ke Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "lokal" / "model"
DEFAULT_VARIAN = ["R3_freeze8"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        required=True,
        help="Nama repo Hugging Face, mis. username/indobert-umkm-ablasi",
    )
    ap.add_argument(
        "--varian",
        nargs="+",
        default=DEFAULT_VARIAN,
        help="Daftar varian yang diunggah (default: R3_freeze8)",
    )
    ap.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Daftar fold yang diunggah (default: 1 2 3 4 5)",
    )
    ap.add_argument(
        "--private",
        action="store_true",
        help="Buat repo bersifat privat (jika repo privat, isi HF_TOKEN di Streamlit Secrets).",
    )
    args = ap.parse_args()

    api = HfApi()
    me = api.whoami()["name"]
    print(f"Login sebagai: {me}")

    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    print(f"Repo siap: https://huggingface.co/{args.repo}")

    total = 0
    for varian in args.varian:
        for f in args.folds:
            folder = MODEL_DIR / varian / f"fold_{f}"
            for nama_file in ("delta.safetensors", "konfig.json"):
                path_lokal = folder / nama_file
                if not path_lokal.is_file():
                    raise FileNotFoundError(f"File tidak ditemukan: {path_lokal}")
                path_in_repo = f"{varian}/fold_{f}/{nama_file}"
                print(f"Mengunggah {path_in_repo} ({path_lokal.stat().st_size / 1e6:.1f} MB)...")
                api.upload_file(
                    path_or_fileobj=str(path_lokal),
                    path_in_repo=path_in_repo,
                    repo_id=args.repo,
                    repo_type="model",
                )
                total += 1

    print(f"Selesai! {total} file berhasil diunggah (outer.csv tidak ikut diunggah).")
    print(f'Tambahkan ke Streamlit Secrets:\nHF_REPO_ID = "{args.repo}"')


if __name__ == "__main__":
    main()
