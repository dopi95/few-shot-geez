"""
download_data.py
----------------
Downloads and organizes the Omniglot dataset from the official GitHub repository.

Omniglot has two splits:
  - images_background : 30 alphabets  → used for META-TRAINING
  - images_evaluation : 20 alphabets  → used for META-TESTING
                        (Ge'ez script lives here if present, otherwise we
                         treat the entire evaluation split as the cross-domain
                         target domain)

Directory layout after running this script:
  data/
    omniglot/
      images_background/   ← meta-train alphabets
        Alphabet_of_the_Magi/
          character01/ 0709_01.png ...
          ...
      images_evaluation/   ← meta-test alphabets  (includes Ge'ez-like scripts)
        Angelic/
          ...
        Ge_ez/             ← target domain (if present in the repo)
          ...
"""

import os
import zipfile
import urllib.request
from pathlib import Path

# ── URLs for the two Omniglot zip files on GitHub ──────────────────────────
BASE_URL = "https://github.com/brendenlake/omniglot/raw/master/python/"
FILES = [
    "images_background.zip",
    "images_evaluation.zip",
]

DATA_ROOT = Path(__file__).parent  # → Training-1/data/
OMNIGLOT_DIR = DATA_ROOT / "omniglot"


def download_file(url: str, dest: Path) -> None:
    """Download a single file with a simple progress indicator."""
    print(f"  Downloading {dest.name} ...", end=" ", flush=True)
    urllib.request.urlretrieve(url, dest)
    print("done.")


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a zip archive."""
    print(f"  Extracting {zip_path.name} ...", end=" ", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print("done.")


def download_omniglot() -> None:
    OMNIGLOT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        split_name = filename.replace(".zip", "")
        split_dir = OMNIGLOT_DIR / split_name

        if split_dir.exists():
            print(f"  [{split_name}] already exists — skipping download.")
            continue

        url = BASE_URL + filename
        zip_dest = OMNIGLOT_DIR / filename

        download_file(url, zip_dest)
        extract_zip(zip_dest, OMNIGLOT_DIR)

        # Remove zip to save space
        zip_dest.unlink()

    print("\nOmniglot dataset ready.")
    _print_summary()


def _print_summary() -> None:
    """Print a quick summary of what was downloaded."""
    for split in ["images_background", "images_evaluation"]:
        split_dir = OMNIGLOT_DIR / split
        if not split_dir.exists():
            continue
        alphabets = sorted(split_dir.iterdir())
        total_chars = sum(1 for a in alphabets for _ in a.iterdir() if a.is_dir())
        print(f"  {split}: {len(alphabets)} alphabets, {total_chars} character classes")

    # Check specifically for Ge'ez
    geez_candidates = []
    for split in ["images_background", "images_evaluation"]:
        split_dir = OMNIGLOT_DIR / split
        if not split_dir.exists():
            continue
        for alpha in split_dir.iterdir():
            if "ge" in alpha.name.lower() or "geez" in alpha.name.lower().replace("_", ""):
                geez_candidates.append(alpha)

    if geez_candidates:
        print(f"\n  Ge'ez / related scripts found:")
        for p in geez_candidates:
            chars = list(p.iterdir())
            print(f"    {p}  ({len(chars)} characters)")
    else:
        print(
            "\n  Note: No explicit 'Ge_ez' folder found in the downloaded data.\n"
            "  The evaluation split will be used as the cross-domain target domain.\n"
            "  This is the standard cross-domain Omniglot benchmark setup."
        )


if __name__ == "__main__":
    print("=" * 60)
    print("Omniglot Dataset Downloader")
    print("=" * 60)
    download_omniglot()
