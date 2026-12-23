"""Download the two source datasets.

Stock: Kaggle S&P 500 stock data (Cam Nugent) / public Plotly mirror.
Retail: UCI Online Retail II, dataset id 502.
"""
from pathlib import Path
import argparse
import io
import shutil
import subprocess
import sys
import zipfile

import requests

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
DATASET.mkdir(exist_ok=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def download(url: str, dest: Path):
    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Saved: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


def download_stock(use_kaggle=False):
    dest = DATASET / "all_stocks_5yr.csv"
    if dest.exists():
        print("Stock dataset already exists:", dest)
        return
    if use_kaggle:
        subprocess.run([
            "kaggle", "datasets", "download", "-d", "camnugent/sandp500",
            "-p", str(DATASET), "--unzip"
        ], check=True)
        return
    mirrors = [
        "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv",
        "https://github.com/plotly/datasets/raw/refs/heads/master/all_stocks_5yr.csv",
    ]
    last = None
    for url in mirrors:
        try:
            download(url, dest)
            return
        except Exception as e:
            last = e
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"Không tải được stock dataset: {last}. Hãy dùng --kaggle sau khi cấu hình Kaggle API.")


def download_retail():
    dest = DATASET / "online_retail_II.xlsx"
    if dest.exists():
        print("Retail dataset already exists:", dest)
        return
    direct_urls = [
        "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        "https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip",
    ]
    zpath = DATASET / "online_retail_II.zip"
    last = None
    for url in direct_urls:
        try:
            download(url, zpath)
            break
        except Exception as e:
            last = e
            if zpath.exists():
                zpath.unlink()
    if not zpath.exists():
        raise RuntimeError(f"Không tải được Online Retail II: {last}")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(DATASET)
    zpath.unlink(missing_ok=True)
    for p in DATASET.glob("*.xlsx"):
        if "retail" in p.name.lower() and p != dest:
            shutil.move(str(p), str(dest))
            break
    if not dest.exists():
        raise FileNotFoundError("Đã giải nén nhưng không tìm thấy online_retail_II.xlsx")
    print("Saved:", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", action="store_true", help="Dùng Kaggle CLI cho S&P500 dataset")
    args = ap.parse_args()
    download_stock(use_kaggle=args.kaggle)
    download_retail()
    print("\nHoàn tất. Hai file nằm trong dataset/.")


if __name__ == "__main__":
    main()
