"""Langkah 1: unduh dataset kota dari repo penulis paper Geometry of Truth."""

from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets"
OUT = Path(__file__).parent.parent / "data" / "raw"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ["cities", "neg_cities"]:
        content = urlopen(f"{BASE}/{name}.csv", timeout=30).read()
        (OUT / f"{name}.csv").write_bytes(content)
        print(f"{name}.csv: {len(content)} byte")
