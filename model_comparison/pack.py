"""Zip the code and frozen texts that transformer_gpu.ipynb needs.

python -m model_comparison.pack
"""

import zipfile

from model_comparison.data import OUT, ROOT


def main() -> None:
    files = [ROOT / "preprocess_utils.py", OUT / "manifest.json", *OUT.glob("*.parquet")]
    files += sorted((ROOT / "model_comparison").glob("*.py"))
    target = OUT / "comparison-gpu.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    print(target, f"{target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
