"""Zip the code and frozen texts that transformer_gpu.ipynb needs.

python -m model_comparison.pack
"""

import zipfile

from model_comparison.data import OUT, ROOT


def main() -> None:
    files = [OUT / "manifest.json", *OUT.glob("*.parquet")]
    files += [ROOT / "evaluation" / f for f in ("__init__.py", "metrics.py")]
    files += sorted((ROOT / "model_comparison").glob("*.py"))
    target = OUT / "comparison-gpu-v4.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    print(target, f"{target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
