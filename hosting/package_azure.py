"""Pack what the public server needs into azure.zip, for Azure App Service. No Git or Docker needed.

  python hosting/package_azure.py

Python writes the ZIP because Compress-Archive in Windows PowerShell 5 can store Windows path
separators, which Linux does not read as folders. Steps: docs/azure.md.
"""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "v3-int8"  # keep in step with the Dockerfile
OUT = ROOT / "azure.zip"
FILES = [
    "api_server.py",
    "inference_svm.py",
    "model_bundle.py",
    "combined_bundle.py",
    "preprocess_utils.py",
    "data_pipeline/__init__.py",
    "data_pipeline/text.py",
    "static/index.html",
]


def main() -> None:
    model = ROOT / "artifacts" / "models" / VERSION
    card = json.loads((model / "model_card.json").read_text(encoding="utf-8"))
    weights = model / card["weights_file"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != card["weights_sha256"]:
        raise SystemExit(f"{weights} is not the file described in model_card.json.")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(ROOT / name, name)
        for path in sorted(model.iterdir()):
            z.write(path, path.relative_to(ROOT).as_posix())
        # Azure installs the requirements.txt at the root of the ZIP.
        z.write(ROOT / "requirements-serve.txt", "requirements.txt")
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
