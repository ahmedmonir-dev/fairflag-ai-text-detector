"""Log every scored model to MLflow: settings, data hashes, metrics and score files.

Run after results.py. Models already logged with the same scores are skipped.

    python -m model_comparison.track
    mlflow ui --backend-store-uri sqlite:///data/comparison/mlflow.db
"""

import json
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # must be set before the import

import mlflow  # noqa: E402

from model_comparison.data import OUT, sha256  # noqa: E402
from model_comparison.results import SCORES  # noqa: E402


def main() -> None:
    mlflow.set_tracking_uri(f"sqlite:///{OUT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("model-comparison") is None:
        mlflow.create_experiment("model-comparison", (OUT / "mlflow-artifacts").as_uri())
    mlflow.set_experiment("model-comparison")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    hashes = {f"sha256_{k}": v["sha256"] for k, v in manifest["splits"].items()}
    for m in json.loads((OUT / "results.json").read_text(encoding="utf-8")):
        path = SCORES / f"{m['name']}.npz"
        digest = sha256(path)
        if len(mlflow.search_runs(filter_string=f"tags.scores_sha256 = '{digest}'")):
            print(m["name"], "already logged")
            continue
        with mlflow.start_run(run_name=m["name"]):
            mlflow.set_tags({"scores_sha256": digest, "provisional": manifest["provisional"]})
            mlflow.log_params(hashes | (m.get("settings") or {}))
            mlflow.log_params({"human_cut": m["cuts"][0], "ai_cut": m["cuts"][1]})
            numbers = {k: v for k, v in m["summary"].items() if not isinstance(v, str)}
            for k in ("size_mb", "latency_ms_p50", "latency_ms_p95", "train_seconds"):
                if m.get(k) is not None:
                    numbers[k] = m[k]
            mlflow.log_metrics(numbers)
            mlflow.log_artifact(str(path))
            for model_file in (OUT / "models").glob(f"{m['name']}.joblib"):
                mlflow.log_artifact(str(model_file))
        print(m["name"], "logged")


if __name__ == "__main__":
    main()
