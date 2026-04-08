"""
Assemble marimo-ready artifacts from one or more experiment run directories.

Example manifest:
{
  "train_curves": [
    {"label": "baseline", "path": "out-xsa-1p76b-baseline/artifacts/train_curves.json"},
    {"label": "xsa", "path": "out-xsa-1p76b/artifacts/train_curves.json"}
  ],
  "diag_bias_by_layer": [
    {"label": "baseline", "path": "out-xsa-1p76b-baseline/artifacts/diag_bias_by_layer.json"},
    {"label": "xsa", "path": "out-xsa-1p76b/artifacts/diag_bias_by_layer.json"}
  ],
  "soft_xsa_alpha_sweep": [
    {"alpha": 0.0, "path": "out-alpha-0/artifacts/run_summary.json"},
    {"alpha": 1.0, "path": "out-alpha-1/artifacts/run_summary.json"}
  ],
  "seq_len_sweep": [
    {
      "seq_len": 2048,
      "baseline_path": "out-seq2048-baseline/artifacts/run_summary.json",
      "xsa_path": "out-seq2048-xsa/artifacts/run_summary.json"
    }
  ],
  "layer_selective_sweep": [
    {"mode": "last_third", "path": "out-last-third/artifacts/run_summary.json"}
  ]
}
"""

import argparse
import json
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest_val_loss(curve_payload):
    history = curve_payload.get("history", [])
    if not history:
        return None
    return history[-1].get("val_loss")


def build_train_curves(entries):
    runs = []
    for entry in entries:
        payload = load_json(entry["path"])
        runs.append(
            {
                "label": entry["label"],
                "history": payload.get("history", []),
                "run_info": payload.get("run_info", {}),
                "summary": {
                    "best_val_loss": min(
                        (point["val_loss"] for point in payload.get("history", []) if point.get("val_loss") is not None),
                        default=None,
                    )
                },
            }
        )
    return {"runs": runs}


def build_diag(entries):
    runs = []
    for entry in entries:
        payload = load_json(entry["path"])
        history = payload.get("history", [])
        latest = history[-1] if history else {"summary": {}, "layers": []}
        runs.append(
            {
                "label": entry["label"],
                "summary": latest.get("summary", {}),
                "layers": latest.get("layers", []),
                "history": history,
            }
        )
    return {"runs": runs}


def build_alpha_sweep(entries):
    points = []
    for entry in entries:
        payload = load_json(entry["path"])
        points.append(
            {
                "alpha": entry["alpha"],
                "val_loss": payload.get("best_val_loss"),
                "tokens_per_iter": payload.get("tokens_per_iter"),
            }
        )
    points.sort(key=lambda point: point["alpha"])
    return {"points": points}


def build_seq_len(entries):
    points = []
    for entry in entries:
        baseline = load_json(entry["baseline_path"])
        xsa = load_json(entry["xsa_path"])
        baseline_val = baseline.get("best_val_loss")
        xsa_val = xsa.get("best_val_loss")
        delta = None
        if baseline_val is not None and xsa_val is not None:
            delta = baseline_val - xsa_val
        points.append(
            {
                "seq_len": entry["seq_len"],
                "baseline_val_loss": baseline_val,
                "xsa_val_loss": xsa_val,
                "delta": delta,
            }
        )
    points.sort(key=lambda point: point["seq_len"])
    return {"points": points}


def build_layer_selective(entries):
    points = []
    for entry in entries:
        payload = load_json(entry["path"])
        points.append(
            {
                "mode": entry["mode"],
                "val_loss": payload.get("best_val_loss"),
                "tokens_per_iter": payload.get("tokens_per_iter"),
            }
        )
    return {"points": points}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "train_curves": build_train_curves,
        "diag_bias_by_layer": build_diag,
        "soft_xsa_alpha_sweep": build_alpha_sweep,
        "seq_len_sweep": build_seq_len,
        "layer_selective_sweep": build_layer_selective,
    }
    for name, builder in builders.items():
        if name not in manifest:
            continue
        payload = builder(manifest[name])
        (output_dir / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
