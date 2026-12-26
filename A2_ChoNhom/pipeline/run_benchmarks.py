
"""Kiểm tra thời gian, huấn luyện SVD và so sánh danh sách ứng viên."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import os
from pathlib import Path


def verify_inputs(root):
    with (root / "INPUT_MANIFEST.json").open(encoding="utf-8-sig") as stream:
        inputs = json.load(stream)["files"]
    for item in inputs:
        path = root / item["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != item["bytes"] or digest != item["sha256"]:
            raise ValueError(f"Input mismatch: {item['path']}")
    return len(inputs)


def main():
    root = Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    protected = ("code", "data", "text_assets", "results_reference", "results_final", "logs", "scripts", "tools")
    if any(out.is_relative_to(root / name) or (root / name).is_relative_to(out) for name in protected):
        parser.error("--out must be separate from project sources and existing results")
    if any(out.is_relative_to(Path(__file__).resolve().parents[1] / name) for name in
           ('data_preparation', 'models', 'ranking', 'evaluation', 'pipeline', 'tools')):
        parser.error("Choose an output directory outside source folders")
    if out.exists() and any(out.iterdir()):
        parser.error("--out must be new or empty")

    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir()
    status = {"completed": False, "verified_input_files": 0, "completed_steps": []}

    def checkpoint():
        (out / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    steps = [
        ("01_temporal_scope", "data_preparation/audit_temporal_scope.py", ["--out", str(out / "temporal_scope.json")]),
        ("02_directed_svd", "models/run_directed_svd.py", ["--out", str(out / "svd")]),
        ("03_paired_ranking", "ranking/paired_candidate_ranking.py",
         ["--reference-dir", str(root / "results_reference"), "--output-dir", str(out / "paired_ranking")]),
    ]
    try:
        status["verified_input_files"] = verify_inputs(root)
        checkpoint()
        for name, filename, options in steps:
            print(name, flush=True)
            with (logs / (name + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", "-u", str(Path(__file__).resolve().parents[1] / filename), *options],
                    cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
            status["completed_steps"].append(name)
            checkpoint()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        status["error"] = str(error)
        checkpoint()
        raise
    status.update({"completed": True, "seconds": round(time.perf_counter() - start, 2)})
    checkpoint()
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

