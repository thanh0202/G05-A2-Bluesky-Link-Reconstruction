"""Chạy thử bằng python main.py. Xem các lệnh khác bằng python main.py --help."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "check": ("evaluation/check_results.py",),
    "demo": ("tools/demo_offline.py",),
    "test": ("-m", "unittest", "discover", "-s", "evaluation", "-p", "test_pipeline.py", "-v"),
    "train": ("pipeline/run_training.py",),
    "benchmark": ("pipeline/run_benchmarks.py",),
    "top-k": ("models/run_xgb_gae.py", "--ranking"),
    "prepare": ("ranking/prepare_hard_ranking.py",),
    "hard-ranking": ("ranking/run_hard_ranking.py",),
    "report": ("tools/build_report.py",),
}


def run(command, options):
    # Mỗi bước dùng cùng trình thông dịch, cùng thư mục gốc và tiến trình riêng.
    # Gói đầy đủ tự dùng dữ liệu tại chỗ. Bản chỉ có mã nguồn nhận đường dẫn từ môi trường.
    data_root = ROOT if (ROOT / "INPUT_MANIFEST.json").is_file() else Path(os.environ.get("A2_PROJECT_ROOT", ROOT)).resolve()
    if command in {"check", "demo", "benchmark", "top-k", "prepare", "hard-ranking", "report"} and not (data_root / "INPUT_MANIFEST.json").is_file():
        print("Thiếu dữ liệu. Dùng gói A2_Bluesky đầy đủ hoặc đặt A2_PROJECT_ROOT tới thư mục có INPUT_MANIFEST.json.", file=sys.stderr)
        return 2
    env = dict(os.environ, A2_PROJECT_ROOT=str(data_root), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    args = [sys.executable, "-B", "-X", "utf8", "-u", *COMMANDS[command], *options]
    print(f"\n[{command}] {COMMANDS[command][0]}", flush=True)
    return subprocess.run(args, cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Mặc định kiểm tra dữ liệu và trình diễn trên điểm đã lưu. "
        "Các đường dẫn tương đối được tính từ thư mục chứa main.py. "
        "Xem ví dụ trong README.md."))
    parser.add_argument("command", nargs="?", choices=("quick", *COMMANDS), default="quick")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "quick":
        if args.options:
            parser.error("Dùng python main.py demo để truyền tuỳ chọn demo.")
        return run("check", []) or run("demo", [])
    if args.command == "report":
        if args.options in (["--help"], ["-h"]):
            print("python main.py report [ten_tep_moi.pdf]")
            return 0
        if len(args.options) > 1 or (args.options and Path(args.options[0]).suffix.lower() != ".pdf"):
            parser.error("Hãy nhập một tên tệp PDF mới.")
    return run(args.command, args.options)


if __name__ == "__main__":
    raise SystemExit(main())
