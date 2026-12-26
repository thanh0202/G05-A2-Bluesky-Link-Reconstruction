#!/usr/bin/env python3
"""Xếp lại các ứng viên test đã có điểm, dùng Python standard library."""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    target: int
    label: int
    scores: tuple[float, ...]


def nonnegative_int(value):
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Cần nhập số nguyên.") from exc
    if count < 0:
        raise argparse.ArgumentTypeError("Cần nhập số nguyên không âm.")
    return count


def positive_int(value):
    count = nonnegative_int(value)
    if count == 0:
        raise argparse.ArgumentTypeError("Cần nhập số nguyên dương.")
    return count


def prediction_path(results_dir, seed, profile):
    for results_root in (results_dir / "results", results_dir):
        path = results_root / f"seed{seed}" / profile / "test_predictions.csv"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Thiếu seed{seed}/{profile}/test_predictions.csv dưới {results_dir}."
    )


def read_candidates(path, models=None):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"u", "v", "label"}
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("CSV cần có cột u, v, label và tên cột duy nhất.")
        available_models = [field for field in fields if field not in required]
        if models is None:
            return available_models

        unknown = [name for name in models if name not in available_models]
        if unknown:
            raise ValueError(
                f"Không tìm thấy mô hình {', '.join(unknown)}. Dùng --list-models để xem."
            )

        by_source = defaultdict(list)
        seen = set()
        for row in reader:
            source, target = int(row["u"]), int(row["v"])
            label = int(row["label"])
            scores = tuple(float(row[name]) for name in models)
            pair = (source, target)
            if source < 0 or target < 0 or source == target or pair in seen:
                raise ValueError(f"Cặp {pair} sai hoặc trùng tại dòng {reader.line_num}.")
            if label not in (0, 1) or not all(math.isfinite(x) for x in scores):
                raise ValueError(f"Nhãn hoặc điểm sai tại dòng {reader.line_num}.")
            by_source[source].append(Candidate(target, label, scores))
            seen.add(pair)
        return by_source


def default_source(by_source, top_k):
    # Hai dương giúp minh hoạ recall. Chọn ID nhỏ nhất để demo lặp lại được.
    eligible = [
        source for source, rows in by_source.items()
        if sum(row.label for row in rows) >= 2
    ]
    if not eligible:
        raise ValueError("Không có nguồn chứa ít nhất hai mẫu dương. Hãy dùng --source.")
    enough_rows = [source for source in eligible if len(by_source[source]) >= top_k]
    return min(enough_rows or eligible)


def show_ranking(candidates, model, score_index, top_k):
    # sorted() ổn định. Cặp đồng điểm giữ thứ tự trong CSV.
    ranked = sorted(candidates, key=lambda row: -row.scores[score_index])
    top = ranked[:top_k]
    positives = sum(row.label for row in ranked)
    hits = sum(row.label for row in top)
    print()
    print(model)
    print(f"{'Hạng':>5}  {'ID đích':>8}  {'Điểm lưu sẵn':>15}  {'Nhãn test':>9}")
    for rank, row in enumerate(top, 1):
        print(f"{rank:5d}  {row.target:8d}  {row.scores[score_index]:15.8f}  {row.label:9d}")
    print(f"Precision@{top_k} = {hits}/{len(top)} = {hits / len(top):.4f}")
    if positives:
        print(f"Recall@{top_k} = {hits}/{positives} = {hits / positives:.4f}")
    else:
        print(f"Recall@{top_k} không xác định vì nguồn này không có dương trong tập mẫu.")


def read_all_scores(path, args, models=None):
    """Ghép điểm theo đúng cặp có hướng, kiểm tra nhãn và giữ thứ tự phá hòa gốc."""
    files = [path]
    root = Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
    if args.results_dir.resolve() == (root / "results_reference").resolve():
        for folder in ("svd", "top_k"):
            files.append(root / "results_final" / folder / f"seed{args.seed}_{args.profile}_scores.csv")
    lookup = {}
    for file in files:
        for name in read_candidates(file):
            if name in lookup:
                raise ValueError(f"Trùng tên mô hình {name}")
            lookup[name] = file
    if models is None:
        return list(lookup)
    if not set(models).issubset(lookup):
        raise ValueError("Không có mô hình này. Dùng --list-models để xem các lựa chọn.")
    # Nhãn và thứ tự luôn lấy từ cùng tập ứng viên gốc, kể cả khi so hai mô hình mới.
    original = read_candidates(path, ())
    truth = {(u, c.target): c.label for u, batch in original.items() for c in batch}
    scores = []
    for model in models:
        data = read_candidates(lookup[model], [model])
        if {(u, c.target): c.label for u, batch in data.items() for c in batch} != truth:
            raise ValueError(f"Tập cặp hoặc nhãn khác nhau ở {model}")
        scores.append({(u, c.target): c.scores[0] for u, batch in data.items() for c in batch})
    return {u: [Candidate(c.target, c.label, tuple(m[u, c.target] for m in scores))
                for c in batch] for u, batch in original.items()}


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Demo ngoại tuyến trên các cặp đã chấm trong test phân loại. "
            "Mỗi nguồn có một danh sách ứng viên lấy từ tập mẫu này."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve() / "results_reference",
        help="Thư mục results_reference hoặc results có seed42, seed43, seed44.",
    )
    parser.add_argument("--seed", type=nonnegative_int, default=42, help="Seed, mặc định 42.")
    parser.add_argument(
        "--profile",
        choices=("joint_matched", "random"),
        default="joint_matched",
        help="Bộ mẫu test. Mặc định dùng âm ghép và âm đảo chiều.",
    )
    parser.add_argument("--source", type=nonnegative_int, help="ID nguồn từ cột u.")
    parser.add_argument("--top-k", type=positive_int, default=10, help="Số đích cần xem.")
    parser.add_argument("--model", default="SVD_Fusion_RF", help="Mô hình cần xem.")
    parser.add_argument("--baseline", default="Structural_LR", help="Mô hình đối chiếu.")
    parser.add_argument("--list-models", action="store_true", help="In các tên cột điểm.")
    args = parser.parse_args()

    try:
        path = prediction_path(args.results_dir, args.seed, args.profile)
        if args.list_models:
            print("\n".join(read_all_scores(path, args)))
            return
        if args.model == args.baseline:
            raise ValueError("Hãy chọn hai mô hình khác nhau.")
        models = (args.model, args.baseline)
        by_source = read_all_scores(path, args, models)
        source = args.source
        if source is None:
            source = default_source(by_source, args.top_k)
        if source not in by_source:
            raise ValueError(f"Không có cặp test nào có ID nguồn {source}.")
        candidates = by_source[source]
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"Lỗi demo: {exc}\n")

    print(f"Seed {args.seed} · {args.profile} · ID nguồn {source}")
    print(f"Tệp điểm: {path}")
    print(
        f"Ứng viên trong test phân loại: {len(candidates)}, "
        f"dương đã quan sát: {sum(row.label for row in candidates)}."
    )
    if args.source is None:
        print("Chọn nguồn tự động theo ID nhỏ nhất có ít nhất hai dương, ưu tiên đủ K ứng viên.")
    print("Nhãn 1 là có cạnh trong snapshot. Nhãn 0 là chiều chưa quan sát.")
    print("Demo xếp bằng điểm đã lưu. Nhãn chỉ dùng để chọn ví dụ mặc định và tính kết quả.")
    for score_index, model in enumerate(models):
        show_ranking(candidates, model, score_index, args.top_k)
    print()
    print("Các chỉ số trên áp dụng cho tập ứng viên test này của một tài khoản.")


if __name__ == "__main__":
    main()

