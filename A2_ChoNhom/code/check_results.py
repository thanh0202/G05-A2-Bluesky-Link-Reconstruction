"""Kiểm tra kết quả thí nghiệm và phân tích theo nguồn. Chỉ dùng thư viện chuẩn Python."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
REF = ROOT / "results_reference/results"
FINAL = ROOT / "results_final"
HARD = FINAL / "hard_ranking"
SEEDS = (42, 43, 44)
RANK = ("mrr", "precision_at_10", "recall_at_10", "ndcg_at_10",
        "precision_at_20", "recall_at_20", "ndcg_at_20")
CLASS = ("average_precision", "roc_auc", "f1", "precision", "recall")
MODELS = ("Structural_LR", "SVD_Fusion_RF")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def check(condition, message):
    if not condition:
        raise ValueError(str(message))


def equal(actual, expected, label):
    check(math.isclose(float(actual), float(expected), abs_tol=1e-9, rel_tol=1e-9),
          (label, actual, expected))


def summary(folder, name, detail, model, sd, keys):
    # Trung bình trên ba seed và độ lệch chuẩn mẫu (mẫu số n - 1).
    values = defaultdict(dict)
    for row in read(folder / detail):
        k = row["profile"], row[model]
        seed = int(row["seed"])
        check(seed not in values[k], ("duplicate", k, seed))
        values[k][seed] = row
    count = 0
    for row in read(folder / name):
        k = row["profile"], row[model]
        series = values.pop(k)
        check(sorted(series) == list(SEEDS), k)
        for metric in keys:
            x = [float(r[metric]) for r in series.values()]
            equal(mean(x), row[metric + "_mean"], (k, metric))
            equal(stdev(x), row[metric + sd], (k, metric, "sd"))
            count += 2
    check(not values and count, (name, list(values)))
    return count


def splits(seed):
    # Một dyad được nhận diện bằng cặp ID đã sắp xếp. Giữ nguyên u → v để kiểm tra nhãn.
    path = REF / f"seed{seed}"
    edges = {(r["u"], r["v"]) for r in read(path / "prepared/edges_directed.csv")}
    check(len(edges) == 28509, seed)
    blocks = []
    for file in ("prepared/context_edges.csv", "train_pairs.csv", "validation_pairs.csv",
                 "random/test_pairs.csv", "joint_matched/test_pairs.csv"):
        dyads, positives, pairs = set(), set(), set()
        for r in read(path / file):
            pair = r["u"], r["v"]
            check(pair not in pairs and pair[0] != pair[1], (seed, file, pair))
            pairs.add(pair)
            check(int(r.get("label", 1)) == int(pair in edges), (file, pair))
            if pair in edges:
                positives.add(pair)
            dyads.add(tuple(sorted(pair)))
        blocks.append((dyads, positives))
    # Hai bộ test được phép có phần giao và phải có cùng tập dương.
    check(blocks[3][1] == blocks[4][1], "positive test sets differ")
    for a, b in combinations(range(5), 2):
        if (a, b) != (3, 4):
            check(blocks[a][0].isdisjoint(blocks[b][0]), ("dyad overlap", seed, a, b))
    check(set.union(*(x[1] for x in blocks)) == edges, ("missing edge", seed))


def hard_ranking():
    # Ghép theo seed, tỷ lệ và nguồn. Mỗi nguồn chỉ có một phiếu trong mỗi seed.
    metrics, groups = defaultdict(list), defaultdict(list)
    for s in SEEDS:
        splits(s)
        sample = {(r["profile"], r["source"]): r for r in read(HARD / f"seed{s}_sampling.csv")}
        recorded = {(r["mode"], r["profile"], r["model"]): r
                    for r in read(HARD / f"seed{s}_metrics.csv")}
        replay = list(read(HARD / f"seed{s}_replay.csv"))
        check(len(replay) == 20, "CK4 replay")
        for r in replay:
            equal(r["max_abs_metric_difference"], 0, r["model"])
        for mode in ("random", "matched"):
            batches = defaultdict(dict)
            for r in read(HARD / f"seed{s}_{mode}_queries.csv"):
                p, m, u = r["profile"], r["model"], r["query_id"]
                z = sample[p, u]
                check(int(r["seed"]) == s and r["mode"] == mode and u not in batches[p, m], (s, p, m, u))
                check(r["n_positive"] == z["positive"] and r["n_candidates"] == z["candidates"], (p, u))
                vals = tuple(float(r[k]) for k in RANK)
                check(all(0 <= x <= 1 + 1e-12 for x in vals), (s, p, m, u))
                batches[p, m][u] = vals
                if mode == "matched" and m in MODELS:
                    n = int(z["positive"])
                    match = "strict" if int(z["relaxed"]) == 0 else "relaxed"
                    size = "1" if n == 1 else "2-4" if n <= 4 else "5+"
                    for g in (match, "all"):
                        for band in (size, "all"):
                            groups[s, p, g, band, m].append((n, vals[1]))
            check(len(batches) == 26, mode)
            for (p, m), batch in batches.items():
                check(set(batch) == {u for prof, u in sample if prof == p}, (s, p, m))
                ref = recorded.pop((mode, p, m))
                for key, col in zip(RANK, zip(*batch.values())):
                    value = mean(col)
                    equal(value, ref[key], (s, p, m, key))
                    metrics[p, m, key, mode].append(value)
        check(not recorded, "unused metrics")
    rows = list(read(HARD / "comparison.csv"))
    check(len(rows) == len({(r["profile"], r["model"]) for r in rows}) == 26, "CK5")
    for r in rows:
        for key in RANK:
            k = r["profile"], r["model"], key
            a, b = (metrics[k + (mode,)] for mode in ("random", "matched"))
            for mode, values in (("random", a), ("matched", b), ("delta", [y-x for x, y in zip(a, b)])):
                field = key + "_" + mode
                equal(mean(values), r[field], (k, field))
                equal(stdev(values), r[field + "_sd"], (k, field, "sd"))
    result = []
    for (s, p, g, band, m), data in sorted(groups.items()):
        result.append(dict(seed=s, profile=p, matching_group=g, positives=band, model=m,
                           queries=len(data), single_share=mean(int(n == 1) for n, _ in data),
                           precision_at_10=mean(v for _, v in data)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Xuất CSV phân nhóm vào file mới.")
    parser.add_argument("--results-only", action="store_true",
                        help="Kiểm tra bảng kết quả và từng seed, bỏ qua 7 đầu vào nội bộ.")
    args = parser.parse_args()
    if args.results_only:
        print("Chỉ kiểm tra kết quả đã lưu. Chưa kiểm tra 7 tệp đầu vào nội bộ.")
    else:
        manifest = json.loads((ROOT / "INPUT_MANIFEST.json").read_text(encoding="utf-8-sig"))["files"]
        check(len(manifest) == 7, "manifest")
        for item in manifest:
            with (ROOT / item["path"]).open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"], item["path"])
        print("OK  7 tệp đầu vào khớp SHA-256.")
    for folder in [ROOT/"results_reference", FINAL, FINAL/"svd", FINAL/"top_k", HARD]:
        check(json.loads((folder/"run_status.json").read_text(encoding="utf-8-sig"))["completed"], folder)
    count = summary(REF, "metrics_summary.csv", "metrics_all_seeds.csv", "model", "_std", CLASS)
    for key in ("svd", "top_k"):
        count += summary(FINAL/key, "classification_summary.csv", "per_seed_metrics.csv",
                         "method", "_sd", CLASS + ("fpr",))
    for folder, detail in ((REF, "ranking_all_seeds.csv"), (FINAL/"top_k", "ranking_per_seed.csv")):
        count += summary(folder, "ranking_summary.csv", detail, "model", "_std", RANK)
    print(f"OK  {count} giá trị trung bình và độ lệch chuẩn từ các kết quả theo seed.")
    data = hard_ranking()
    print("OK  Nhãn, chia dyad, đối chiếu CK4, 26 dòng CK5 và các chỉ số từ từng truy vấn.")
    if args.export:
        with args.export.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    else:
        saved = list(read(HARD / "matching_groups.csv"))
        check(len(data) == len(saved), "matching_groups.csv")
        for a, b in zip(data, saved):
            for k in a:
                if isinstance(a[k], float):
                    equal(a[k], b[k], k)
                else:
                    check(str(a[k]) == b[k], k)
        print("OK  Phân nhóm ghép âm và số cạnh dương khớp báo cáo.")


if __name__ == "__main__":
    main()

