#!/usr/bin/env python3
"""Pair random and matched candidate rankings using frozen held-out scores."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


PROFILES = ("random", "joint_matched")
METRICS = ("average_precision", "mrr", "precision_at_1", "recall_at_3", "ndcg_at_3")
SEEDS = (42, 43, 44)
RESAMPLE_KEY = 20261129
INTERVAL_KEY = 20261130


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = [c for c in reader.fieldnames if c not in {"u", "v", "label"}]
        rows = {}
        for row in reader:
            pair = int(row["u"]), int(row["v"])
            label = int(row["label"])
            score = np.asarray([float(row[model]) for model in columns])
            if pair in rows or label not in (0, 1) or not np.isfinite(score).all():
                raise ValueError(f"Invalid or duplicate prediction at {path}: {pair}")
            rows[pair] = label, score
    return columns, rows


def read_edges(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(int(r["u"]), int(r["v"])) for r in csv.DictReader(stream)}


def split_prediction_rows(rows, edges):
    positives = {pair for pair, (label, _) in rows.items() if label == 1}
    reverse, absent = set(), set()
    for pair, (label, _) in rows.items():
        reversed_pair = pair[1], pair[0]
        if pair[0] == pair[1] or (pair in edges) != (label == 1):
            raise ValueError(f"Invalid snapshot label for {pair}")
        if label:
            continue
        if reversed_pair in positives and reversed_pair in edges:
            reverse.add(pair)
        elif reversed_pair not in edges:
            absent.add(pair)
        else:
            raise ValueError(f"Unexpected negative type for {pair}")
    expected_reverse = {(v, u) for u, v in positives if (v, u) not in edges}
    if reverse != expected_reverse:
        raise ValueError("Reverse negatives differ from the reversed one-way test positives")
    return positives, reverse, absent


def targets_by_source(pairs):
    targets = defaultdict(list)
    for source, target in sorted(pairs):
        targets[source].append(target)
    return targets


def ranking_metrics(scores, labels, tie_priority):
    """Return one row of five metrics per model, with fixed common tie priority."""
    order = np.lexsort((np.broadcast_to(tie_priority, scores.shape), -scores), axis=1)
    hits = labels[order]
    ranks = np.arange(1, len(labels) + 1)
    count_positive = int(labels.sum())
    k = min(3, len(labels))
    discounts = 1.0 / np.log2(ranks[:k] + 1)
    ideal_dcg = discounts[:min(k, count_positive)].sum()
    return np.column_stack([
        ((hits.cumsum(axis=1) / ranks) * hits).sum(axis=1) / count_positive,
        1 / (hits.argmax(axis=1) + 1),
        hits[:, 0],
        hits[:, :k].sum(axis=1) / count_positive,
        (hits[:, :k] @ discounts) / ideal_dcg,
    ])


def analyze_seed(reference, seed, rounds, bootstrap):
    root = reference / "results" / f"seed{seed}"
    protocol = json.loads((root / "main_train_protocol.json").read_text(encoding="utf-8"))
    if not protocol["evaluation_profiles_share_identical_models_and_thresholds"] or protocol["test_used_for_model_selection"]:
        raise ValueError(f"Seed {seed} does not have frozen comparable test profiles")
    tables = [read_scores(root / profile / "test_predictions.csv") for profile in PROFILES]
    models = tables[0][0]
    if tables[1][0] != models:
        raise ValueError("Prediction columns differ across profiles")
    result_rows = [entry[1] for entry in tables]
    edges = read_edges(root / "prepared" / "edges_directed.csv")
    types = [split_prediction_rows(rows, edges) for rows in result_rows]
    positives, reverse, _ = types[0]
    if types[1][:2] != (positives, reverse):
        raise ValueError("The original profile positives/reverse negatives differ")
    fixed_pairs = positives | reverse
    score_gap = max(float(np.max(np.abs(result_rows[0][p][1] - result_rows[1][p][1]))) for p in fixed_pairs)
    if score_gap > 1e-6:
        raise ValueError(f"Common pair score gap is larger than expected: {score_gap}")
    positive_by_source = targets_by_source(positives)
    reverse_by_source = targets_by_source(reverse)
    pools = [targets_by_source(entry[2]) for entry in types]
    eligible = sorted(positive_by_source.keys() & pools[0].keys() & pools[1].keys())
    if not eligible:
        raise ValueError(f"Seed {seed} has no paired eligible queries")

    arrays = np.zeros((len(eligible), len(PROFILES), len(models), len(METRICS)))
    coverage = []
    detail = []
    for query_index, source in enumerate(eligible):
        pos = positive_by_source[source]
        rev = reverse_by_source.get(source, [])
        absent = [pool[source] for pool in pools]
        size = min(map(len, absent))
        fixed_targets = pos + rev
        targets_union = sorted(set(fixed_targets).union(*absent))
        priority_index = {v: i for i, v in enumerate(targets_union)}
        score_fixed = [result_rows[0][(source, target)][1] for target in fixed_targets]
        labels = np.array([1] * len(pos) + [0] * (len(rev) + size))
        sample_rng = np.random.default_rng([RESAMPLE_KEY, seed, source])
        for _ in range(rounds):
            # Label-independent tie priority is shared between both candidate sets.
            tie_priority = sample_rng.permutation(len(targets_union))
            for p, values in enumerate(absent):
                chosen = values if len(values) == size else sample_rng.choice(values, size=size, replace=False)
                target_list = fixed_targets + list(chosen)
                score = np.asarray(score_fixed + [result_rows[p][(source, target)][1] for target in chosen])
                priorities = tie_priority[[priority_index[target] for target in target_list]]
                arrays[query_index, p] += ranking_metrics(score.T, labels, priorities) / rounds
        coverage.append({
            "seed": seed, "source": source, "positives": len(pos), "shared_reverse_negatives": len(rev),
            "random_absent_pool": len(absent[0]), "matched_absent_pool": len(absent[1]),
            "absent_per_profile": size, "candidates_per_profile": len(labels),
        })
        for model_index, model in enumerate(models):
            for profile_index, profile in enumerate(PROFILES):
                detail.append({
                    "seed": seed, "source": source, "model": model, "profile": profile,
                    **dict(zip(METRICS, arrays[query_index, profile_index, model_index])),
                })

    delta = arrays[:, 1] - arrays[:, 0]
    interval_rng = np.random.default_rng([INTERVAL_KEY, seed])
    draw = interval_rng.integers(0, len(eligible), size=(bootstrap, len(eligible)))
    ci = np.zeros((2, len(models), len(METRICS)))
    # Resample query-level deltas. Avoid pooling the three partially overlapping seeds.
    for model_index in range(len(models)):
        dist = delta[:, model_index, :][draw].mean(axis=1)
        ci[:, model_index] = np.quantile(dist, [0.025, 0.975], axis=0)
    averages = arrays.mean(axis=0)
    summary = []
    for model_index, model in enumerate(models):
        for metric_index, metric in enumerate(METRICS):
            random = averages[0, model_index, metric_index]
            matched = averages[1, model_index, metric_index]
            summary.append({
                "seed": seed, "model": model, "metric": metric, "random": random, "matched": matched,
                "delta_matched_minus_random": matched - random,
                "paired_ci_95_low": ci[0, model_index, metric_index],
                "paired_ci_95_high": ci[1, model_index, metric_index],
                "eligible_sources": len(eligible),
            })
    coverage_summary = {
        "seed": seed,
        "all_positive_sources": len(positive_by_source),
        "eligible_sources": len(eligible),
        "eligible_source_fraction": len(eligible) / len(positive_by_source),
        "all_positives": len(positives),
        "retained_positives": sum(r["positives"] for r in coverage),
        "shared_reverse_negatives": sum(r["shared_reverse_negatives"] for r in coverage),
        "absent_negatives_per_profile": sum(r["absent_per_profile"] for r in coverage),
        "mean_candidates_per_profile": np.mean([r["candidates_per_profile"] for r in coverage]),
        "median_candidates_per_profile": np.median([r["candidates_per_profile"] for r in coverage]),
        "max_abs_score_gap_for_common_pairs": score_gap,
    }
    return summary, coverage, coverage_summary, detail


def aggregate_seeds(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["metric"]].append(row)
    return [{
        "model": model, "metric": metric, "seeds": len(group),
        "random_mean": np.mean([r["random"] for r in group]),
        "matched_mean": np.mean([r["matched"] for r in group]),
        "delta_mean": np.mean([r["delta_matched_minus_random"] for r in group]),
        "delta_sd_across_seeds": np.std([r["delta_matched_minus_random"] for r in group], ddof=1),
    } for (model, metric), group in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    reference = args.reference_dir.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(reference) or (out.exists() and any(out.iterdir())):
        parser.error("--output-dir must be an empty directory outside --reference-dir")
    if args.rounds < 1 or args.bootstrap < 2:
        parser.error("Use at least one subsampling round and two bootstrap draws")

    all_summary, all_coverage, coverages, details = [], [], [], []
    for seed in SEEDS:
        summary, coverage, coverage_summary, detail = analyze_seed(reference, seed, args.rounds, args.bootstrap)
        all_summary.extend(summary)
        all_coverage.extend(coverage)
        coverages.append(coverage_summary)
        details.extend(detail)
        print(f"seed {seed}: {coverage_summary['eligible_sources']} paired source queries", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "aggregate.csv", aggregate_seeds(all_summary))
    write_csv(out / "by_seed.csv", all_summary)
    write_csv(out / "query_coverage.csv", all_coverage)
    write_csv(out / "coverage_summary.csv", coverages)
    write_csv(out / "per_query_scores.csv", details)
    metadata = {
        "task": "Paired short candidate ranking using frozen held-out classification-profile scores",
        "seeds": list(SEEDS),
        "subsampling_rounds": args.rounds,
        "paired_bootstrap_draws": args.bootstrap,
        "sampling": "For each positive source present in both absent pools, keep all test positives and shared reverse negatives. Draw an equal number from both absent pools, capped by the smaller pool, without replacement per round.",
        "ties": "Randomized independent of labels, common priorities for identical pairs in each round",
        "common_scores": "Use random-profile frozen scores for the identical positives and reverse negatives in both candidate lists; require per-pair score agreement across profiles within 1e-6.",
        "metrics": list(METRICS),
        "estimand": "Macro over eligible sources within a seed; simple mean across three seed means",
        "intervals": "Per-seed 95% percentile paired bootstrap over query-level mean differences after subsampling; exploratory, no correction, conditions on candidate pools and split. Sources may overlap across seeds.",
        "limitations": [
            "Uses already-scored held-out pairs. No fitting or model tuning, and hard candidates are label-conditioned.",
            "Restricted to positive sources with at least one absent candidate in both saved pools. Excluded sources are reported.",
            "Candidate lists are much shorter than ratio10/ratio100; metrics are not directly comparable.",
            "Cross-source dependencies can remain in one graph. Query bootstrap is descriptive.",
            "Snapshot reconstruction; no temporal forecasting claim.",
        ],
    }
    (out / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(details):,} per-query score rows to {out}")


if __name__ == "__main__":
    main()

