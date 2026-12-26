"""Xếp hạng theo tài khoản nguồn trên các danh sách ứng viên của bản cuối kỳ."""
import hashlib
import json
import statistics

import numpy as np

METRICS = ("mrr", "precision_at_10", "recall_at_10", "ndcg_at_10",
           "precision_at_20", "recall_at_20", "ndcg_at_20")


def prepare_ranking(ref, pipeline, folder, n, seed, context, train, validation, reserved):
    prepared = folder / "prepared"
    observed = ref.read_pairs(prepared / "edges_directed.csv")
    positives = {k: ref.read_pairs(prepared / f"{k}_positive.csv")
                 for k in ("train", "validation", "test")}
    candidates, metadata = pipeline.build_ranking_candidates(
        n, observed, context, positives, seed,
        forbidden_pairs=np.vstack((train[:, :2], validation[:, :2])))
    saved = json.loads((folder / "ranking_sampling.json").read_text(encoding="utf-8-sig"))
    if metadata != saved:
        raise ValueError(f"Ranking candidate protocol differs from seed {seed}")
    # Danh sách 1:10 là tập con của 1:100. Chặn cả dyad, kể cả khi cặp bị đảo chiều.
    for item in candidates.values():
        for u, v in item["pairs"]:
            u, v = int(u), int(v)
            reserved.add((min(u, v), max(u, v)))
    return candidates


def rank_seed(ref, pipeline, out, folder, seed, candidates, svd, roles, params, reference_rf, features):
    records, queries, fingerprints = [], [], {}
    for profile, item in candidates.items():
        pairs = item["pairs"]
        labels = item["labels"]
        fingerprints[profile] = hashlib.sha256(pairs.tobytes() + labels.tobytes()).hexdigest()
        # Tính theo lô để không tạo ma trận văn bản cho toàn bộ tập 1:100 cùng lúc.
        scores = {}
        for start in range(0, len(pairs), 8192):
            batch = features(svd, roles, pairs[start:start+8192])
            values = {"DirectedGAE_Dot": batch["DirectedGAE_Dot"],
                      "SVD_Fusion_RF": reference_rf.predict_proba(batch["SVD"])[:, 1],
                      "DirectedSVD_Dot": batch["SVD"][:, 7:39].sum(axis=1),
                      "Directed_TwoHop": batch["SVD"][:, 0]}
            for name, (family, estimator) in params.items():
                values[name] = estimator.predict_proba(batch[family])[:, 1]
            for name, value in values.items():
                # Ghi vào mảng điểm riêng để mỗi cột không giữ cả ma trận của lô.
                if name not in scores:
                    scores[name] = np.empty(len(pairs), dtype=value.dtype)
                scores[name][start:start + len(value)] = value
        # Dùng lại quy tắc phá hòa, mẫu số min(K, số ứng viên) và trọng số đều theo nguồn.
        old = {r["model"]: r for r in ref.read_csv(folder / profile / "metrics.csv")}
        for name, model_scores in scores.items():
            per_query, aggregate = pipeline.evaluate_ranking(labels, model_scores, item["query_ids"])
            if name == "Directed_TwoHop":
                if any(abs(value - float(old[name][key])) > 1e-10 for key, value in aggregate.items()):
                    raise ValueError(f"TwoHop replay mismatch in {seed}/{profile}")
                continue
            info = {"seed": seed, "profile": profile, "model": name}
            records.append({**info, **aggregate})
            queries.extend({**info, **q} for q in per_query)
            print(f"{seed} {profile} {name}: MRR {aggregate['mrr']:.5f}", flush=True)
        # Các điểm đối chứng được tính từ lần chạy giữa kỳ, trên cùng bộ sinh ứng viên.
        for name in ("Structural_LR", "Text_SBERT", "Structural_RF", "Fusion_RF", "Directed_GraphSAGE"):
            row = old[name]
            records.append({"seed": seed, "profile": profile, "model": name,
                            "n_queries": int(row["n_queries"]), "n_candidates": int(row["n_candidates"]),
                            "n_positive": int(row["n_positive"]), **{k: float(row[k]) for k in METRICS}})
    ref.write_csv(out / f"seed{seed}_query_metrics.csv", queries)
    return records, fingerprints


def save_ranking(ref, out, records):
    ref.write_csv(out / "ranking_per_seed.csv", records)
    summary = []
    for profile, model in sorted({(r["profile"], r["model"]) for r in records}):
        group = [r for r in records if r["profile"] == profile and r["model"] == model]
        if sorted(row["seed"] for row in group) != list(ref.SEEDS):
            raise ValueError("Missing or duplicated ranking seeds")
        result = {"profile": profile, "model": model, "n_seeds": len(group)}
        for key in ("n_queries", "n_candidates", "n_positive", *METRICS):
            values = [row[key] for row in group]
            result[key + "_mean"] = statistics.mean(values)
            result[key + "_std"] = statistics.stdev(values)
        summary.append(result)
    ref.write_csv(out / "ranking_summary.csv", summary)
