"""Compare matched and random top-K candidates with the same trained models."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scipy.sparse import csr_matrix

from prepare_hard_ranking import ROOT, TOP, read_inputs, gae, pipe, ref
from ranking_xgb_gae import METRICS

SVD = ROOT / "results_final/svd"
LIMITS = {"LR_degree": [3, 5, 6], "LR_path": [0, 1, 2, 4], "LR_AA_in": [2, 6]}


def matched_lists(n, seed, observed, train, val, gae_negative, ctx, text, original):
    # Chỉ dùng đồ thị quan sát để loại cạnh thật. Mọi đặc trưng cấu trúc lấy từ context.
    blocked = np.eye(n, dtype=bool)
    for pairs in (observed, train, val, gae_negative):
        u, v = pairs[:, :2].T
        blocked[u, v] = blocked[v, u] = True
    adjacency = csr_matrix((np.ones(len(ctx), np.int32), tuple(ctx.T)), shape=(n, n))
    paths = (adjacency @ adjacency).tocsr()
    degree = np.log1p(np.asarray(adjacency.sum(axis=0)).ravel())
    normalized = text / np.linalg.norm(text, axis=1, keepdims=True)
    cosine = np.clip(normalized @ normalized.T, -1, 1)
    profiles = {k: defaultdict(list) for k in original}
    query_info = []
    offsets = dict.fromkeys(original, 0)
    big = original["ratio100"]
    sources, starts, counts = np.unique(big["query_ids"], return_index=True, return_counts=True)
    for u, start, size in zip(sources, starts, counts):
        sl = slice(start, start + size)
        ids = big["pairs"][sl, 1]
        kinds = big["kind"][sl]
        positive = np.sort(ids[kinds == "positive"])
        reverse = ids[kinds == "reverse_test"]
        pool = np.flatnonzero(~blocked[u])
        required = int(size - len(positive) - len(reverse))
        if len(pool) < required:
            raise ValueError(f"Cannot preserve query size at {seed}/{u}")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(u), 8127]))
        rng.shuffle(pool)
        anchors = rng.permutation(positive)
        hops = paths.getrow(u).toarray().ravel()
        log_hops = np.log1p(hops)
        scales = pipe.MATCH_SCALES
        orders = []
        # Lần lượt ghép mỗi cạnh thật với một âm chưa dùng cho cùng nguồn.
        # Ưu tiên cùng trạng thái có/không có đường hai bước, rồi khoảng cách nhỏ.
        for v in anchors:
            d = ((degree[pool] - degree[v]) / scales["log1p_target_in_degree"]) ** 2
            d += ((log_hops[pool] - log_hops[v]) / scales["log1p_two_hop_paths"]) ** 2
            d += ((cosine[u, pool] - cosine[u, v]) / scales["text_cosine"]) ** 2
            different = (hops[pool] > 0) != (hops[v] > 0)
            orders.append(pool[np.lexsort((d, different))])
        used = np.zeros(n, dtype=bool)
        cursor = np.zeros(len(anchors), dtype=int)
        chosen = []
        relaxed = []
        for i in range(required):
            index = i % len(anchors)
            order = orders[index]
            while used[order[cursor[index]]]:
                cursor[index] += 1
            dest = order[cursor[index]]
            chosen.append(dest)
            used[dest] = True
            relaxed.append((hops[dest] > 0) != (hops[anchors[index]] > 0))
        priority = np.random.default_rng(np.random.SeedSequence([int(seed), int(u), 9817])).random(n)
        for profile, old in original.items():
            stop = int(np.searchsorted(old["query_ids"], u, side="right"))
            old_slice = slice(offsets[profile], stop)
            offsets[profile] = stop
            old_ids = old["pairs"][old_slice, 1]
            old_kind = old["kind"][old_slice]
            random = old_ids[old_kind == "absent_dyad"]
            take = len(random)
            hard = np.asarray(chosen[:take], dtype=np.int64)
            if (not np.array_equal(np.sort(old_ids[old_kind == "positive"]), positive)
                    or set(old_ids[old_kind == "reverse_test"]) != set(reverse)
                    or blocked[u, hard].any() or len(set(hard)) != take):
                raise ValueError("Invalid paired list")
            targets = np.concatenate((positive, reverse, hard))
            labels = np.zeros(len(targets), np.int8)
            labels[:len(positive)] = 1
            order = np.argsort(priority[targets], kind="stable")
            item = profiles[profile]
            item["pairs"].append(np.column_stack((np.full(len(targets), u), targets[order])))
            item["labels"].append(labels[order])
            stats = dict(seed=seed, profile=profile, source=int(u), positive=len(positive),
                         reverse=len(reverse), sampled=take, relaxed=int(sum(relaxed[:take])),
                         reused=len(set(random) & set(hard)), candidates=len(targets))
            for key, values in (("positive", positive), ("random", np.r_[reverse, random]),
                                ("hard", np.r_[reverse, hard])):
                stats[key+"_paths"] = int((hops[values] > 0).sum())
                stats[key+"_cosine_sum"] = float(cosine[u, values].sum(dtype=np.float64))
            query_info.append(stats)
    for profile, item in profiles.items():
        for key in list(item):
            item[key] = np.concatenate(item[key])
        item["query_ids"] = item["pairs"][:, 0]
        if not np.array_equal(item["query_ids"], original[profile]["query_ids"]):
            raise ValueError("Query set differs from CK4")
    return profiles, query_info


def lr_models(seed, extractor, train, val, folder):
    xt = extractor.transform(train[:, :2])["structure"]
    xv = extractor.transform(val[:, :2])["structure"]
    fitted = {}
    for name, columns in {"Structural_LR": list(range(7)), **LIMITS}.items():
        best = -1
        for c in (.1, 1., 10.):
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1500, random_state=seed))
            lr.fit(xt[:, columns], train[:, 2])
            p = lr.predict_proba(xv[:, columns])[:, 1]
            ap = average_precision_score(val[:, 2], p)
            if ap > best:
                fitted[name] = columns, lr
                best = ap
    truth = [float(r["Structural_LR"]) for r in ref.read_csv(folder/"validation_predictions.csv")]
    np.testing.assert_allclose(fitted["Structural_LR"][1].predict_proba(xv)[:, 1], truth, atol=1e-8)
    return fitted


def forest(trials, seed):
    leaf = int(max(trials, key=lambda row: float(row["validation_ap"]))["parameter"])
    return RandomForestClassifier(n_estimators=160, max_depth=16, max_features="sqrt",
                                  random_state=seed, min_samples_leaf=leaf, n_jobs=4)


def fit_models(seed, folder, text, ctx, train, val, work):
    arrays = np.load(work / f"encoder{seed}.npz", allow_pickle=False)
    roles = arrays["left"], arrays["right"]
    extractor = pipe.Features(len(text), ctx, arrays["source"], arrays["target"], text)
    lrs = lr_models(seed, extractor, train, val, folder)
    walk = forest([r for r in ref.read_csv(folder/"tuning.csv") if r["model"] == "Fusion_RF"], seed)
    walk.fit(extractor.transform(train[:, :2])["fusion"], train[:, 2])
    vectors = text.astype(np.float64)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    svd = ref.PairEncoder(len(text), ctx, vectors, seed)
    training = gae.feature_sets(svd, roles, train)
    validation = gae.feature_sets(svd, roles, val)
    params, _, _ = gae.fit_classifiers(training, train[:, 2], validation, val[:, 2], seed, 4)
    rf = forest([r for r in ref.read_csv(SVD/"tuning.csv")
                 if int(r["seed"]) == seed and r["method"] == "SVD_Fusion_RF"], seed)
    rf.fit(training["SVD"], train[:, 2])
    params["SVD_Fusion_RF"] = "SVD", rf
    sage = pipe.DirectedSAGE(386, int(arrays["sage_hidden"]))
    state = torch.load(work/f"sage{seed}.pt", weights_only=True, map_location="cpu")
    z = state.pop("_encoded")
    sage.load_state_dict(state)
    sage.eval()

    @torch.no_grad()
    def score(pairs):
        results = defaultdict(list)
        for start in range(0, len(pairs), 8192):
            part = pairs[start:start+8192]
            original = extractor.transform(part)
            s = original["structure"]
            batch = gae.feature_sets(svd, roles, part)
            values = {name: model.predict_proba(s[:, cols])[:, 1] for name, (cols, model) in lrs.items()}
            values["Fusion_RF"] = walk.predict_proba(original["fusion"])[:, 1]
            values["Text_SBERT"] = original["text"][:, 0]
            values["Directed_GraphSAGE"] = torch.sigmoid(sage.decode(z, torch.from_numpy(part))).numpy()
            values["DirectedGAE_Dot"] = batch["DirectedGAE_Dot"]
            values["DirectedSVD_Dot"] = batch["SVD"][:, 7:39].sum(axis=1)
            for name, (family, model) in params.items():
                values[name] = model.predict_proba(batch[family])[:, 1]
            for name, values_part in values.items():
                results[name].append(values_part)
        return {key: np.concatenate(chunks) for key, chunks in results.items()}
    return score, arrays["gae_negatives"]


def evaluate(seed, mode, profiles, score, out):
    # Hai danh sách lồng nhau, mỗi cặp chỉ cần chấm một lần trong cùng profile.
    big = profiles["ratio100"]
    scores = score(big["pairs"])
    metrics, queries = [], []
    for profile, item in profiles.items():
        pairs = item["pairs"]
        mask = np.ones(len(big["pairs"]), dtype=bool)
        if profile == "ratio10":
            key = lambda p: p[:, 0]*100000 + p[:, 1]
            mask = np.isin(key(big["pairs"]), key(pairs))
            if not (np.array_equal(big["pairs"][mask], pairs)
                    and np.array_equal(big["labels"][mask], item["labels"])):
                raise ValueError("Top-10 ratio candidates not nested")
        for model, values in scores.items():
            detail, summary = pipe.evaluate_ranking(item["labels"], values[mask], item["query_ids"])
            info = dict(seed=seed, mode=mode, profile=profile, model=model)
            metrics.append({**info, **summary})
            queries.extend({**info, **row} for row in detail)
            if model in ("Structural_LR", "SVD_Fusion_RF", "Fusion_RF"):
                print(seed, mode, profile, model, "P@10", round(summary["precision_at_10"], 5), flush=True)
    ref.write_csv(out/f"seed{seed}_{mode}_queries.csv", queries)
    return metrics


def run_seed(seed, work, out):
    folder, text, ctx, train, val, observed, original, reserved = read_inputs(seed)
    del reserved
    print(f"Seed {seed}: fit classifiers", flush=True)
    score, excluded = fit_models(seed, folder, text, ctx, train, val, work)
    hard, stats = matched_lists(len(text), seed, observed, train, val, excluded, ctx, text, original)
    ref.write_csv(out/f"seed{seed}_sampling.csv", stats)
    np.savez_compressed(out/f"seed{seed}_matched.npz",
                        **{k+"_"+col: item[col] for k,item in hard.items() for col in ("pairs","labels")})
    rows = evaluate(seed, "random", original, score, out)
    reference = {(r["model"], r["profile"]):r for r in ref.read_csv(TOP/"ranking_per_seed.csv")
                 if int(r["seed"]) == seed}
    checks = []
    for row in rows:
        if row["model"] in LIMITS:
            continue
        old = reference[row["model"], row["profile"]]
        error = max(abs(float(old[k])-row[k]) for k in METRICS)
        checks.append(dict(seed=seed, profile=row["profile"], model=row["model"],
                           max_abs_metric_difference=error))
    ref.write_csv(out/f"seed{seed}_replay.csv", checks)
    print("Largest difference from CK4", max(r["max_abs_metric_difference"] for r in checks), flush=True)
    rows.extend(evaluate(seed, "matched", hard, score, out))
    ref.write_csv(out/f"seed{seed}_metrics.csv", rows)


def classification_checks(out):
    """Đo lại độ khó ở hai bài phân loại và truy vết ví dụ theo ID trên tập gốc."""
    checks = []
    for seed in ref.SEEDS:
        folder = ROOT / "results_reference" / "results" / f"seed{seed}"
        ctx = ref.read_pairs(folder / "prepared/context_edges.csv")
        n = len(list(ref.read_csv(folder / "prepared/nodes.csv")))
        adjacency = csr_matrix((np.ones(len(ctx), np.int32), tuple(ctx.T)), shape=(n, n))
        paths = adjacency @ adjacency
        for profile in ref.PROFILES:
            pairs = ref.read_pairs(folder/profile/"test_pairs.csv", True)
            a, b = pairs[pairs[:, 2] == 0, :2].T
            rate = np.mean(np.asarray(paths[a, b]).ravel() > 0)
            checks.append(dict(seed=seed, profile=profile, negative_count=len(a), twohop_rate=float(rate)))
    ref.write_csv(out/"classification_difficulty.csv", checks)

    folder = ROOT / "results_reference/results/seed42"
    ctx = ref.read_pairs(folder / "prepared/context_edges.csv")
    degree = np.bincount(ctx[:, 1], minlength=n)
    test = ref.read_pairs(folder / "prepared/test_positive.csv")
    examples = []
    for r in ref.read_csv(out/"seed42_random_queries.csv"):
        u = int(r["query_id"])
        if r["profile"] != "ratio100" or u not in (56, 150):
            continue
        targets = test[test[:, 0] == u, 1]
        if len(targets) != 1:
            raise ValueError("Expected one positive target for the example")
        target = int(targets[0])
        examples.append(dict(seed=42, source=u, target=target, target_in_degree=degree[target],
                             model=r["model"], rank=round(1/float(r["mrr"]))))
    ref.write_csv(out/"examples.csv", examples)


def aggregate(out):
    classification_checks(out)
    rows = [r for seed in ref.SEEDS for r in ref.read_csv(out / f"seed{seed}_metrics.csv")]
    summaries = []
    for profile, model in sorted({(row["profile"], row["model"]) for row in rows}):
        paired = {(r["mode"], int(r["seed"])): r for r in rows
                  if r["profile"] == profile and r["model"] == model}
        info = {"profile": profile, "model": model}
        for key in METRICS:
            random = np.array([float(paired["random", seed][key]) for seed in ref.SEEDS])
            hard = np.array([float(paired["matched", seed][key]) for seed in ref.SEEDS])
            for label, values in (("random", random), ("matched", hard), ("delta", hard-random)):
                info[f"{key}_{label}"] = values.mean()
                info[f"{key}_{label}_sd"] = values.std(ddof=1)
        summaries.append(info)
    ref.write_csv(out/"comparison.csv", summaries)

    rates, by_size, wins = [], [], []
    for seed in ref.SEEDS:
        sampling = list(ref.read_csv(out/f"seed{seed}_sampling.csv"))
        for profile in ("ratio10","ratio100"):
            group = [r for r in sampling if r["profile"] == profile]
            total = lambda col: sum(int(r[col]) for r in group)
            row = dict(profile=profile, seed=seed, n_sources=len(group),
                       **{k:total(k) for k in ["positive","reverse","sampled","relaxed","reused","candidates"]})
            for kind in ("positive","random","hard"):
                n = total("positive") if kind=="positive" else total("sampled")+total("reverse")
                row[kind+"_path_rate"] = total(kind+"_paths")/n
                row[kind+"_mean_cosine"] = sum(float(r[kind+"_cosine_sum"]) for r in group)/n
            rates.append(row)
    ref.write_csv(out/"difficulty.csv",rates)

    for mode in ("random","matched"):
        queries = defaultdict(dict)
        for seed in ref.SEEDS:
            for r in ref.read_csv(out/f"seed{seed}_{mode}_queries.csv"):
                if r["profile"]=="ratio100":
                    queries[seed, int(r["query_id"]), int(r["n_positive"])][r["model"]] = round(10*float(r["precision_at_10"]))
        for model in sorted(next(iter(queries.values()))):
            diff = np.array([r["Structural_LR"] - r[model] for r in queries.values()])
            wins.append(dict(mode=mode, other=model, lr_wins=sum(diff>0), ties=sum(diff==0), lr_losses=sum(diff<0)))
            for low, high in [(1,1),(2,4),(5,100000)]:
                hits = [r[model] for (_,_,n), r in queries.items() if low<=n<=high]
                by_size.append(dict(mode=mode, model=model, lower=low, queries=len(hits), mean_hits_10=statistics.mean(hits)))
    ref.write_csv(out/"lr_comparison.csv", wins)
    ref.write_csv(out/"hits_by_group.csv", by_size)
    status = dict(completed=True, seeds=ref.SEEDS, ranking=[10,20], ratios=[10,100],
                  scales=pipe.MATCH_SCALES, matching="round-robin nearest observed-positive features per source",
                  preserve=["source","positive targets","mandatory reverses","candidate count","tie priority"],
                  excludes=["observed dyads for absent negatives","train/validation dyads","GAE training negatives"],
                  selection="training and validation only; label-conditioned test sampling for sensitivity analysis")
    (out/"run_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2, user_api="blas"):
        if any(args.out.iterdir()):
            parser.error("Choose a new or empty output directory")
        for seed in ref.SEEDS:
            run_seed(seed, args.work, args.out)
        aggregate(args.out)
    print("Completed paired ranking", flush=True)
