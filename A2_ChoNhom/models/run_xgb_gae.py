"""Add directed GAE and XGBoost to the saved A2 classification benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn
from threadpoolctl import threadpool_limits

NEW = ("DirectedGAE_Dot", "GAE_Fusion_RF", "SVD_Fusion_XGB", "GAE_Fusion_XGB")
BASELINES = ("Structural_RF", "Directed_GraphSAGE", "Fusion_RF", "DirectedSVD_Dot", "SVD_Fusion_RF")
MEASURES = ("average_precision", "roc_auc", "f1", "recall", "fpr", "precision")


class DirectedGAE(nn.Module):
    """Encode rows and columns of the context adjacency with separate node roles."""

    def __init__(self, n, width=32):
        super().__init__()
        self.source_id = nn.Parameter(torch.empty(n, width))
        self.target_id = nn.Parameter(torch.empty(n, width))
        nn.init.normal_(self.source_id, std=0.1)
        nn.init.normal_(self.target_id, std=0.1)
        self.source_projection = nn.Linear(2 * width, width)
        self.target_projection = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(0.10)

    def forward(self, outgoing, incoming):
        # Outgoing neighbors contribute their target role, and incoming their source role.
        source_inputs = torch.cat((self.source_id, outgoing @ self.target_id), dim=1)
        target_inputs = torch.cat((self.target_id, incoming @ self.source_id), dim=1)
        source = self.source_projection(self.dropout(source_inputs)).tanh()
        target = self.target_projection(self.dropout(target_inputs)).tanh()
        return F.normalize(source, dim=1), F.normalize(target, dim=1)


def normalized_adjacencies(n, context):
    u, v = torch.as_tensor(context.T, dtype=torch.long)
    weights = torch.ones(len(u))
    out_degree = torch.bincount(u, minlength=n).clamp_min(1)
    in_degree = torch.bincount(v, minlength=n).clamp_min(1)
    outgoing = torch.sparse_coo_tensor(torch.stack((u, v)), weights / out_degree[u], (n, n),
                                       check_invariants=True)
    incoming = torch.sparse_coo_tensor(torch.stack((v, u)), weights / in_degree[v], (n, n),
                                       check_invariants=True)
    return outgoing.coalesce(), incoming.coalesce()


def reconstruction_pairs(n, context, reserved_dyads, seed):
    """Reconstruct only context. Exclude every supervised dyad from negative sampling."""
    # Không dùng cặp train làm mẫu âm của GAE, vì RF và XGBoost sẽ học trên chính các cặp đó.
    context_edges = set(map(tuple, context.tolist()))
    context_reverses = sorted((v, u) for u, v in context_edges if (v, u) not in context_edges)
    blocked = reserved_dyads | {(min(u, v), max(u, v)) for u, v in context_edges}
    rng = np.random.default_rng(seed)
    absent = []
    # Với mỗi cạnh context u -> v, giữ u và chọn đích khác ngoài các dyad đã dành riêng.
    for u, _ in context.tolist():
        source = u
        for attempt in range(10000):
            # Một số nguồn đã có toàn bộ đích trong 1:100. Khi đó lấy cặp khác còn hợp lệ.
            if attempt >= 128:
                source = int(rng.integers(n))
            v = int(rng.integers(n))
            dyad = (min(source, v), max(source, v))
            if source != v and dyad not in blocked:
                blocked.add(dyad)
                absent.append((source, v))
                break
        else:
            raise ValueError(f"Cannot sample another target for node {u}")
    if not context_reverses:
        raise ValueError("Expected non-reciprocal edges in the saved context")
    if any((min(u, v), max(u, v)) in reserved_dyads for u, v in absent + context_reverses):
        raise ValueError("Reconstruction negative overlaps a held-out dyad")
    return tuple(torch.as_tensor(np.asarray(pairs).T, dtype=torch.long)
                 for pairs in (context, context_reverses, absent))


def logits(source, target, pairs):
    u, v = pairs
    return 6.0 * (source[u] * target[v]).sum(dim=1)


def train_gae(context, reserved_dyads, validation, n, seed, epochs):
    torch.manual_seed(seed)
    encoder = DirectedGAE(n)
    outgoing, incoming = normalized_adjacencies(n, context)
    positives, reverses, absent = reconstruction_pairs(n, context, reserved_dyads, seed)
    validation_pairs = torch.as_tensor(validation[:, :2].T, dtype=torch.long)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.01, weight_decay=0.001)
    best_ap = -1.0
    best_epoch = 0
    history = []
    # Chọn epoch theo AP validation, không dùng test để dừng sớm.
    for epoch in range(1, epochs + 1):
        encoder.train()
        optimizer.zero_grad(set_to_none=True)
        source, target = encoder(outgoing, incoming)
        pos_loss = F.softplus(-logits(source, target, positives)).mean()
        reverse_loss = F.softplus(logits(source, target, reverses)).mean()
        absent_loss = F.softplus(logits(source, target, absent)).mean()
        loss = 0.5 * pos_loss + 0.25 * (reverse_loss + absent_loss)
        loss.backward()
        optimizer.step()
        if epoch % 5 and epoch not in (1, epochs):
            continue
        encoder.eval()
        with torch.no_grad():
            source, target = encoder(outgoing, incoming)
            scores = logits(source, target, validation_pairs).numpy()
        ap = average_precision_score(validation[:, 2], scores)
        history.append({"seed": seed, "epoch": epoch, "loss": loss.item(), "validation_ap": float(ap)})
        if ap > best_ap + 1e-6:
            best_ap, best_epoch = ap, epoch
            best_roles = (source.numpy().copy(), target.numpy().copy())
        if epoch - best_epoch >= 40:
            break
    details = {"seed": seed, "best_epoch": best_epoch, "stopped_epoch": epoch,
               "validation_ap": float(best_ap), "reconstruction_positives": positives.shape[1],
               "context_reverse_negatives": reverses.shape[1], "context_sampled_negatives": absent.shape[1]}
    return best_roles, history, details


def feature_sets(svd, roles, data):
    pairs = data[:, :2]
    svd_features = svd.transform(pairs)["SVD_Fusion_RF"]
    source, target = roles
    u, v = pairs.T
    left, right = source[u], target[v]
    products = left * right
    # Preserve the same seven structural and three text columns as the SVD model.
    gae_features = np.column_stack(
        (svd_features[:, :7], products, np.abs(left - right), svd_features[:, -3:])
    )
    return {"GAE": gae_features, "SVD": svd_features, "DirectedGAE_Dot": 6.0 * products.sum(axis=1)}


def fit_classifiers(train_features, train_y, val_features, val_y, seed, jobs):
    selected, scores, trials = {}, {"DirectedGAE_Dot": val_features["DirectedGAE_Dot"]}, []
    # Hai cấu hình cho mỗi bộ phân loại. Chỉ áp dụng ngưỡng F1 sau khi đã chọn mô hình.
    for name in NEW[1:]:
        family = name.split("_", maxsplit=1)[0]
        best_ap = -1.0
        is_rf = name.endswith("_RF")
        for parameter in ((2, 8) if is_rf else (3, 6)):
            if is_rf:
                model = RandomForestClassifier(n_estimators=160, max_depth=16, max_features="sqrt",
                                               min_samples_leaf=parameter, random_state=seed, n_jobs=jobs)
            else:
                model = xgb.XGBClassifier(n_estimators=180, learning_rate=0.05, max_depth=parameter,
                                          subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                                          objective="binary:logistic", eval_metric="logloss",
                                          random_state=seed, n_jobs=jobs)
            model.fit(train_features[family], train_y)
            predictions = model.predict_proba(val_features[family])[:, 1]
            ap = average_precision_score(val_y, predictions)
            trials.append({"seed": seed, "method": name,
                           "parameter_name": "min_samples_leaf" if is_rf else "max_depth",
                           "parameter_value": parameter, "validation_ap": float(ap)})
            if ap > best_ap:
                best_ap = ap
                selected[name], scores[name] = (family, model), predictions
    thresholds = {}
    for name, prediction in scores.items():
        precision, recall, limits = precision_recall_curve(val_y, prediction)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
        thresholds[name] = float(limits[np.argmax(f1)])
    return selected, thresholds, trials


def replay_baselines(ref, folder, svd_dir, saved_metrics, seed, profile, test):
    outputs = []
    labels = test[:, 2]
    svd_scores = list(ref.read_csv(svd_dir / f"seed{seed}_{profile}_scores.csv"))
    old_scores = list(ref.read_csv(folder / profile / "test_predictions.csv"))
    for rows in (svd_scores, old_scores):
        scored_pairs = [[int(row[k]) for k in ("u", "v", "label")] for row in rows]
        if not np.array_equal(test, scored_pairs):
            raise ValueError(f"Saved test order or labels differ for {seed}/{profile}")
    for name in BASELINES:
        scores_from = svd_scores if name in ref.NEW_MODELS else old_scores
        scores = np.asarray([float(row[name]) for row in scores_from])
        saved = saved_metrics[seed, profile, name]
        computed = ref.metrics(labels, scores, float(saved["threshold"]))
        if any(not math.isclose(computed[k], float(saved[k]), abs_tol=1e-10) for k in MEASURES):
            raise ValueError(f"Cannot reproduce saved scores for {seed}/{profile}/{name}")
        outputs.append({"seed": seed, "profile": profile, "method": name,
                        "origin": "replayed_final_scores", **computed})
    return outputs


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["profile"], row["method"]), []).append(row)
    for (profile, method), group in grouped.items():
        entry = {"profile": profile, "method": method, "n_seeds": len(group)}
        for key in MEASURES:
            values = [row[key] for row in group]
            entry[f"{key}_mean"] = statistics.mean(values)
            entry[f"{key}_sd"] = statistics.stdev(values)
        yield entry


def deltas(rows):
    lookup = {(row["seed"], row["profile"], row["method"]): row for row in rows}
    comparisons = (
        ("SVD_Fusion_XGB", "SVD_Fusion_RF"),
        ("GAE_Fusion_RF", "SVD_Fusion_RF"),
        ("GAE_Fusion_RF", "Fusion_RF"),
        ("GAE_Fusion_XGB", "GAE_Fusion_RF"),
        ("GAE_Fusion_XGB", "SVD_Fusion_XGB"),
        ("DirectedGAE_Dot", "DirectedSVD_Dot"),
        ("DirectedGAE_Dot", "Directed_GraphSAGE"),
    )
    for row in rows:
        for method, baseline in comparisons:
            if row["method"] == method:
                ref = lookup[row["seed"], row["profile"], baseline]
                yield {"seed": row["seed"], "profile": row["profile"], "method": method,
                       "baseline": baseline, **{f"{key}_delta": row[key] - ref[key] for key in MEASURES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
    parser.add_argument("--project-root", type=Path, default=project_dir)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gae-epochs", type=int, default=180)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--ranking", action="store_true", help="Reserve ranking dyads and score top-10/20")
    args = parser.parse_args()
    root, out = args.project_root.resolve(), args.out.resolve()
    if out.is_relative_to(root) or (out.exists() and any(out.iterdir())):
        parser.error("Choose a new or empty output directory outside the reference package")
    if args.gae_epochs < 1 or args.jobs < 1:
        parser.error("Epochs and jobs must be positive")

    start = time.perf_counter()
    import run_directed_svd as ref
    ranking_rows = []
    if args.ranking:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranking"))
        import run_pipeline as pipeline
        from ranking_xgb_gae import prepare_ranking, rank_seed, save_ranking

    torch.sparse.check_sparse_tensor_invariants.enable()
    torch.set_num_threads(args.jobs)
    torch.use_deterministic_algorithms(True)
    refs = root / "results_reference" / "results"
    svd_dir = root / "results_final" / "svd"
    assets = root / "text_assets" / "results" / "seed42"
    text_path = assets / "models" / "text_embeddings.npy"
    mapping_path = assets / "prepared" / "nodes.csv"
    manifest = json.loads((root / "INPUT_MANIFEST.json").read_text(encoding="utf-8-sig"))
    expected = {item["path"]: item["sha256"] for item in manifest["files"]}
    for path in (text_path, mapping_path):
        if ref.sha256(path) != expected[path.relative_to(root).as_posix()]:
            raise ValueError(f"Reference input hash mismatch: {path.name}")
    mapping = list(ref.read_csv(mapping_path))
    text = np.load(text_path, allow_pickle=False).astype(np.float64)
    norms = np.linalg.norm(text, axis=1, keepdims=True)
    if ([int(row["node_id"]) for row in mapping] != list(range(len(mapping)))
            or text.shape != (len(mapping), 384) or not np.isfinite(text).all() or np.any(norms <= 0)):
        raise ValueError("Invalid frozen SBERT matrix or node ordering")
    text /= norms
    saved_metrics = {(int(row["seed"]), row["profile"], row["method"]): row
                     for row in ref.read_csv(svd_dir / "per_seed_metrics.csv")}
    out.mkdir(parents=True, exist_ok=True)
    metrics, tuning, history, checkpoints, verified = [], [], [], [], []

    for seed in ref.SEEDS:
        folder = refs / f"seed{seed}"
        protocol = json.loads((folder / "main_train_protocol.json").read_text(encoding="utf-8-sig"))
        split_files = {"context": folder / "prepared" / "context_edges.csv",
                       "train_pairs": folder / "train_pairs.csv",
                       "validation_pairs": folder / "validation_pairs.csv"}
        hashes = {key: ref.sha256(path) for key, path in split_files.items()}
        if list(ref.read_csv(folder / "prepared" / "nodes.csv")) != mapping:
            raise ValueError(f"Node ordering mismatch for seed {seed}")
        context = ref.read_pairs(split_files["context"])
        train = ref.read_pairs(split_files["train_pairs"], labeled=True)
        validation = ref.read_pairs(split_files["validation_pairs"], labeled=True)
        # Bản gốc băm mảng int64 chứa hai cột u, v theo thứ tự đã lưu.
        for key, pairs in (("context", context), ("train_pairs", train), ("validation_pairs", validation)):
            pair_bytes = np.ascontiguousarray(pairs[:, :2], dtype=np.int64).tobytes()
            if hashlib.sha256(pair_bytes).hexdigest() != protocol[f"{key}_sha256"]:
                raise ValueError(f"Reference split mismatch for seed {seed}, {key}")
        observed = ref.pair_set(ref.read_pairs(folder / "prepared" / "edges_directed.csv"))
        tests = {p: ref.read_pairs(folder / p / "test_pairs.csv", labeled=True) for p in ref.PROFILES}
        ref.validate_split(observed, context, train, validation, tests)
        hashes.update({f"test_{p}": ref.sha256(folder / p / "test_pairs.csv") for p in ref.PROFILES})
        verified.append({"seed": seed, "sha256": hashes, "context_edges": len(context),
                         "train": len(train), "validation": len(validation),
                         "test": {p: {"pairs": len(data), "positive": int(data[:, 2].sum())}
                                  for p, data in tests.items()}})
        print(f"Seed {seed}: split verified; training directed GAE", flush=True)
        # Chỉ dùng ID cặp để chặn lấy mẫu trùng. Nhãn test không đi vào hàm học.
        reserved_dyads = set()
        for split in (train, validation, *tests.values()):
            reserved_dyads.update(ref.dyads(ref.pair_set(split)))
        if args.ranking:
            candidates = prepare_ranking(ref, pipeline, folder, len(mapping), seed, context,
                                         train, validation, reserved_dyads)
        roles, trace, check = train_gae(context, reserved_dyads, validation, len(mapping), seed, args.gae_epochs)
        del reserved_dyads  # Đã lấy âm xong, giải phóng tập dyad trước bước chấm điểm.
        history.extend(trace)
        checkpoints.append(check)
        print(f"Seed {seed}: GAE epoch {check['best_epoch']}/{check['stopped_epoch']}; "
              f"validation AP {check['validation_ap']:.4f}. Training fusion classifiers.", flush=True)
        # Hai luồng BLAS tái lập phép phân rã và dự đoán RF của gói cuối kỳ.
        with threadpool_limits(limits=2, user_api="blas"):
            svd = ref.PairEncoder(len(mapping), context, text, seed)
        train_features = feature_sets(svd, roles, train)
        # Kiểm tra độc lập đặc trưng SVD bằng cách huấn luyện lại đúng RF đã chọn của bản cuối kỳ.
        saved_trials = [r for r in ref.read_csv(svd_dir / "tuning.csv")
                        if int(r["seed"]) == seed and r["method"] == "SVD_Fusion_RF"]
        best_trial = max(saved_trials, key=lambda r: float(r["validation_ap"]))
        reference_rf = RandomForestClassifier(
            n_estimators=160, max_depth=16, max_features="sqrt", random_state=seed,
            min_samples_leaf=int(best_trial["parameter"]), n_jobs=args.jobs)
        reference_rf.fit(train_features["SVD"], train[:, 2])
        params, thresholds, trials = fit_classifiers(train_features, train[:, 2],
                                                     feature_sets(svd, roles, validation), validation[:, 2],
                                                     seed, args.jobs)
        tuning.extend(trials)
        for profile, test in tests.items():
            metrics.extend(replay_baselines(ref, folder, svd_dir, saved_metrics, seed, profile, test))
            features = feature_sets(svd, roles, test)
            saved_svd = list(ref.read_csv(svd_dir / f"seed{seed}_{profile}_scores.csv"))
            stored_dot = [float(r["DirectedSVD_Dot"]) for r in saved_svd]
            stored_rf = [float(r["SVD_Fusion_RF"]) for r in saved_svd]
            rebuilt_rf = reference_rf.predict_proba(features["SVD"])[:, 1]
            max_error = float(np.max(np.abs(rebuilt_rf - stored_rf)))
            verified[-1]["test"][profile]["refit_svd_rf_max_abs_error"] = max_error
            if not np.isfinite(max_error) or max_error > 1e-8:
                raise ValueError("Refitted SVD RF does not reproduce the saved final predictions")
            rebuilt_dot = features["SVD"][:, 7:39].sum(axis=1)
            if not np.allclose(rebuilt_dot, stored_dot, atol=1e-9, rtol=1e-7):
                raise ValueError("Rebuilt SVD scores differ from the saved final experiment")
            scores = {"DirectedGAE_Dot": features["DirectedGAE_Dot"]}
            scores.update({name: model.predict_proba(features[family])[:, 1]
                           for name, (family, model) in params.items()})
            brief = []
            for name in NEW:
                row = ref.metrics(test[:, 2], scores[name], thresholds[name])
                metrics.append({"seed": seed, "profile": profile, "method": name,
                                "origin": "new_experiment", **row})
                brief.append(f"{name}={row['average_precision']:.4f}")
            print(f"Seed {seed}: {profile} test AP " + ", ".join(brief), flush=True)
            ref.write_csv(out / f"seed{seed}_{profile}_scores.csv",
                          [{"u": int(u), "v": int(v), "label": int(label),
                            **{name: float(score[i]) for name, score in scores.items()}}
                           for i, (u, v, label) in enumerate(test)])

        if args.ranking:
            del features, train_features, saved_svd, scores
            rank_rows, hashes = rank_seed(ref, pipeline, out, folder, seed, candidates, svd,
                                          roles, params, reference_rf, feature_sets)
            verified[-1]["ranking_candidates_sha256"] = hashes
            ranking_rows.extend(rank_rows)
            del candidates
    if args.ranking:
        save_ranking(ref, out, ranking_rows)
    ref.write_csv(out / "per_seed_metrics.csv", metrics)
    ref.write_csv(out / "classification_summary.csv", list(summarize(metrics)))
    ref.write_csv(out / "paired_deltas.csv", list(deltas(metrics)))
    ref.write_csv(out / "tuning.csv", tuning)
    ref.write_csv(out / "gae_training.csv", history)
    ref.write_csv(out / "gae_checkpoints.csv", checkpoints)
    status = {"completed": True, "scope": "directed snapshot pair classification", "seeds": list(ref.SEEDS),
              "profiles": list(ref.PROFILES), "new_methods": list(NEW), "verified_splits": verified,
              "selection": "Validation AP selects GAE checkpoint and classifiers; F1 threshold from validation.",
              "svd_blas_threads": 2, "gae_max_epochs": args.gae_epochs, "torch": torch.__version__, "xgboost": xgb.__version__,
              "python": platform.python_version(), "elapsed_seconds": round(time.perf_counter() - start, 2)}
    if args.ranking:
        status.update(scope="directed classification and ranking", k=[10, 20], ratios=[10, 100],
                      ranking_dyads_excluded_from_gae=True, twohop_replay_verified=True)
    (out / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Completed in {status['elapsed_seconds']:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()

