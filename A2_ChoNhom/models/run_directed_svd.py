
"""Train Directed SVD baselines on the saved A2 snapshot splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import time
import os
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits
import sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = (42, 43, 44)
PROFILES = ("random", "joint_matched")
REFERENCES = ("Structural_LR", "Structural_RF", "Structure_DirectedWalk_RF", "Fusion_RF", "Directed_GraphSAGE")
NEW_MODELS = ("DirectedSVD_Dot", "DirectedSVD_LR", "Structure_DirectedSVD_RF", "SVD_Fusion_RF")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_pairs(path, labeled=False):
    fields = ("u", "v", "label") if labeled else ("u", "v")
    return np.asarray([[int(row[k]) for k in fields] for row in read_csv(path)], dtype=np.int64)


def pair_set(rows):
    return {tuple(row) for row in rows[:, :2].tolist()}


def dyads(edges):
    return {(min(u, v), max(u, v)) for u, v in edges}


def validate_split(observed, context, train, validation, tests):
    """Verify the saved held-out labels and the directed grouping before training."""
    if len(pair_set(context)) != len(context) or any(u == v for u, v in observed):
        raise ValueError("Invalid context graph")
    context_set = pair_set(context)
    previous = dyads(context_set)
    positive_sets = [context_set]
    for data in [train, validation, tests["joint_matched"]]:
        if len(pair_set(data)) != len(data):
            raise ValueError("Duplicate ordered pair in supervised split")
        current = dyads(pair_set(data))
        if previous & current:
            raise ValueError("Overlapping account pairs across context/train/validation/test")
        previous.update(current)
        if not set(data[:, 2]) == {0, 1}:
            raise ValueError("Expected both labels")
        if any(((u, v) in observed) != bool(label) or u == v for u, v, label in data):
            raise ValueError("Supervised labels disagree with observed snapshot")
        positive_sets.append(pair_set(data[data[:, 2] == 1]))
    if set.union(*positive_sets) != observed:
        raise ValueError("Observed graph is not covered by the context and positives")
    random, matched = (tests[k] for k in PROFILES)
    if len(random) != len(matched) or len(pair_set(random)) != len(random):
        raise ValueError("The held-out profiles must have equal, duplicate-free candidate counts")
    if any(((u, v) in observed) != bool(label) or u == v for u, v, label in random):
        raise ValueError("Random test labels disagree with observed snapshot")
    if dyads(pair_set(random)) & dyads(context_set | pair_set(train) | pair_set(validation)):
        raise ValueError("Random test dyads overlap training, validation or context")
    for label in (0, 1):
        def fixed_pairs(data):
            return {(int(u), int(v)) for u, v, y in data if y == label and (label or (v, u) in observed)}
        if fixed_pairs(random) != fixed_pairs(matched):
            raise ValueError("Profiles differ in positives or reverse negatives")


class PairEncoder:
    def __init__(self, n, context, text_vectors, seed):
        self.text = text_vectors
        self.out = [set() for _ in range(n)]
        self.inc = [set() for _ in range(n)]
        for u, v in context:
            self.out[u].add(v)
            self.inc[v].add(u)
        self.out_degree = np.asarray([len(neighbors) for neighbors in self.out])
        self.in_degree = np.asarray([len(neighbors) for neighbors in self.inc])
        self.total_degree = self.out_degree + self.in_degree

        # A has rows for the source and columns for the destination.
        adjacency = csr_matrix((np.ones(len(context)), (context[:, 0], context[:, 1])), shape=(n, n))
        model = TruncatedSVD(n_components=32, n_iter=12, random_state=seed)
        left_times_sigma = model.fit_transform(adjacency)
        sqrt_sigma = np.sqrt(model.singular_values_)
        if np.any(sqrt_sigma <= 0):
            raise ValueError('Expected nonzero singular values for the fixed rank-32 baseline')
        self.source = left_times_sigma / sqrt_sigma
        self.destination = model.components_.T * sqrt_sigma

    def structural(self, pairs):
        values = []
        for u, v in pairs:
            middle = self.out[u] & self.inc[v]
            union_count = len(self.out[u] | self.inc[v])
            values.append([
                len(middle),
                len(middle) / union_count if union_count else 0.0,
                sum(1 / math.log(self.total_degree[w]) for w in middle),
                self.out_degree[u] * self.in_degree[v],
                sum(1 / self.total_degree[w] for w in middle),
                self.out_degree[u], self.in_degree[v],
            ])
        return np.asarray(values, dtype=np.float64)

    def transform(self, pairs):
        u, v = pairs.T
        left, right = self.source[u], self.destination[v]
        product = left * right
        embedding = np.column_stack((product, np.abs(left - right)))
        structural = self.structural(pairs)
        # Giới hạn số vector SBERT được sao chép cùng lúc, giữ nguyên thứ tự cặp.
        cosine = np.empty(len(u), dtype=self.text.dtype)
        for start in range(0, len(u), 1024):
            block = slice(start, start + 1024)
            cosine[block] = np.einsum("ij,ij->i", self.text[u[block]], self.text[v[block]])
        text = np.column_stack((cosine, np.ones(len(pairs)), np.zeros(len(pairs))))
        return {
            "DirectedSVD_Dot": product.sum(axis=1),
            "DirectedSVD_LR": embedding,
            "Structure_DirectedSVD_RF": np.column_stack((structural, embedding)),
            "SVD_Fusion_RF": np.column_stack((structural, embedding, text)),
        }


def tune(train, train_labels, validation, validation_labels, seed):
    predictions = {"DirectedSVD_Dot": validation["DirectedSVD_Dot"]}
    selected = {}
    trials = []
    for name in NEW_MODELS[1:]:
        best_ap = -1.0
        grid = (0.1, 1.0, 10.0) if name.endswith("_LR") else (2, 8)
        for parameter in grid:
            if name.endswith("_LR"):
                estimator = make_pipeline(StandardScaler(), LogisticRegression(
                    C=parameter, max_iter=1500, random_state=seed))
            else:
                estimator = RandomForestClassifier(
                    n_estimators=160, max_depth=16, max_features="sqrt",
                    min_samples_leaf=parameter, random_state=seed, n_jobs=4)
            estimator.fit(train[name], train_labels)
            scores = estimator.predict_proba(validation[name])[:, 1]
            ap = average_precision_score(validation_labels, scores)
            trials.append({"seed": seed, "method": name, "parameter": parameter, "validation_ap": ap})
            if ap > best_ap:
                best_ap = ap
                selected[name] = estimator
                predictions[name] = scores
    thresholds = {}
    for name, scores in predictions.items():
        precision, recall, limits = precision_recall_curve(validation_labels, scores)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
        thresholds[name] = float(limits[np.argmax(f1)])
    return selected, thresholds, trials


def metrics(y, scores, threshold):
    predicted = scores >= threshold
    tp = int(((y == 1) & predicted).sum())
    fp = int(((y == 0) & predicted).sum())
    tn = int(((y == 0) & ~predicted).sum())
    fn = int(((y == 1) & ~predicted).sum())
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "threshold": threshold,
    }


def summarize(rows):
    summary = []
    for profile in PROFILES:
        for name in (*REFERENCES, *NEW_MODELS):
            group = [row for row in rows if row["profile"] == profile and row["method"] == name]
            result = {"profile": profile, "method": name, "seeds": len(group)}
            for key in ("average_precision", "roc_auc", "f1", "recall", "fpr", "precision"):
                values = [row[key] for row in group]
                result[f"{key}_mean"] = statistics.mean(values)
                result[f"{key}_sd"] = statistics.stdev(values)
            summary.append(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = args.out.resolve()
    refs = root / "results_reference" / "results"
    for protected in (root / "results_reference", root / "data", root / "text_assets", root / "code"):
        if out == protected or out.is_relative_to(protected):
            parser.error(f"Output must be separate from {protected}")
    if out.exists() and any(out.iterdir()):
        parser.error("Output must be new or empty")

    start = time.perf_counter()
    assets = root / "text_assets" / "results" / "seed42"
    text_path = assets / "models" / "text_embeddings.npy"
    mapping_path = assets / "prepared" / "nodes.csv"
    manifest = json.loads((root / "INPUT_MANIFEST.json").read_text(encoding="utf-8-sig"))
    manifest_hash = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    for path in (text_path, mapping_path):
        if sha256(path) != manifest_hash[path.relative_to(root).as_posix()]:
            raise ValueError(f"Hash mismatch for {path.name}")
    mapping = list(read_csv(mapping_path))
    if [int(row["node_id"]) for row in mapping] != list(range(len(mapping))):
        raise ValueError("Node IDs must be contiguous and match SBERT row order")
    text = np.load(text_path, allow_pickle=False).astype(np.float64)
    if text.shape != (len(mapping), 384) or not np.all(np.isfinite(text)):
        raise ValueError("Malformed text matrix")
    norms = np.linalg.norm(text, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Expected nonzero text vectors')
    text /= norms

    out.mkdir(parents=True, exist_ok=True)
    rows, all_trials = [], []
    for seed in SEEDS:
        print(f"Seed {seed}: verify saved splits", flush=True)
        folder = refs / f"seed{seed}"
        if list(read_csv(folder / "prepared" / "nodes.csv")) != mapping:
            raise ValueError(f"Node mapping mismatch at seed {seed}")
        context = read_pairs(folder / "prepared" / "context_edges.csv")
        observed = pair_set(read_pairs(folder / "prepared" / "edges_directed.csv"))
        train = read_pairs(folder / "train_pairs.csv", labeled=True)
        validation = read_pairs(folder / "validation_pairs.csv", labeled=True)
        tests = {key: read_pairs(folder / key / "test_pairs.csv", labeled=True) for key in PROFILES}
        validate_split(observed, context, train, validation, tests)
        print(f"Seed {seed}: learn Directed SVD and choose classifier from validation", flush=True)
        encoder = PairEncoder(len(mapping), context, text, seed)
        train_features = encoder.transform(train[:, :2])
        validation_features = encoder.transform(validation[:, :2])
        selected, thresholds, trials = tune(train_features, train[:, 2], validation_features, validation[:, 2], seed)
        all_trials.extend(trials)

        for profile in PROFILES:
            test = tests[profile]
            saved = list(read_csv(folder / profile / "test_predictions.csv"))
            expected = [[int(row[k]) for k in ("u", "v", "label")] for row in saved]
            if not np.array_equal(test, expected):
                raise ValueError("Saved predictions do not align with test pairs")
            reference = {row["model"]: row for row in read_csv(folder / profile / "metrics.csv")}
            y = test[:, 2]
            for name in REFERENCES:
                scores = np.asarray([float(row[name]) for row in saved])
                baseline = reference[name]
                computed = metrics(y, scores, float(baseline["threshold_from_validation"]))
                if any(not math.isclose(computed[k], float(baseline[k]), abs_tol=1e-10)
                       for k in ("average_precision", "roc_auc", "f1")):
                    raise ValueError(f"Historic score replay mismatch: {seed} {profile} {name}")
                rows.append({"seed": seed, "profile": profile, "method": name,
                             "origin": "replayed_midterm_scores", **computed})

            inputs = encoder.transform(test[:, :2])
            scores = {"DirectedSVD_Dot": inputs["DirectedSVD_Dot"]}
            scores.update({name: estimator.predict_proba(inputs[name])[:, 1]
                           for name, estimator in selected.items()})
            for name in NEW_MODELS:
                rows.append({"seed": seed, "profile": profile, "method": name,
                             "origin": "new_final_experiment", **metrics(y, scores[name], thresholds[name])})
            print(f"Seed {seed}: {profile} AP Fusion(SVD) = {rows[-1]['average_precision']:.4f}", flush=True)
            write_csv(out / f"seed{seed}_{profile}_scores.csv",
                      [{"u": int(u), "v": int(v), "label": int(label),
                        **{name: float(s[j]) for name, s in scores.items()}}
                       for j, (u, v, label) in enumerate(test)])

    write_csv(out / "tuning.csv", all_trials)
    write_csv(out / "per_seed_metrics.csv", rows)
    write_csv(out / "classification_summary.csv", summarize(rows))
    status = {
        "completed": True,
        "scope": "Directed static snapshot link reconstruction",
        "seeds": SEEDS,
        "methods_added": NEW_MODELS,
        "profiles": PROFILES,
        "svd": {"blas_threads": 2, "components": 32, "iterations": 12, "source": "context_edges.csv"},
        "training": "Saved train_pairs.csv",
        "selection": "Max AP and then max F1 threshold on saved validation_pairs.csv",
        "test": "Both saved profiles scored with the same model and threshold",
        "checks": ["split and label integrity", "SBERT file hashes and row order",
                   "test pair alignment and reference AP/AUC/F1 replay"],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "elapsed_seconds": round(time.perf_counter() - start, 2),
    }
    (out / "run_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    # Cùng cấu hình với CK4 và CK5. Khác số luồng có thể làm tròn khác nhau khi phân rã.
    with threadpool_limits(limits=2, user_api="blas"):
        main()


