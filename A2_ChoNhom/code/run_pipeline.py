#!/usr/bin/env python3
"""Từ dữ liệu đến kết quả dự đoán cạnh follow.
Đọc train_main rồi run_seed; các bước chính được đánh số trong run_seed."""
from __future__ import annotations

from pathlib import Path
import csv
from typing import Mapping
import numpy as np
from scipy import sparse
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from collections import defaultdict
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from typing import Iterable
import torch
from embedding_models import train_directed_walk, DirectedSAGE, build_operators, fit_predict_gnn

MAX_SEED=2**32

def validate_seeds(seeds):
    values=list(seeds)
    if not values or len(set(values))!=len(values):
        raise ValueError('Seeds must be nonempty and distinct')
    if any(isinstance(s,bool) or not isinstance(s,int) or not 0<=s<MAX_SEED for s in values):
        raise ValueError('Each seed must be an integer in [0, 2**32)')
    return values

def ensure_separate_output(output,inputs):
    """Cấm output trùng, nằm trong hoặc bao quanh bất kỳ nguồn nào."""
    output=Path(output).resolve()
    if output.exists():
        if not output.is_dir():
            raise ValueError('Output path is a file; choose a new directory')
        if any(output.iterdir()):
            raise ValueError('Choose a NEW empty output directory')
    for value in inputs:
        source=Path(value).resolve()
        if output==source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f'Output must be separate from source: {source}')
    return output

def require_files(paths):
    missing=[str(Path(p)) for p in paths if not Path(p).is_file()]
    if missing:
        raise ValueError('Required input files missing: ' + ', '.join(missing))

def require_text_assets(folder):
    base=Path(folder)/'results'/'seed42'
    require_files(base/p for p in ('split_manifest.json','prepared/nodes.csv',
        'prepared/users_text.csv','models/text_embeddings.npy','models/embedding_metadata.json'))

def validate_training_args(args):
    args.seeds=validate_seeds(args.seeds)
    if min(args.jobs,args.gnn_epochs,args.shuffle_repeats)<1:
        raise ValueError('jobs, gnn-epochs and shuffle-repeats must be >= 1')
    args.out=ensure_separate_output(args.out,[args.edges,args.users_text,args.midterm_dir])
    require_files([args.edges, args.users_text])
    require_text_assets(args.midterm_dir)
    return args

SPLITS = ("train", "validation", "test")
SAMPLING_STATS: dict = {}

def _pairs(values) -> np.ndarray:
    a = np.asarray(values, dtype=np.int64)
    if not a.size:
        return np.empty((0, 2), dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Pairs must have shape (number_of_pairs, 2).")
    return a

def _edge_set(values) -> set[tuple[int, int]]:
    return set(map(tuple, _pairs(values).tolist()))

def _dyads(values) -> set[tuple[int, int]]:
    return {(min(u, v), max(u, v)) for u, v in _edge_set(values)}

def _require_columns(reader, columns, path):
    missing = set(columns) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

# Đầu vào: hai CSV. Đầu ra: tài khoản, cạnh có hướng, văn bản và thống kê.
# [LOGIC] load_graph
# Đầu vào: CSV quan hệ và CSV văn bản người dùng; đọc CSV lớn từng dòng để tiết kiệm RAM.
# Chỉ giữ quan hệ có cả hai tài khoản nằm trong CSV người dùng; follower luôn là nguồn.
# Bỏ tự nối và trùng cùng chiều; giữ chiều ngược như một quan hệ riêng.
# Đầu ra: handles, edges, texts, stats; ID số được dùng ở mọi ma trận về sau.
def load_graph(edges_path, users_path):
    """Stream the original CSV, restrict to user scope, and retain ordered edges.

    User handles must be nonempty and unique. Empty edge handles, out-of-scope
    edges, loops, and repeated ordered edges are counted and removed. A reverse
    observed edge is independently retained. Text is truncated at 10,000 chars.
    """

    csv.field_size_limit(2**30)
    users = {}
    truncated = empty_text = 0
    with Path(users_path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        _require_columns(reader, ("handle", "combined_text"), users_path)
        for line, row in enumerate(reader, 2):
            handle = (row.get("handle") or "").strip().lower()
            if not handle:
                raise ValueError(f"{users_path}:{line}: empty user handle")
            if handle in users:
                raise ValueError(f"{users_path}:{line}: duplicate handle {handle!r}")
            value = row.get("combined_text") or ""
            truncated += len(value) > 10000
            empty_text += not bool(value.strip())
            users[handle] = value[:10000]
    # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:251–254
    # def prepare_text(handles, users_path, folder, max_chars=MAX_USER_CHARS):
    #     """Căn combined_text đã sạch theo node; giữ nguyên chữ và xuống dòng của nhóm."""
    #     selected = set(handles)
    #     docs = {h: '' for h in handles}
    # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:266–269
    #                 seen.add(handle)
    #                 docs[handle] = row['combined_text'][:max_chars]
    #     texts = [docs[h] for h in handles]
    #     present = np.array([bool(text.strip()) for text in texts], dtype=bool)
    # [SAU GÓP Ý] Danh sách tài khoản và văn bản đọc cùng lúc trong load_graph; mỗi văn bản giới hạn 10.000 ký tự.
    if not users:
        raise ValueError("User scope is empty.")

    handles = sorted(users)
    index = {h: i for i, h in enumerate(handles)}
    n = len(handles)

    seen: set[int] = set()
    counts = {k: 0 for k in ("input_edge_rows", "empty_handle_rows", "outside_scope_rows",
                            "self_loop_rows", "duplicate_ordered_rows")}
    date_min = date_max = None
    with Path(edges_path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        _require_columns(reader, ("handle", "handleSeguidor"), edges_path)
        for row in reader:
            counts["input_edge_rows"] += 1

            # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:59–61
            # def canonical(a, b):
            #     """Đưa cạnh vô hướng về thứ tự nhỏ-trước để (A,B) và (B,A) chỉ tính một lần."""
            #     return (a, b) if a < b else (b, a)
            # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:146
            #                 edges.add(canonical(ids[a], ids[b]))
            # [SAU GÓP Ý] Lưu follower → tài khoản được follow; chỉ loại những dòng trùng cùng hướng.
            source = (row.get("handleSeguidor") or "").strip().lower()
            target = (row.get("handle") or "").strip().lower()
            if not source or not target:
                counts["empty_handle_rows"] += 1
                continue
            if source not in index or target not in index:
                counts["outside_scope_rows"] += 1
                continue
            u, v = index[source], index[target]
            if u == v:
                counts["self_loop_rows"] += 1
                continue

            key = u * n + v
            if key in seen:
                counts["duplicate_ordered_rows"] += 1
                continue
            seen.add(key)

            date = (row.get("FechaHora") or "").strip()
            if date:
                date_min = min(date_min, date) if date_min else date
                date_max = max(date_max, date) if date_max else date

    codes = np.array(sorted(seen), dtype=np.int64)
    edges = np.column_stack((codes // n, codes % n)).astype(np.int64)
    if not len(edges):
        raise ValueError("No in-scope edges remain after cleaning.")
    es = _edge_set(edges)

    reciprocal = sum((v, u) in es for u, v in es)
    stats = {
        **counts,
        "n_users": n, "n_edges": len(edges), "n_unordered_dyads": len(_dyads(edges)),
        "n_reciprocal_ordered_edges": reciprocal,
        "reciprocal_ordered_fraction": reciprocal / len(edges),
        "n_empty_text": int(empty_text), "n_texts_truncated": int(truncated),
        "text_character_cap": 10000,
        "direction": "handleSeguidor -> handle (follower -> followed account)",
        "scope": "Only handles in users CSV; induced directed graph",
        "handle_normalization": "strip().lower() applied to users and both edge columns",
        "date_min_retained": date_min, "date_max_retained": date_max,
        "time_claim": "Retrospective snapshot missing-link prediction; NOT temporal forecasting",
        "cleaning_counts_are_mutually_exclusive": True,
    }
    return handles, edges, [users[h] for h in handles], stats

# Chia cùng lúc hai hướng của mỗi dyad thành context/train/validation/test.
# [LOGIC] split_grouped
# Đầu vào: tất cả cạnh thật. Gom u→v và v→u vào cùng khóa dyad chỉ để chia tập.
# Chia ngoài70/15/15; lấy80% phần train ngoài làm context, phần còn lại là nhãn train.
# Vì sao: khi một cạnh là mục tiêu, không để chiều ngược của nó còn lộ trong context.
# Đầu ra: context và các cạnh dương train/validation/test; hướng cạnh vẫn được giữ.
def split_grouped(edges, n, seed):
    """70/15/15 outer dyads; 80/20 of outer training is context/train targets."""
    edges = _pairs(edges)
    if len(edges) < 4 or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError("Need valid in-range directed edges for splitting.")
    if np.any(edges[:, 0] == edges[:, 1]) or len(_edge_set(edges)) != len(edges):
        raise ValueError("Split input must contain unique, loop-free ordered edges.")

    # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:200–211
    #     rng = np.random.default_rng(seed)
    #     ordered = np.array(sorted(edges), dtype=np.int32)
    #     ordered = ordered[rng.permutation(len(ordered))]
    #     train_stop = int(len(ordered) * 0.70)
    #     valid_stop = train_stop + int(len(ordered) * 0.15)
    #     message_stop = int(train_stop * message_fraction)
    #     positives = {
    #         'message': ordered[:message_stop],
    #         'train': ordered[message_stop:train_stop],
    #         'validation': ordered[train_stop:valid_stop],
    #         'test': ordered[valid_stop:],
    #     }
    # [SAU GÓP Ý] Giữ tỷ lệ 70/15/15, chia theo dyad để u→v và v→u ở cùng phần. Khóa dyad chỉ dùng để chia.
    canonical, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    if len(canonical) < 8:
        raise ValueError("At least eight unordered dyads are required for four blocks.")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(canonical))
    n_outer_train = int(np.floor(0.70 * len(canonical)))
    n_validation = int(np.floor(0.15 * len(canonical)))
    n_context = int(np.floor(0.80 * n_outer_train))

    group_ids = np.empty(len(canonical), dtype=np.int8)
    group_ids[permutation[:n_context]] = 0
    group_ids[permutation[n_context:n_outer_train]] = 1
    group_ids[permutation[n_outer_train:n_outer_train + n_validation]] = 2
    group_ids[permutation[n_outer_train + n_validation:]] = 3

    assigned = group_ids[inverse]
    blocks = []
    for group in range(4):
        block = edges[assigned == group]
        block = block[np.lexsort((block[:, 1], block[:, 0]))]
        if not len(block):
            raise ValueError("Dyad partition produced an empty block.")
        blocks.append(block)
    context, *targets = blocks
    positive_splits = dict(zip(SPLITS, targets))

    assert_protocol(context, {s: (p, np.ones(len(p), dtype=np.int8))
                              for s, p in positive_splits.items()}, edges)
    return context, positive_splits

# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:229–240
#     message_set = {tuple(map(int, pair)) for pair in message}
#     positive_seen, negative_seen = set(), set()
#     for name, (pairs, labels) in datasets.items():
#         local = {tuple(map(int, pair)) for pair in pairs}
#         if len(local) != len(pairs):
#             raise AssertionError(f'Duplicate examples in {name}')
#         pos = {tuple(map(int, pair)) for pair in pairs[labels == 1]}
#         neg = local - pos
#         if message_set & pos or positive_seen & pos or negative_seen & neg:
#             raise AssertionError('Split overlap detected')
#         if not pos <= edges or neg & edges:
#             raise AssertionError('Invalid positive/negative labels')
# [SAU GÓP Ý] Kiểm tra cặp có hướng và dyad, chặn cả cạnh mục tiêu lẫn chiều ngược khỏi context.
def assert_protocol(context, splits_pairs_labels: Mapping, all_edges):
    """Raise AssertionError on ordered overlap, dyad leakage, or invalid labels."""
    observed = _edge_set(all_edges)
    context = _pairs(context)
    context_set = _edge_set(context)
    assert len(context_set) == len(context), "Repeated ordered context edge"
    assert context_set <= observed, "Context contains a non-observed edge"
    assert all(u != v for u, v in context_set), "Self loop in context"
    used_ordered = set(context_set)

    used_dyads = _dyads(context)
    all_target_positive = set()
    for split in SPLITS:
        assert split in splits_pairs_labels, f"Missing split {split}"
        pairs, labels = splits_pairs_labels[split]
        pairs = _pairs(pairs)
        labels = np.asarray(labels)
        assert labels.ndim == 1 and len(pairs) == len(labels), "Pair/label shape mismatch"
        assert np.all((labels == 0) | (labels == 1)), "Labels must be binary"
        ordered = _edge_set(pairs)
        assert len(ordered) == len(pairs), f"Repeated ordered pair in {split}"
        assert all(u >= 0 and v >= 0 and u != v for u, v in ordered), "Invalid pair"
        dyads = _dyads(pairs)
        assert not (ordered & used_ordered), f"Ordered pair overlap in {split}"
        assert not (dyads & used_dyads), f"Unordered dyad overlap in {split}"
        pos = _edge_set(pairs[labels == 1])
        neg = _edge_set(pairs[labels == 0])
        assert pos <= observed, f"False positive label in {split}"
        assert not (neg & observed), f"Observed edge labeled negative in {split}"

        assert not any((v, u) in observed for u, v in neg), "Negative has observed reverse edge"
        assert not (_dyads(pairs[labels == 0]) & _dyads(pairs[labels == 1])), "Contradictory dyad labels"
        all_target_positive.update(pos)
        used_ordered.update(ordered)
        used_dyads.update(dyads)
    assert context_set | all_target_positive == observed, "Observed edges not fully allocated"
    return True

def _neighbors(context, n):
    outgoing = [set() for _ in range(n)]
    incoming = [set() for _ in range(n)]
    for u, v in _pairs(context):
        outgoing[int(u)].add(int(v))
        incoming[int(v)].add(int(u))
    return outgoing, incoming

def _summary(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None,
                "zero_count": 0, "zero_fraction": None, "positive_count": 0,
                "positive_fraction": None}
    return {"count": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
            "q25": float(np.quantile(a, .25)), "q75": float(np.quantile(a, .75)),
            "zero_count": int(np.sum(a == 0)), "zero_fraction": float(np.mean(a == 0)),
            "positive_count": int(np.sum(a > 0)), "positive_fraction": float(np.mean(a > 0))}

# [BỔ SUNG SAU GÓP Ý] Ghi riêng kiểm tra rò rỉ theo cặp và thống kê đường hai bước từ context.
def audit_context(context, positive_splits, n, all_edges):
    """JSON-ready reciprocity and directed two-hop/CN availability audit."""
    context = _pairs(context)
    es = _edge_set(context)
    outgoing, incoming = _neighbors(context, n)
    result = {}
    for split in SPLITS:
        pairs = _pairs(positive_splits[split])
        reverse = sum((int(v), int(u)) in es for u, v in pairs)

        two_hop = [len(outgoing[u] & incoming[v]) for u, v in pairs]
        common_out = [len(outgoing[u] & outgoing[v]) for u, v in pairs]
        common_in = [len(incoming[u] & incoming[v]) for u, v in pairs]
        result[split] = {
            "n_positive_targets": len(pairs), "reverse_visible_count": int(reverse),
            "reverse_visible_fraction": reverse / len(pairs) if len(pairs) else None,
            "length2_path": _summary(two_hop),
            "positive_cn_statistics": {"directed_out_in": _summary(two_hop),
                                       "common_out_neighbors": _summary(common_out),
                                       "common_in_neighbors": _summary(common_in)},
        }
    all_es = _edge_set(all_edges)
    return {
        "n_nodes": int(n), "context_edges": len(context), "observed_edges": len(all_es),
        "splits": result,
        "controls": {
            "ordered_direction": "follower -> account; reverse edges are distinct observations",
            "dyad_blocking": "Both directions of an unordered dyad are assigned to one block",
            "context": "80% of 70% outer-training dyads; frozen for every split and profile",
            "target_splits": "20% of outer-training dyads, then outer validation/test 15%/15%",
            "target_edges_removed": "All training/validation/test positive targets absent from context",
            "reverse_clue": "Every target reverse edge is also absent from context",
            "directed_cn_definition": "CN(u,v) = |out_context(u) intersect in_context(v)|",
            "negative_truth": "Exclude ALL observed ordered edges AND their reverse dyads",
            "hard_selection": "Context topology/text only; full observed edges used only as exclusion mask",
            "temporal_limitation": "Random snapshot holdout does not establish future-link prediction",
            "transductive_text_limitation": "User text covers full scope; no temporal text cutoff is claimed",
        },
    }

SPLITS = ("train", "validation", "test")
PROFILES = ("random", "joint_matched")

MATCH_SCALES = {"log1p_target_in_degree": 1.0,
                "log1p_two_hop_paths": 1.0, "text_cosine": 0.15}

def sampler_pairs(values):
    values = np.asarray(values, dtype=np.int64)
    if not values.size:
        return np.empty((0, 2), dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Pairs must have shape (n, 2).")
    return values

def _edges(values):
    return set(map(tuple, sampler_pairs(values).tolist()))

def sampler_dyads(values):
    return {(min(u, v), max(u, v)) for u, v in _edges(values)}

def assert_robust_protocol(context, datasets, edges):
    """Cho phép âm đảo chiều cùng block; cấm rò rỉ ordered edge lẫn dyad.

    Nếu u→v là cạnh dương một chiều của split thì v→u phải là mẫu âm trong
    chính split đó. Cả hai đều bị ẩn khỏi context. Cặp có hai chiều quan sát
    đều mang nhãn dương; không được tự biến một chiều của nó thành nhãn âm.
    """
    observed = _edges(edges)
    context = sampler_pairs(context)
    seen_ordered = _edges(context)
    assert len(seen_ordered) == len(context), "Repeated context edge"
    assert seen_ordered <= observed, "Unobserved context edge"
    assert all(u >= 0 and v >= 0 and u != v for u, v in seen_ordered), "Invalid context edge"
    seen_dyads = sampler_dyads(context)
    all_positive = set()
    for split in SPLITS:
        assert split in datasets, f"Missing {split}"
        pairs, y = datasets[split]
        pairs, y = sampler_pairs(pairs), np.asarray(y)
        assert y.ndim == 1 and len(y) == len(pairs), "Pair/label shape mismatch"
        assert np.all((y == 0) | (y == 1)), "Labels must be binary"
        ordered = _edges(pairs)
        assert len(ordered) == len(pairs), f"Repeated ordered pair in {split}"
        assert all(u >= 0 and v >= 0 and u != v for u, v in ordered), "Invalid target pair"
        assert not (ordered & seen_ordered), f"Ordered overlap in {split}"
        dyads = sampler_dyads(pairs)
        assert not (dyads & seen_dyads), f"Dyad overlap in {split}"
        pos, neg = _edges(pairs[y == 1]), _edges(pairs[y == 0])
        assert pos <= observed, f"False positive labels in {split}"
        assert not (neg & observed), f"Observed edge labeled negative in {split}"

        expected_reverse = {(v, u) for u, v in pos if (v, u) not in observed}
        reverse_neg = {(u, v) for u, v in neg if (v, u) in observed}
        assert reverse_neg == expected_reverse, f"Missing/wrong reverse-negative allocation in {split}"

        absent = neg - reverse_neg
        assert len(sampler_dyads(list(absent))) == len(absent), f"Duplicate absent dyad in {split}"
        assert not (sampler_dyads(list(absent)) & sampler_dyads(list(pos))), f"Contradictory absent dyad in {split}"

        assert all((v, u) not in observed or (v, u) in pos for u, v in pos), "Reciprocal positive split apart"
        all_positive.update(pos)
        seen_ordered.update(ordered)
        seen_dyads.update(dyads)
    assert _edges(context) | all_positive == observed, "Observed edges not fully allocated"
    return True

def sampler_summary(values):
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "mean": float(a.mean()) if len(a) else None,
            "median": float(np.median(a)) if len(a) else None,
            "max": float(a.max()) if len(a) else None}

# Tạo cặp dương/âm matched và random; thêm âm đảo chiều hợp lệ.
# [LOGIC] build_profiles
# Đầu vào: context, các cạnh dương và text; graph đầy đủ chỉ làm đáp án/loại âm không hợp lệ.
# Mỗi dương có một âm absent-dyad; thêm chiều ngược làm âm nếu chiều đó chưa quan sát.
# joint_matched tìm âm cùng nguồn và gần về cấu trúc/text; random là bộ đối chứng.
# Đầu ra profiles[profile][split]=(pairs,labels) và metadata để truy lại từng lần ghép.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:212–214
#     negative_count = sum(len(positives[key]) for key in ('train', 'validation', 'test'))
#     negatives = sample_negatives(n, negative_count, edges, rng)
#     negatives = np.array(negatives, dtype=np.int32)[rng.permutation(negative_count)]
# [SAU GÓP Ý] Lấy âm gần mẫu dương theo nguồn, đường hai bước, bậc vào và cosine. Thêm âm đảo chiều hợp lệ; giữ random làm đối chứng.
def build_profiles(n, edges, context, positives, text, seed):
    """Trả ``(profiles, metadata)``; mọi nonedge được chọn chỉ một dyad.

    ``profiles[profile][split] = (pairs, labels)``. Train/val chỉ phụ thuộc
    các block trước đó, nên việc thay đổi/thứ tự test không thay mẫu train/val.
    Quy tắc matching cố định: cùng source; ưu tiên trạng thái 2-hop bằng nhau;
    sau đó gần nhất theo log(in-degree), log(path count), cosine cùng lúc.
    Chỉ full observed graph dùng để loại nhãn âm giả và tạo âm đảo chiều.
    """
    edges, context = sampler_pairs(edges), sampler_pairs(context)
    if n < 2 or not 0 <= int(seed) < 2**32:
        raise ValueError("Invalid number of nodes or seed")
    if any(np.any(a < 0) or np.any(a >= n) for a in (edges, context)):
        raise ValueError("Node id outside [0,n)")
    x = np.asarray(text, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != n or not np.isfinite(x).all():
        raise ValueError("Text vectors must be finite, aligned with all n nodes")

    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 0):
        raise ValueError("Every node needs a nonzero text embedding")
    x = x / norms[:, None]
    observed = _edges(edges)
    pos = {s: sampler_pairs(positives[s]) for s in SPLITS}

    initial = {}
    for s in SPLITS:
        reverse = np.asarray([(v, u) for u, v in pos[s] if (int(v), int(u)) not in observed], dtype=np.int64).reshape(-1, 2)
        initial[s] = (np.vstack([pos[s], reverse]),
                      np.r_[np.ones(len(pos[s]), np.int8), np.zeros(len(reverse), np.int8)])
    assert_robust_protocol(context, initial, edges)

    adjacency = sparse.csr_matrix((np.ones(len(context), np.int32),
        (context[:, 0], context[:, 1])), shape=(n, n))
    two_hop = (adjacency @ adjacency).tocsr()
    in_degree = np.asarray(adjacency.sum(axis=0)).ravel().astype(np.float32)
    log_degree = np.log1p(in_degree)

    cosine = np.clip(x @ x.T, -1., 1.)

    blocked = np.zeros((n, n), dtype=bool)
    blocked[edges[:, 0], edges[:, 1]] = True
    blocked[edges[:, 1], edges[:, 0]] = True
    np.fill_diagonal(blocked, True)

    required = 2 * sum(len(p) for p in pos.values())
    available = n * (n - 1) // 2 - len(sampler_dyads(edges))
    if required > available:
        raise ValueError(f"Need {required} globally distinct absent dyads; only {available} available")
    profiles = {name: {} for name in PROFILES}
    matches, split_stats = [], {}

    for split_id, split in enumerate(SPLITS):
        positive = pos[split]
        reverse = initial[split][0][len(positive):]
        split_stats[split] = {"positive": len(positive), "reverse_negative": len(reverse)}
        for profile_id, profile in enumerate(PROFILES):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), split_id, profile_id, 3107]))
            selected = []

            # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:179–195
            # def sample_negatives(n, count, forbidden, rng):
            #     """Lấy các cặp node khác nhau chưa thấy liên kết, không trùng cạnh dương đã biết."""
            #     if count > n * (n - 1) // 2 - len(forbidden):
            #         raise ValueError('Not enough distinct nonedges for requested negative samples')
            #     negatives = set()
            #     while len(negatives) < count:
            #         draws = rng.integers(0, n, size=(max(64, (count - len(negatives)) * 2), 2))
            #         for a, b in draws:
            #             a, b = int(a), int(b)
            #             if a == b:
            #                 continue
            #             pair = canonical(a, b)
            #             if pair not in forbidden:
            #                 negatives.add(pair)
            #                 if len(negatives) == count:
            #                     break
            #     return sorted(negatives)
            # [SAU GÓP Ý] Đối chứng random lấy cặp có hướng trên dyad chưa có liên kết quan sát; nhánh dưới dựng bộ âm ghép.
            if profile == "random":

                while len(selected) < len(positive):
                    for u, v in rng.integers(0, n, size=(max(256, 2*(len(positive)-len(selected))), 2)):
                        u, v = int(u), int(v)
                        if blocked[u, v]:
                            continue
                        blocked[u, v] = blocked[v, u] = True
                        selected.append((u, v))
                        if len(selected) == len(positive):
                            break
            else:

                cached_source = None
                for u0, v0 in positive:
                    u, v = int(u0), int(v0)
                    if cached_source != u:
                        paths = two_hop.getrow(u).toarray().ravel()
                        log_paths = np.log1p(paths)
                        cached_source = u
                    eligible = np.flatnonzero(~blocked[u])
                    if not len(eligible):
                        raise ValueError(f"No absent-dyad target remains for source {u} in {split}")

                    same_status = (paths[eligible] > 0) == (paths[v] > 0)
                    fallback = not bool(same_status.any())
                    candidates = eligible if fallback else eligible[same_status]

                    distances = ((log_degree[candidates]-log_degree[v]) / MATCH_SCALES["log1p_target_in_degree"])**2
                    distances += ((log_paths[candidates]-log_paths[v]) / MATCH_SCALES["log1p_two_hop_paths"])**2
                    distances += ((cosine[u, candidates]-cosine[u, v]) / MATCH_SCALES["text_cosine"])**2

                    best = np.flatnonzero(distances == distances.min())
                    at = int(rng.choice(best))
                    target = int(candidates[at])
                    blocked[u, target] = blocked[target, u] = True
                    selected.append((u, target))

                    matches.append({"split": split, "source": u, "positive_target": v,
                        "negative_target": target, "positive_two_hop": int(paths[v]),
                        "negative_two_hop": int(paths[target]),
                        "positive_target_in_degree": int(in_degree[v]),
                        "negative_target_in_degree": int(in_degree[target]),
                        "positive_cosine": float(cosine[u, v]),
                        "negative_cosine": float(cosine[u, target]),
                        "same_two_hop_status": not fallback,
                        "same_status_pool_exhausted_fallback": fallback,
                        "fixed_scaled_squared_distance": float(distances[at])})

            absent = np.asarray(selected, np.int64).reshape(-1, 2)
            pairs = np.vstack([positive, absent, reverse])
            labels = np.r_[np.ones(len(positive), np.int8), np.zeros(len(absent)+len(reverse), np.int8)]
            shuffle = np.random.default_rng(np.random.SeedSequence([int(seed), split_id, profile_id, 6199])).permutation(len(pairs))
            profiles[profile][split] = pairs[shuffle], labels[shuffle]
    for datasets in profiles.values():
        assert_robust_protocol(context, datasets, edges)

    absent_groups = []
    for profile in PROFILES:
        for split in SPLITS:
            pairs, y = profiles[profile][split]
            absent = [(int(u), int(v)) for (u, v), label in zip(pairs, y)
                      if label == 0 and (int(v), int(u)) not in observed]
            absent_groups.append(sampler_dyads(absent))
    total = set()
    for group in absent_groups:
        assert not (group & total), "Absent dyad reused across profile/split"
        total.update(group)

    summaries = {}
    for split in SPLITS:
        selected = [m for m in matches if m["split"] == split]
        summaries[split] = {"matched_pairs": len(selected),
            "same_status_fallback_count": sum(m["same_status_pool_exhausted_fallback"] for m in selected),
            "distance": sampler_summary([m["fixed_scaled_squared_distance"] for m in selected]),
            "absolute_cosine_gap": sampler_summary([abs(m["positive_cosine"]-m["negative_cosine"]) for m in selected]),
            "absolute_log1p_degree_gap": sampler_summary([abs(np.log1p(m["positive_target_in_degree"])-np.log1p(m["negative_target_in_degree"])) for m in selected])}

    metadata = {"seed": int(seed), "profiles": list(PROFILES), "split_counts": split_stats,
        "absent_negative_ratio_to_positive": 1,
        "reverse_negatives": "All one-way target positives add their absent reverse in the SAME split",
        "joint_matching": "Exact source, prefer same zero/nonzero directed two-hop status, minimize fixed standardized distance jointly over target in-degree, two-hop count and text cosine",
        "fixed_scales_not_fit_on_labels": MATCH_SCALES.copy(),
        "match_summaries": summaries, "matches": matches,
        "absent_dyads_unique_across_profiles_and_splits": True,
        "selection_scope": "Context/text determine all features; full observed graph only validates labels, excludes observed dyads and supplies reverse negatives",
        "no_claim_of_perfect_matching": True,
        "temporal_text_window_verified": False}
    return profiles, metadata

ROOT = Path(__file__).resolve().parent.parent
BASE_VERSION = 'directed-dyad-blocked-hard-negative-sage-v1'

S_NAMES = ['directed_two_hop_paths', 'directed_two_hop_jaccard',
           'directed_two_hop_adamic_adar', 'preferential_attachment_out_in',
           'directed_two_hop_resource_allocation', 'source_out_degree', 'target_in_degree']
T_NAMES = ['sbert_cosine', 'both_have_text', 'one_has_text']
LOG_PATH = None

def log(text):
    line=f'[{time.strftime("%H:%M:%S")}] {text}'
    print(line, flush=True)
    if LOG_PATH is not None:
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(line + '\n')

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def write_csv(path, records, fields=None):
    records = list(records)
    fields = fields or (list(records[0]) if records else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    s = path.stat()
    return {'path': str(path.resolve()), 'sha256': h.hexdigest(), 'bytes': s.st_size,
            'modified_ns': s.st_mtime_ns}

# Nạp vector văn bản sẵn có; kiểm tra đúng nguồn, thứ tự tài khoản và số chiều.
# [LOGIC] load_frozen_text
# Đầu vào: các tài sản SBERT đã có và danh sách tài khoản/văn bản hiện tại.
# Kiểm hash, nội dung và thứ tự hàng trước khi nạp vector (n_tài_khoản,384).
# Vì sao: vector đúng kích thước nhưng gán nhầm tài khoản vẫn làm đặc trưng sai.
# Đầu ra là vector dùng chung ba seed; kiểm tra này chưa xác minh cutoff thời gian văn bản.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:310–311
#         cache_dir = os.environ.get('BLUESKY_CACHE_DIR', str(HERE.parent / 'models_cache'))
#         self.sbert_embedding, self.text_metadata = build_sbert_embeddings(texts, cache_dir, log)
# [SAU GÓP Ý] Tái dùng vector SBERT đã lưu sau khi đối chiếu nguồn, thứ tự tài khoản và nội dung.
def load_frozen_text(midterm, handles, texts, users_hash):
    """Chỉ tái dùng SBERT độc lập nhãn; tuyệt đối không dùng graph embedding cũ.

    Kiểm tra hash bảng nguồn, mapping và từng chuỗi đã cap trước khi tái dùng.
    Dù hợp lệ theo snapshot, thời điểm bài đăng vẫn chưa được audit ở bước này.
    """
    folder = midterm / 'results' / 'seed42'
    if any(not text.strip() for text in texts):
        raise ValueError('This fixed-cohort experiment requires nonempty text for every user')

    manifest = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
    if not any(s['sha256'] == users_hash for s in manifest['sources']):
        raise ValueError('Text source hash differs from the frozen SBERT run')
    nodes = read_csv(folder / 'prepared' / 'nodes.csv')
    if [r['handle'] for r in nodes] != handles:
        raise ValueError('SBERT node order differs from current node mapping')
    csv.field_size_limit(10_000_000)
    docs = read_csv(folder / 'prepared' / 'users_text.csv')

    if [r['handle'] for r in docs] != handles or [r['combined_text'] for r in docs] != texts:
        raise ValueError('Frozen SBERT documents differ from current capped text')
    path = folder / 'models' / 'text_embeddings.npy'
    values = np.load(path, allow_pickle=False)
    if values.shape != (len(handles), 384) or not np.isfinite(values).all():
        raise ValueError('Invalid frozen SBERT vectors')
    np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1., atol=2e-6)
    metadata = json.loads((folder / 'models' / 'embedding_metadata.json').read_text(encoding='utf-8'))['text']

    if metadata.get('uses_edge_labels') is not False:
        raise ValueError('Text provenance does not establish an encoder independent of edge labels')
    return values.astype(np.float32), {'source': fingerprint(path), 'metadata': metadata,
             'mapping_and_documents_verified': True, 'temporal_window_verified': False}

# ĐỌC THỨ TƯ: biến mỗi cặp u→v thành các nhóm đặc trưng S7, E64, T3.
# [LOGIC] Features
# Đầu vào: context và vector đồ thị/văn bản. Lớp này chuẩn bị các dấu hiệu, không học nhãn.
# Một cặp u→v sẽ thành S7 cấu trúc, E64 từ walk và T3 từ text; ghép đủ là Fusion74.
# Cùng một quy tắc được áp dụng cho dương và âm, cho train và test.
class Features:
    """Đặc trưng có hướng: quan hệ u→v dùng N_out(u) giao N_in(v).

    Hai embedding source/target khác vai trò nên product/absdiff không còn đối xứng.
    Khác bản 74 chiều giữa kỳ: ý nghĩa S và encoder graph đã đổi, phải chạy lại.
    """
    # [LOGIC] Features.__init__
    # Tạo out[u] là các tài khoản u follow và inc[v] là những tài khoản follow v.
    # Các tập và bậc chỉ lấy từ context; các cạnh mục tiêu không được đưa lại vào đây.
    def __init__(self, n, context, source_vectors, target_vectors, text_vectors):

        # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:289–293
        #         self.neighbors = [set() for _ in range(n)]
        #         for a, b in message_edges:
        #             self.neighbors[int(a)].add(int(b))
        #             self.neighbors[int(b)].add(int(a))
        #         self.degree = np.array([len(items) for items in self.neighbors], dtype=np.float32)
        # [SAU GÓP Ý] Tách hàng xóm theo chiều đi và chiều đến, thay danh sách láng giềng đối xứng.
        self.out = [set() for _ in range(n)]
        self.inc = [set() for _ in range(n)]
        for u, v in context:
            self.out[int(u)].add(int(v))
            self.inc[int(v)].add(int(u))
        self.dout = np.array([len(s) for s in self.out], np.float32)
        self.din = np.array([len(s) for s in self.inc], np.float32)
        self.total = self.dout + self.din
        self.source = source_vectors
        self.target = target_vectors
        self.text = text_vectors

    # Đầu vào: danh sách cặp. Đầu ra: các ma trận đặc trưng, có Fusion74.
    # [LOGIC] Features.transform
    # Đầu vào pairs có m hàng [u,v]; đầu ra mỗi nhóm đặc trưng có đúng m hàng tương ứng.
    # out[u] giao inc[v] là các nút w tạo đường u→w→v, không phải cạnh mục tiêu trực tiếp.
    # Cặp có hướng dùng source[u],target[v]; text cosine riêng thì đối xứng.
    # Hàm không nhận labels: nó tạo dấu hiệu, không đọc đáp án để điền đặc trưng.
    def transform(self, pairs):
        s = np.zeros((len(pairs), 7), np.float32)
        for i, (u, v) in enumerate(pairs):
            u, v = int(u), int(v)
            # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:318–324
            #             common = self.neighbors[a] & self.neighbors[b]
            #             cn = len(common)
            #             da, db = float(self.degree[a]), float(self.degree[b])
            #             denominator = da + db - cn
            #             structure[i] = [cn, cn / denominator if denominator else 0,
            #                             sum(self.inverse_log[c] for c in common), da * db,
            #                             sum(self.inverse_degree[c] for c in common), min(da, db), max(da, db)]
            # [SAU GÓP Ý] Đếm đường u→w→v; hai cột bậc cuối là bậc ra của u và bậc vào của v.
            common = self.out[u] & self.inc[v]
            count = len(common)
            union = len(self.out[u] | self.inc[v])

            s[i] = [count, count / union if union else 0.,
                    sum(1 / math.log(float(self.total[w])) for w in common),
                    self.dout[u] * self.din[v], sum(1 / float(self.total[w]) for w in common),
                    self.dout[u], self.din[v]]
        u, v = pairs[:, 0], pairs[:, 1]

        # Hai phép toán mỗi phép cho32cột: nhân từng chiều và chênh lệch tuyệt đối; nối thành64cột.
        # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:326–330
        #         a, b = pairs[:, 0], pairs[:, 1]
        #         # Node2Vec latent: Tích Hadamard + Trị tuyệt đối hiệu (64 chiều)
        #         product = self.embedding[a] * self.embedding[b]
        #         difference = np.abs(self.embedding[a] - self.embedding[b])
        #         latent = np.concatenate([product, difference], axis=1)
        # [SAU GÓP Ý] Vẫn ghép tích từng chiều và độ lệch tuyệt đối; hai đầu lấy vector theo vai trò nguồn và đích.
        e = np.hstack([self.source[u] * self.target[v], np.abs(self.source[u] - self.target[v])])

        # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:332–336
        #         # Sentence-BERT Cosine Similarity
        #         cosine = (self.sbert_embedding[a] * self.sbert_embedding[b]).sum(axis=1).astype(np.float32)
        #         both = self.present[a] & self.present[b]
        #         one = self.present[a] ^ self.present[b]
        #         text = np.column_stack([cosine, both, one]).astype(np.float32)
        # [SAU GÓP Ý] Mỗi tài khoản trong cohort có vector text đã xác thực, nên hai cột cờ được ghi cố định 1 và 0.
        t = np.column_stack([(self.text[u] * self.text[v]).sum(1), np.ones(len(pairs)), np.zeros(len(pairs))]).astype(np.float32)

        return {'structure': s, 'embedding': e, 'text': t,
                'structure_embedding': np.hstack([s,e]), 'structure_text': np.hstack([s,t]),
                'embedding_text': np.hstack([e,t]), 'fusion': np.hstack([s,e,t])}

# Chọn ngưỡng F1 tốt nhất từ validation, giữ cố định khi chấm test.
# [LOGIC] best_threshold
# Nhận nhãn và điểm VALIDATION, thử các ngưỡng và giữ ngưỡng cho F1 cao nhất.
# Ngưỡng chỉ đổi cách điểm thành0/1, không học thêm trọng số và không thay thứ tự điểm.
# Giữ ngưỡng này khi chấm test; AP/AUC không cần ngưỡng.
def best_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    return float(thresholds[int(np.argmax(f))])

# Đối chiếu nhãn thật và điểm để tính AP/AUC/precision/recall/F1.
# [LOGIC] metric
# Đầu vào y là đáp án, scores là điểm; dùng score>=threshold để tạo dự đoán0/1.
# Đếm TP/FP/TN/FN rồi tính precision/recall/F1; AP/AUC được tính từ điểm liên tục.
# Đây là bước CHẤM, không gọi fit hoặc chỉnh trọng số. AP không phải accuracy.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:355–357
#     precision, recall, _ = precision_recall_curve(labels, scores)
#     prediction = scores >= threshold
#     tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:360–362
#             'roc_auc': float(roc_auc_score(labels, scores)),
#             'average_precision': float(average_precision_score(labels, scores)),
#             'pr_auc_trapezoid': float(auc(recall, precision)),
# [SAU GÓP Ý] Tính TP/FP/TN/FN trực tiếp từ nhãn và điểm tại ngưỡng, lưu AP và ROC-AUC. PR-AUC hình thang là cột của bản giữa kỳ.
def metric(y, scores, threshold):
    pred = scores >= threshold
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    return {'n_pairs': len(y), 'n_positive': int(y.sum()), 'n_negative': int((y == 0).sum()),
            'roc_auc': float(roc_auc_score(y, scores)), 'average_precision': float(average_precision_score(y, scores)),
            'precision': tp / (tp+fp) if tp+fp else 0., 'recall': tp / (tp+fn) if tp+fn else 0.,
            'f1': 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            'threshold_from_validation': float(threshold), 'true_positive': tp, 'false_positive': fp,
            'true_negative': tn, 'false_negative': fn}

# Học LR/RF trên train; chọn cấu hình bằng AP validation.
# [LOGIC] train_classifiers
# Đầu vào: bảng đặc trưng và đáp án train/validation. Mỗi model chọn một nhóm cột.
# Thử từng cấu hình: fit train → chấm validation → tính AP → giữ AP cao nhất.
# Vì sao cần validation: chọn cấu hình mà chưa nhìn kết quả test.
# Đầu ra: model đã chọn và tuning; không fit lại theo từng profile test.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:378–382
#     specs = [('Structural_LR', 'structure', 'lr'), ('Structural_RF', 'structure', 'rf'),
#              ('Node2Vec_LR', 'embedding', 'lr'), ('Structure_Node2Vec_RF', 'structure_embedding', 'rf')]
#     if has_text:
#         specs += [('Structure_Text_RF', 'structure_text', 'rf'),
#                   ('Node2Vec_Text_RF', 'embedding_text', 'rf'), ('Fusion_RF', 'fusion', 'rf')]
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:396–398
#             model.fit(train_x[group], train_y)
#             score = model.predict_proba(valid_x[group])[:, 1]
#             ap = float(average_precision_score(valid_y, score))
# [SAU GÓP Ý] Đổi embedding đầu vào của các mô hình LR/RF từ Node2Vec sang DirectedWalk. AP validation vẫn chọn cấu hình.
def train_classifiers(features, labels, seed, jobs):
    specs = [('Structural_LR','structure','lr'), ('Structural_RF','structure','rf'),
             ('DirectedWalk_LR','embedding','lr'), ('Structure_DirectedWalk_RF','structure_embedding','rf'),
             ('Structure_Text_RF','structure_text','rf'), ('DirectedWalk_Text_RF','embedding_text','rf'),
             ('Fusion_RF','fusion','rf')]
    fitted = {}
    tuning = []
    for name, group, kind in specs:
        best = None

        for value in ([.1,1.,10.] if kind == 'lr' else [2,8]):
            if kind == 'lr':

                clf = make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=1500, random_state=seed))
            else:
                clf = RandomForestClassifier(n_estimators=160,max_depth=16,max_features='sqrt',
                         min_samples_leaf=value,random_state=seed,n_jobs=jobs)
            # Học quy luật từ X_train và y_train. Không đưa y_validation hoặc y_test vào fit.
            clf.fit(features['train'][group], labels['train'])
            score = clf.predict_proba(features['validation'][group])[:,1]
            # Đây là điểm chọn cấu hình trên validation; không phải điểm test cuối cùng.
            ap = float(average_precision_score(labels['validation'], score))
            tuning.append({'model':name,'parameter':value,'validation_ap':ap})

            if best is None or ap > best[0]:
                best = (ap, clf, value)
        fitted[name]={'model':best[1], 'group':group, 'setting':best[2], 'validation_ap':best[0]}
    return fitted,tuning

# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:416–422
#     for i, name in enumerate(
#             ['Common_Neighbors', 'Jaccard', 'Adamic_Adar', 'Preferential_Attachment', 'Resource_Allocation']):
#         predictions[name] = features['structure'][:, i]
#     if has_text:
#         predictions['Text_SBERT'] = features['text'][:, 0]
#     for name, fitted in learned.items():
#         predictions[name] = fitted['model'].predict_proba(features[fitted['group']])[:, 1]
# [SAU GÓP Ý] Dùng các biến cấu trúc có hướng và thêm đối chứng cạnh ngược. Điểm Random vẫn băm cặp và seed.
def predict(features, pairs, learned, seed, context_set):

    u,v = pairs[:,0].astype(np.uint64),pairs[:,1].astype(np.uint64)
    h = (u*np.uint64(0x9E3779B185EBCA87)) ^ (v*np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed)
    h ^= h >> np.uint64(33)
    h *= np.uint64(18397679294719823053)
    h ^= h >> np.uint64(33)
    result={'Random':(h>>np.uint64(11)).astype(float)/(2**53)}
    for i,name in enumerate(['Directed_TwoHop','Directed_Jaccard','Directed_AdamicAdar','PA_OutIn','Directed_RA']):
        result[name]=features['structure'][:,i]
    result['Text_SBERT']=features['text'][:,0]

    result['Reverse_Edge_Control']=np.array([float((int(b),int(a)) in context_set) for a,b in pairs])
    for name, item in learned.items():
        result[name] = item['model'].predict_proba(features[item['group']])[:, 1]
    return result

def save_pairs(path, pairs, labels=None):
    rows=({'u':int(u),'v':int(v),**({'label':int(labels[i])} if labels is not None else {})}
          for i,(u,v) in enumerate(pairs))
    write_csv(path,rows,['u','v','label'] if labels is not None else ['u','v'])

def ranking_pairs(value, n: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.int64)
    if result.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if result.ndim != 2 or result.shape[1] != 2:
        raise ValueError(f"{name} must have shape (number_of_pairs, 2)")
    if np.any(result < 0) or np.any(result >= n):
        raise ValueError(f"{name} contains an out-of-range node")
    if np.any(result[:, 0] == result[:, 1]):
        raise ValueError(f"{name} contains a self loop")
    return result

# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:429–436
#     targets = defaultdict(set)
#     for a, b in test_pairs[test_labels == 1]:
#         targets[int(a)].add(int(b))
#         targets[int(b)].add(int(a))
#     rng = np.random.default_rng(seed + 400)
#     users = sorted(targets)
#     if len(users) > max_users:
#         users = sorted(map(int, rng.choice(users, size=max_users, replace=False)))
# [SAU GÓP Ý] Mỗi truy vấn cố định tài khoản nguồn. Hai bộ ứng viên dùng tỷ lệ âm:dương 10:1 và 100:1 làm mục tiêu.
def build_ranking_candidates(n, edges, context, positives, seed, ratios=(10, 100),
                             forbidden_pairs=None):
    """Tạo ứng viên cho từng SOURCE có ít nhất một cạnh test dương.

    Mỗi query chứa toàn bộ đích dương của source trong TEST. Âm thường được lấy
    đều không hoàn lại từ các dyad không quan sát ở cả hai chiều. Nếu một cạnh
    test dương có cạnh ngược không tồn tại, chiều ngược đó cũng được đưa vào
    query tương ứng khi source của chiều ngược có ít nhất một test dương.

    Không đưa cạnh context/train/validation hoặc cạnh ngược của chúng vào ứng
    viên. Vì vậy hướng của một cạnh ngoài test không thành đáp án tắt trong
    phép xếp hạng. Ứng viên tỷ lệ nhỏ là tập con của ứng viên tỷ lệ lớn.

    Tỷ lệ là mục tiêu N_âm = ratio * N_dương của mỗi query. Khi thiếu đích hợp
    lệ, dùng toàn bộ đích hợp lệ và ghi shortfall, không lặp mẫu để đủ số.
    Nếu các âm đảo chiều bắt buộc đã vượt mục tiêu, giữ tất cả và ghi excess.
    Thứ tự ứng viên được xáo độc lập nhãn bằng seed; điểm bằng nhau được xử lý
    theo thứ tự cố định này ở evaluate_ranking.

    forbidden_pairs phải gồm các cặp thực tế đã dùng train/validation, kể cả
    âm lấy mẫu. Chặn toàn bộ dyad của chúng để ranking không kiểm tra lại một
    cặp âm mô hình đã được học hoặc được dùng chọn cấu hình/ngưỡng.
    """
    if int(n) != n or n < 2:
        raise ValueError("n must be an integer >= 2")
    if int(seed) != seed or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    ratios = sorted(set(ratios))
    if not ratios or any(int(r) != r or r < 1 for r in ratios):
        raise ValueError("ratios must contain positive integers")
    ratios = [int(r) for r in ratios]

    observed_array = ranking_pairs(edges, n, "edges")
    context_array = ranking_pairs(context, n, "context")
    observed = set(map(tuple, observed_array.tolist()))
    if len(observed) != len(observed_array):
        raise ValueError("edges contains repeated ordered pairs")
    if not set(map(tuple, context_array.tolist())) <= observed:
        raise ValueError("context contains a non-observed edge")
    blocks = {name: ranking_pairs(positives[name], n, name)
              for name in ("train", "validation", "test")}

    seen_dyads = {(min(u, v), max(u, v)) for u, v in context_array.tolist()}
    allocated = set(map(tuple, context_array.tolist()))
    for name, block in blocks.items():
        ordered = set(map(tuple, block.tolist()))
        dyads = {(min(u, v), max(u, v)) for u, v in ordered}
        if len(ordered) != len(block) or not ordered <= observed:
            raise ValueError(f"{name} contains duplicate or non-observed positives")
        if seen_dyads & dyads:
            raise ValueError(f"{name} dyads overlap earlier blocks")
        seen_dyads |= dyads
        allocated |= ordered
    if allocated != observed:
        raise ValueError("context and positive splits must allocate every observed edge")

    forbidden = ranking_pairs([] if forbidden_pairs is None else forbidden_pairs,
                       n, "forbidden_pairs")
    forbidden_dyads = {(min(u, v), max(u, v)) for u, v in forbidden.tolist()}
    test_dyads = {(min(u, v), max(u, v)) for u, v in blocks["test"].tolist()}
    if forbidden_dyads & test_dyads:
        raise ValueError("forbidden_pairs must not include a test-positive dyad")

    test_by_source = defaultdict(set)
    for u, v in blocks["test"].tolist():
        test_by_source[u].add(v)
    if not test_by_source:
        raise ValueError("At least one test positive is required")

    mandatory_by_source = defaultdict(set)
    for u, v in blocks["test"].tolist():
        if (v, u) not in observed and v in test_by_source:
            mandatory_by_source[v].add(u)

    blocked_by_source = defaultdict(set)
    for u, v in observed:
        blocked_by_source[u].add(v)
        blocked_by_source[v].add(u)
    for u, v in forbidden_dyads:
        blocked_by_source[u].add(v)
        blocked_by_source[v].add(u)

    collected = {r: {"pairs": [], "labels": [], "query_ids": [], "kind": []}
                 for r in ratios}
    query_stats = []

    for source in sorted(test_by_source):
        positive = np.array(sorted(test_by_source[source]), dtype=np.int64)
        mandatory = np.array(sorted(mandatory_by_source[source]), dtype=np.int64)
        allowed = np.ones(n, dtype=bool)
        allowed[source] = False
        if blocked_by_source[source]:
            allowed[np.fromiter(blocked_by_source[source], dtype=np.int64)] = False
        pool = np.flatnonzero(allowed)

        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(source), 7131]))
        pool = pool[rng.permutation(len(pool))]

        priority = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(source), 9817])
        ).random(n)

        for ratio in ratios:

            desired = ratio * len(positive)
            take = min(max(0, desired - len(mandatory)), len(pool))
            negative = np.concatenate([mandatory, pool[:take]])
            target = np.concatenate([positive, negative])
            labels = np.r_[np.ones(len(positive), dtype=np.int8),
                           np.zeros(len(negative), dtype=np.int8)]
            kind = np.array(["positive"] * len(positive) +
                            ["reverse_test"] * len(mandatory) +
                            ["absent_dyad"] * take, dtype="U12")

            order = np.argsort(priority[target], kind="stable")
            item = collected[ratio]
            item["pairs"].append(np.column_stack([
                np.full(len(target), source, dtype=np.int64), target
            ])[order])
            item["labels"].append(labels[order])
            item["query_ids"].append(np.full(len(target), source, dtype=np.int64))
            item["kind"].append(kind[order])

            query_stats.append({
                "ratio": ratio, "source": int(source), "n_positive": len(positive),
                "requested_negatives": desired, "actual_negatives": len(negative),
                "mandatory_reverse_negatives": len(mandatory),
                "available_absent_dyad_negatives": len(pool),
                "shortfall": max(0, desired - len(negative)),
                "excess_from_mandatory": max(0, len(mandatory) - desired),
            })

    profiles = {}
    for ratio, item in collected.items():
        profiles[f"ratio{ratio}"] = {key: np.concatenate(value, axis=0)
                                     for key, value in item.items()}
    metadata = {
        "seed": int(seed), "ratios": ratios, "query_unit": "test-positive source node",
        "n_queries": len(test_by_source), "query_stats": query_stats,
        "tie_rule": "stable order after label-independent seeded candidate shuffle",
        "precision_denominator": "min(k, number_of_candidates_in_query)",
        "nested_negative_samples": True, "selection_uses_test_scores": False,
        "observed_non_test_dyads_excluded": True,
        "forbidden_train_validation_pairs_supplied": forbidden_pairs is not None,
        "n_forbidden_ordered_pairs": len(set(map(tuple, forbidden.tolist()))),
        "n_forbidden_dyads": len(forbidden_dyads),
        "sampled_train_validation_negative_dyads_excluded": forbidden_pairs is not None,
        "negative_assumption": "Unobserved ordered edge in this snapshot, not verified never-follow",
        "reverse_negative_rule": "Absent reverse of a test positive, only in eligible source queries",
    }
    return profiles, metadata

# Xếp ứng viên theo từng tài khoản nguồn rồi tính MRR và top-K.
# [LOGIC] evaluate_ranking
# Đầu vào: nhãn, điểm và ID tài khoản nguồn của cùng một bộ ứng viên.
# Nhóm theo nguồn, xếp điểm giảm dần, tính MRR/P@K/R@K/nDCG@K từng nguồn rồi lấy mean.
# Mỗi nguồn có trọng số như nhau; ranking không cần ngưỡng phân loại.
# Đầu ra gồm bảng từng query và metric tổng hợp; đây là ứng viên lấy mẫu.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:457–473
# def evaluate_ranking(groups, pairs, predictions):
#     """Tính Precision/Recall@10/20/50 từng user rồi lấy trung bình theo user."""
#     ids = {tuple(map(int, pair)): i for i, pair in enumerate(pairs)}
#     rows, per_user = [], []
#     for name, scores in predictions.items():
#         accum = defaultdict(list)
#         for user, candidates in groups:
#             indices = [ids[pair] for pair, _ in candidates]
#             labels = np.array([label for _, label in candidates])
#             order = np.argsort(-scores[indices], kind='stable')
#             for k in (10, 20, 50):
#                 count = min(k, len(order))
#                 hits = int(labels[order[:count]].sum())
#                 precision = hits / count
#                 recall = hits / int(labels.sum())
#                 accum[f'precision_at_{k}'].append(precision)
#                 accum[f'recall_at_{k}'].append(recall)
# [SAU GÓP Ý] Mỗi nguồn là một truy vấn, mặc định K=10/20. Thêm MRR và nDCG, tiếp tục lấy trung bình theo truy vấn.
def evaluate_ranking(labels, scores, query_ids, ks: Iterable[int] = (10, 20)):
    """Trả (bảng từng query, metric macro) cho cùng thứ tự ứng viên.

    Không chọn threshold từ test. MRR dùng thứ hạng dương đầu tiên; nDCG dùng
    relevance nhị phân. Ties dùng thứ tự đầu vào cố định, đã xáo độc lập nhãn.
    Mỗi query có trọng số như nhau dù số cạnh dương khác nhau.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    query_ids = np.asarray(query_ids)
    if any(a.ndim != 1 for a in (labels, scores, query_ids)):
        raise ValueError("labels, scores and query_ids must be one-dimensional")
    if not len(labels) or len(labels) != len(scores) or len(labels) != len(query_ids):
        raise ValueError("Input arrays must have the same nonzero length")
    if not np.all((labels == 0) | (labels == 1)) or not np.isfinite(scores).all():
        raise ValueError("Need binary labels and finite scores")
    ks = sorted(set(ks))
    if not ks or any(int(k) != k or k < 1 for k in ks):
        raise ValueError("ks must contain positive integers")
    records = []

    grouped_ids = np.argsort(query_ids, kind="stable")
    ordered_queries = query_ids[grouped_ids]
    boundaries = np.r_[0, np.flatnonzero(ordered_queries[1:] != ordered_queries[:-1]) + 1,
                       len(grouped_ids)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ids = grouped_ids[start:stop]
        query = query_ids[ids[0]]

        ordered = ids[np.argsort(-scores[ids], kind="stable")]
        relevance = labels[ordered].astype(np.int8)
        n_positive = int(relevance.sum())
        if n_positive < 1:
            raise ValueError("Every query must contain at least one positive")

        positive_ranks = np.flatnonzero(relevance) + 1
        row = {"query_id": int(query), "n_candidates": len(ids),
               "n_positive": n_positive, "mrr": 1. / int(positive_ranks[0])}
        for k in ks:

            width = min(int(k), len(ids))
            top = relevance[:width]
            hits = int(top.sum())

            discount = 1. / np.log2(np.arange(width, dtype=np.float64) + 2.)
            ideal = float(discount[:min(width, n_positive)].sum())
            row[f"precision_at_{k}"] = hits / width
            row[f"recall_at_{k}"] = hits / n_positive
            row[f"ndcg_at_{k}"] = float((top * discount).sum()) / ideal
        records.append(row)

    metric_names = ["mrr"] + [f"{name}_at_{k}" for k in ks
                               for name in ("precision", "recall", "ndcg")]
    summary = {"n_queries": len(records), "n_candidates": len(labels),
               "n_positive": int(labels.sum())}
    summary.update({name: float(np.mean([row[name] for row in records]))
                    for name in metric_names})
    return records, summary

VERSION = 'directed-feedback-complete-v3'
CORE = ['Structural_RF','Structure_DirectedWalk_RF','Structure_Text_RF',
        'DirectedWalk_Text_RF','Fusion_RF','Directed_GraphSAGE']

def sha_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

def save_predictions(path, pairs, labels, scores):
    write_csv(path, ({'u':int(u),'v':int(v),'label':int(labels[i]),
         **{m:float(s[i]) for m,s in scores.items()}} for i,(u,v) in enumerate(pairs)))

@torch.no_grad()

def gnn_predict(checkpoint, x, context, pairs):
    """Chỉ inference checkpoint đã chọn trên validation; không có nhãn test."""
    model=DirectedSAGE(**checkpoint['model_init'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    operators=build_operators(len(x),context)
    z=model.encode(torch.from_numpy(np.ascontiguousarray(x)),**operators)
    out=[]
    for start in range(0,len(pairs),65536):
        p=torch.from_numpy(np.ascontiguousarray(pairs[start:start+65536]))
        out.append(torch.sigmoid(model.decode(z,p)).numpy())
    return np.concatenate(out) if out else np.empty(0,np.float32)

def score_all(extractor,pairs,learned,seed,context_set,checkpoint,x,context):

    chunks=defaultdict(list)
    for start in range(0,len(pairs),32768):
        part=pairs[start:start+32768]
        features=extractor.transform(part)
        for m,s in predict(features,part,learned,seed,context_set).items():
            chunks[m].append(s)
    scores={m:np.concatenate(v) for m,v in chunks.items()}
    scores['Directed_GraphSAGE']=gnn_predict(checkpoint,x,context,pairs)
    return scores

def difficulty(extractor,pairs,y,observed):
    f=extractor.transform(pairs)
    cn = f['structure'][:, 0]
    cosine = f['text'][:, 0]
    reverse=np.array([(int(v),int(u)) in observed for u,v in pairs]) & (y==0)
    kinds={'positive':y==1,'absent_dyad_negative':(y==0)&~reverse,
           'reverse_negative':reverse,'all_negative':y==0}
    rows=[]
    for name,mask in kinds.items():
        if not mask.any():
            continue
        rows.append({'kind':name,'n':int(mask.sum()),
            'two_hop_nonzero_fraction':float(np.mean(cn[mask]>0)),
            'mean_two_hop':float(cn[mask].mean()),'mean_cosine':float(cosine[mask].mean()),
            'mean_source_out_degree':float(f['structure'][mask,5].mean()),
            'mean_target_in_degree':float(f['structure'][mask,6].mean())})
    return rows

# [BỔ SUNG SAU GÓP Ý] Đối chiếu điểm u→v với v→u khi chỉ một trong hai hướng thật sự quan sát được. Điểm bằng nhau tính nửa.
def orientation(pairs,y,scores,observed):
    index={tuple(map(int,p)):i for i,p in enumerate(pairs)}
    candidates=[(i,index[(int(v),int(u))]) for i,(u,v) in enumerate(pairs)
        if y[i]==1 and (int(v),int(u)) not in observed]
    if not candidates:
        raise ValueError('No eligible one-way test dyad')
    forward = np.array([i for i, j in candidates])
    reverse = np.array([j for i, j in candidates])
    assert np.all(y[reverse]==0)
    metrics = []
    rows = []
    for m,s in scores.items():
        delta=s[forward]-s[reverse]
        metrics.append({'model':m,'n_dyads':len(forward),
            'paired_direction_win_rate_ties_half':float(np.mean((delta>0)+.5*(delta==0)))})
    for i,j in candidates:
        rows.append({'source':int(pairs[i,0]),'target':int(pairs[i,1]),
            **{m+'_forward':float(s[i]) for m,s in scores.items()},
            **{m+'_reverse':float(s[j]) for m,s in scores.items()}})
    return rows,metrics

# [BỔ SUNG SAU GÓP Ý] Đối chứng xáo nhãn train, chạy lại RF cấu hình cố định rồi chấm trên cùng bộ test.
def run_shuffle(folder,features,labels,test_pairs,test_y,test_scores,seed,jobs,repeats):
    """Sanity control: chỉ xáo NHÃN TRAIN, không xáo graph/val/test.

    RF cố định leaf=8 trước khi chạy; không chọn lần xáo tốt nhất.
    AP kỳ vọng phụ thuộc tỷ lệ dương; không khẳng định AP phải đúng 0,5.
    """
    rows = []
    probs = []
    for repeat in range(repeats+1):
        y=labels['train'].copy()
        if repeat:
            y=np.random.default_rng(np.random.SeedSequence([seed,9901,repeat])).permutation(y)
        model=RandomForestClassifier(n_estimators=160,max_depth=16,max_features='sqrt',
            min_samples_leaf=8,random_state=seed+repeat,n_jobs=jobs)
        model.fit(features['train']['fusion'],y)
        val=model.predict_proba(features['validation']['fusion'])[:,1]
        threshold=best_threshold(labels['validation'],val)
        scores=model.predict_proba(features['test']['fusion'])[:,1]
        rows.append({'seed':seed,'control':'true_labels_fixed_config' if repeat==0 else 'shuffled_train_labels',
            'repeat':repeat,'positive_prevalence':float(test_y.mean()),
            **metric(test_y,scores,threshold)})
        probs.append(scores)
    write_csv(folder/'label_shuffle.csv',rows)
    np.savez_compressed(folder/'label_shuffle_predictions.npz',pairs=test_pairs,labels=test_y,
                        scores=np.column_stack(probs))
    return rows

# ĐỌC THỨ BA: một lần chia dữ liệu, học mô hình và đánh giá.
# [LOGIC] run_seed
# Hãy đọc hàm này trước các hàm trợ giúp: nó nối BƯỚC1…10 của một lần thí nghiệm.
# Đầu vào là dữ liệu đã nạp và một seed. Context cung cấp dấu hiệu, train cung cấp đáp án học.
# Validation chọn cấu hình/ngưỡng; chỉ sau đó mới chấm test và lưu điểm/metric.
# Đầu ra là các bảng của seed này; train_main sẽ gộp chúng qua ba seed.
def run_seed(args,handles,edges,text,seed):
    folder = args.out / f'seed{seed}'
    folder.mkdir()
    n = len(handles)
    started = time.perf_counter()


    # BƯỚC 1. Chia cạnh và che các cạnh mục tiêu.
    context,positives=split_grouped(edges,n,seed)
    observed = set(map(tuple, edges.tolist()))
    context_set = set(map(tuple, context.tolist()))
    prepared=folder/'prepared'
    write_csv(prepared/'nodes.csv',({'node_id':i,'handle':h} for i,h in enumerate(handles)))
    save_pairs(prepared/'edges_directed.csv',edges)
    save_pairs(prepared/'context_edges.csv',context)
    for split, pairs in positives.items():
        save_pairs(prepared / (split + '_positive.csv'), pairs)
    write_json(folder/'leakage_audit.json',audit_context(context,positives,n,edges))
    log(f'Seed {seed}: {len(context)} context; sampling jointly matched + reverse negatives')


    # BƯỚC 2. Tạo các cặp dương và âm.
    profiles,sampling=build_profiles(n,edges,context,positives,text,seed)
    write_json(folder/'negative_sampling.json',sampling)
    for profile,datasets in profiles.items():
        assert_robust_protocol(context,datasets,edges)
        for split,(pairs,y) in datasets.items():

            save_pairs(folder/'sampling_pairs'/profile/(split+'.csv'),pairs,y)


    # BƯỚC 3. Chọn bộ train/validation matched để học.
    # [0] của mỗi split là các câu hỏi pairs; [1] là đáp án labels.
    # Chỉ bộ joint_matched dùng học; random train/val được lưu để kiểm tra lấy mẫu.
    selected=profiles['joint_matched']
    for split in ('train','validation'):
        save_pairs(folder/(split+'_pairs.csv'),*selected[split])
    log(f'Seed {seed}: learning directed walk from context only')


    # BƯỚC 4. Học vector đồ thị từ context.
    source,target,walk_meta,walk_state=train_directed_walk(context,n,seed,jobs=args.jobs,
        epochs=5,walks_per_node=10)
    np.save(folder / 'source_vectors.npy', source)
    np.save(folder / 'target_vectors.npy', target)
    torch.save(walk_state,folder/'directed_walk.pt')


    # BƯỚC 5. Biến cặp thành đặc trưng; chuẩn bị đầu vào GNN riêng.
    extractor=Features(n,context,source,target,text)
    # x có một hàng cho mỗi tài khoản: SBERT384 + log bậc ra + log bậc vào.
    # Đây là đầu vào 386 chiều của GNN, tách khỏi bảng 74 chiều cho từng cặp của Fusion.
    x=np.hstack([text,np.log1p(extractor.dout)[:,None],np.log1p(extractor.din)[:,None]]).astype(np.float32)
    # Có thể đọc thành vòng lặp: với train và validation, lấy pairs rồi gọi transform.
    # features['train']['fusion'] là bảng m×74; labels['train'] là m đáp án đúng cùng thứ tự.
    features={s:extractor.transform(selected[s][0]) for s in ('train','validation')}
    labels={s:selected[s][1] for s in ('train','validation')}
    log(f'Seed {seed}: fit classifiers ONCE on joint_matched + reverse')


    # BƯỚC 6. Học LR/RF và chọn cấu hình trên validation.
    learned,tuning=train_classifiers(features,labels,seed,args.jobs)
    write_csv(folder/'tuning.csv',tuning)
    log(f'Seed {seed}: select directed GNN on validation only')


    # [BỔ SUNG SAU GÓP Ý] Directed GraphSAGE học và chọn checkpoint trên cùng dữ liệu train/validation của các baseline.
    # BƯỚC 7. Học baseline GNN và chọn checkpoint trên validation.
    # Dấu * tách (pairs,labels) thành hai tham số. Test chỉ truyền selected['test'][0], tức cặp, không truyền nhãn test.
    gnn=fit_predict_gnn(x,context,*selected['train'],*selected['validation'],selected['test'][0],
        seed=seed,jobs=args.jobs,max_epochs=args.gnn_epochs,patience=15,hidden_grid=(32,64))
    torch.save(gnn['checkpoint'],folder/'gnn_checkpoint.pt')
    write_json(folder/'gnn_metadata.json',gnn['metadata'])
    val_scores=predict(features['validation'],selected['validation'][0],learned,seed,context_set)
    val_scores['Directed_GraphSAGE']=gnn['validation']


    # BƯỚC 8. Chốt ngưỡng dự đoán từ validation.
    # Sau khi chọn model, chọn một ngưỡng riêng cho mỗi model bằng validation; chưa chấm test ở dòng này.
    # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:559–562
    #         valid_predictions = predict_all(features['validation'], datasets['validation'][0], learned, has_text, args.seed)
    #         thresholds = {name: best_threshold(labels['validation'], score) for name, score in valid_predictions.items()}
    #         validation = [{'model': name, 'split': 'validation', **evaluate(labels['validation'], score, thresholds[name])}
    #                       for name, score in valid_predictions.items()]
    # [SAU GÓP Ý] Quy tắc tối đa F1 trên validation có từ giữa kỳ. Bản này dùng chung model và ngưỡng cho cả hai bộ test.
    thresholds={m:best_threshold(labels['validation'],s) for m,s in val_scores.items()}
    joblib.dump({'learned':learned,'thresholds':thresholds},folder/'classifiers.joblib')
    save_predictions(folder/'validation_predictions.csv',*selected['validation'],val_scores)
    write_csv(folder/'validation_metrics.csv',({'seed':seed,'profile':'joint_matched',
        'model':m,'split':'validation',**metric(labels['validation'],s,thresholds[m])}
        for m,s in val_scores.items()))
    write_json(folder/'main_train_protocol.json',{
        'version':VERSION,'train_profile':'joint_matched + all absent reverses of one-way positives',
        'model_selection_rounds_per_model_seed':1,'evaluation_profiles_share_identical_models_and_thresholds':True,
        'test_used_for_model_selection':False,'matching_weights_fitted_on_test':False,
        'classifier_file_sha256':fingerprint(folder/'classifiers.joblib')['sha256'],
        'context_sha256':sha_array(context),'train_pairs_sha256':sha_array(selected['train'][0]),
        'validation_pairs_sha256':sha_array(selected['validation'][0]),
        'sampling_uses_positive_features_for_candidate_design':True,
        'meaning':'Label-conditioned matched case-control benchmark, not naturally sampled prevalence.',
        'text_temporal_provenance_verified':False})
    binary = []
    orientation_rows = []
    diff = []
    subgroups = []


    # BƯỚC 9. Chấm test bằng model/ngưỡng đã cố định.
    # Giữ nguyên model/ngưỡng; đổi bộ âm test để xem kết quả nhạy với độ khó thế nào.
    # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:566–570
    #         log(f'  3.2 Đánh giá test; mô hình chọn bằng validation: {selected}')
    #         test_predictions = predict_all(features['test'], datasets['test'][0], learned, has_text, args.seed)
    #         metrics = validation + [{'model': name, 'split': 'test', **evaluate(labels['test'], score, thresholds[name])}
    #                                 for name, score in test_predictions.items()]
    #         pairs, test_y = datasets['test']
    # [SAU GÓP Ý] Một lần học trên joint_matched, sau đó chấm riêng bộ test random và joint_matched với cùng model/ngưỡng.
    for profile in ('random','joint_matched'):
        log(f'Seed {seed}: frozen evaluation / {profile}')
        pf = folder / profile
        pf.mkdir()
        pairs, y = profiles[profile]['test']
        save_pairs(pf/'test_pairs.csv',pairs,y)
        # Tạo đặc trưng cho các cặp test bằng cùng context, rồi suy luận với model đã chọn.
        # Nhãn y chỉ dùng ở metric bên dưới để chấm đúng/sai.
        scores=score_all(extractor,pairs,learned,seed,context_set,gnn['checkpoint'],x,context)
        if profile=='joint_matched':
            np.testing.assert_allclose(scores['Directed_GraphSAGE'],gnn['test'],rtol=0,atol=1e-7)
        save_predictions(pf/'test_predictions.csv',pairs,y,scores)
        rows=[{'seed':seed,'profile':profile,'model':m,'split':'test',
               **metric(y,s,thresholds[m])} for m,s in scores.items()]
        write_csv(pf / 'metrics.csv', rows)
        binary.extend(rows)
        dr=[{'seed':seed,'profile':profile,**r} for r in difficulty(extractor,pairs,y,observed)]
        write_csv(pf / 'difficulty.csv', dr)
        diff.extend(dr)
        op,om=orientation(pairs,y,scores,observed)
        om=[{'seed':seed,'profile':profile,**r} for r in om]
        write_csv(pf/'orientation_predictions.csv',op)
        write_csv(pf / 'orientation_metrics.csv', om)
        orientation_rows.extend(om)
        cn=extractor.transform(pairs)['structure'][:,0]

        # [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:612–614
        #         subgroups = {'CN_zero': features['test']['structure'][:, 0] == 0,
        #                      'CN_at_least_3': features['test']['structure'][:, 0] >= 3,
        #                      'both_have_text': features['test']['text'][:, 1] == 1}
        # [SAU GÓP Ý] Nhóm dựa trên số đường hai bước có hướng từ nguồn đến đích. Phân tích độ khó chi tiết nằm ở summarize_results.py.
        for name,mask in [('TwoHop_zero',cn==0),('TwoHop_positive',cn>0)]:
            if len(np.unique(y[mask])) != 2:
                continue
            for m,s in scores.items():
                subgroups.append({'seed':seed,'profile':profile,'subgroup':name,'model':m,
                                  **metric(y[mask],s[mask],thresholds[m])})
        if profile=='joint_matched':
            features['test']=extractor.transform(pairs)
            shuffles=run_shuffle(folder,features,labels,pairs,y,scores,seed,args.jobs,args.shuffle_repeats)
    write_csv(folder/'subgroups.csv',subgroups)


    # BƯỚC 10. Xếp hạng ứng viên theo từng tài khoản nguồn.
    ranking_candidates,rank_meta=build_ranking_candidates(n,edges,context,positives,seed,
        forbidden_pairs=np.vstack([selected['train'][0],selected['validation'][0]]))
    write_json(folder/'ranking_sampling.json',rank_meta)
    rankings = []
    paired = []
    for profile,item in ranking_candidates.items():
        log(f'Seed {seed}: frozen ranking / {profile}: {len(item["pairs"]):,} pairs')
        pf = folder / profile
        pf.mkdir()
        scores=score_all(extractor,item['pairs'],learned,seed,context_set,gnn['checkpoint'],x,context)
        models=list(scores)
        np.savez_compressed(pf/'predictions.npz',**item,model_names=np.asarray(models),
                            scores=np.column_stack([scores[m] for m in models]))
        qrows = []
        metrics = []
        query_by_model = {}
        for m,s in scores.items():
            per_query,aggregate=evaluate_ranking(item['labels'],s,item['query_ids'])
            query_by_model[m]=per_query
            qrows.extend({'seed':seed,'profile':profile,'model':m,**r} for r in per_query)
            metrics.append({'seed':seed,'profile':profile,'model':m,**aggregate})
        write_csv(pf/'query_metrics.csv',qrows)
        write_csv(pf / 'metrics.csv', metrics)
        rankings.extend(metrics)

        for reference in ('Structural_RF','Structure_Text_RF','Directed_GraphSAGE'):
            for key in ('mrr','recall_at_10'):
                a=np.array([r[key] for r in query_by_model['Fusion_RF']])
                b=np.array([r[key] for r in query_by_model[reference]])
                delta = a - b
                rng = np.random.default_rng(np.random.SeedSequence([seed, 721]))
                means=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(1000)])
                paired.append({'seed':seed,'profile':profile,'reference':reference,'metric':key,
                    'n_queries':len(delta),'fusion_minus_reference':float(delta.mean()),
                    'bootstrap_query_ci95_low':float(np.quantile(means,.025)),
                    'bootstrap_query_ci95_high':float(np.quantile(means,.975)),
                    'resamples':1000,'exploratory_no_multiple_testing_correction':True})
    write_csv(folder/'ranking_paired_bootstrap.csv',paired)
    write_json(folder/'manifest.json',{'version':VERSION,'seed':seed,
        'task':'directed static missing-link reconstruction','directed_walk':walk_meta,
        'seconds':time.perf_counter()-started,'profiles':['random','joint_matched','ratio10','ratio100'],
        'text_time_unresolved':True,'ranking_only_sources_with_test_positive':True})
    return binary,rankings,orientation_rows,diff,shuffles,paired

def summarize_rows(records,keys,metrics):
    groups=defaultdict(list)
    for r in records:
        groups[tuple((r[k] for k in keys))].append(r)
    out=[]
    for values,rows in groups.items():
        entry = dict(zip(keys, values))
        entry['n_seeds'] = len(rows)
        for k in metrics:
            a=np.array([r[k] for r in rows],float)
            entry[k + '_mean'] = float(a.mean())
            entry[k + '_std'] = float(a.std(ddof=1)) if len(a) > 1 else None
        out.append(entry)
    return out

# ĐỌC THỨ HAI: nạp nguồn và lặp run_seed cho seed 42, 43, 44.
# [LOGIC] train_main
# Cửa vào của core: kiểm đường dẫn → đọc graph → kiểm/nạp SBERT → lặp run_seed.
# Mỗi seed tự chia/lấy mẫu/học, nên có thể có kết quả khác nhau.
# Gộp metric từng seed thành mean và SD; không gộp nhãn của ba seed để fit một model.
# Đầu ra: results/ với bảng tổng hợp, các thư mục seed và trạng thái core.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:482–490
# def main(argv=None):
#     """Điều phối một seed từ đầu vào đến các file kết quả."""
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('--edges', required=True, type=Path, help='Original CSV: FechaHora,handle,handleSeguidor')
#     parser.add_argument('--users-text', required=True, type=Path,
#                         help='CSV with handle,combined_text; exactly 4506 accounts')
#     parser.add_argument('--out-dir', type=Path, default=HERE / 'results')
#     parser.add_argument('--seed', type=int, default=42)
#     parser.add_argument('--jobs', type=int, default=4)
# [SAU GÓP Ý] Entrypoint nhận danh sách seed và gom các bảng sau run_seed; bộ điều phối gọi tiếp các bước kiểm tra.
def train_main(argv=None):
    global LOG_PATH
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edges', type=Path, required=True)
    p.add_argument('--users-text', type=Path, required=True)
    p.add_argument('--midterm-dir', type=Path, required=True)
    p.add_argument('--out', '--out-dir', dest='out', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--gnn-epochs', type=int, default=100)
    p.add_argument('--shuffle-repeats', type=int, default=5)
    args=p.parse_args(argv)
    try:args=validate_training_args(args)
    except ValueError as error:p.error(str(error))

    LOG_PATH=None

    sources=[fingerprint(v) for v in (args.edges,args.users_text)]
    log('Reading original CSVs, preserving directed edges and cohort')
    handles,edges,texts,stats=load_graph(args.edges,args.users_text)

    text,provenance=load_frozen_text(args.midterm_dir,handles,texts,sources[1]['sha256'])
    args.out.mkdir(parents=True, exist_ok=True)
    LOG_PATH = args.out / 'run.log'
    log('Preflight passed: original sources and frozen text verified')
    write_json(args.out/'graph_stats.json',stats)
    np.save(args.out/'frozen_text_vectors.npy',text)
    write_json(args.out/'text_provenance.json',provenance)
    write_json(args.out/'source_fingerprints.json',sources)
    aggregated=[[] for _ in range(6)]
    for seed in args.seeds:
        values=run_seed(args,handles,edges,text,seed)
        for dest, rows in zip(aggregated, values):
            dest.extend(rows)
    binary,ranking,orientation,difficulty_rows,shuffles,paired=aggregated
    write_csv(args.out/'metrics_all_seeds.csv',binary)
    write_csv(args.out/'metrics_summary.csv',summarize_rows(binary,['profile','model'],
        ['average_precision','roc_auc','f1','precision','recall']))
    write_csv(args.out/'ranking_all_seeds.csv',ranking)
    keys=[k for k,v in ranking[0].items() if isinstance(v,(int,float,np.number)) and k not in ('seed',)]
    write_csv(args.out/'ranking_summary.csv',summarize_rows(ranking,['profile','model'],keys))
    write_csv(args.out/'orientation_all_seeds.csv',orientation)
    write_csv(args.out/'orientation_summary.csv',summarize_rows(orientation,['profile','model'],
        ['paired_direction_win_rate_ties_half']))
    write_csv(args.out/'difficulty_all_seeds.csv',difficulty_rows)
    write_csv(args.out/'label_shuffle_all_seeds.csv',shuffles)
    write_csv(args.out/'ranking_paired_bootstrap.csv',paired)

    after=[fingerprint(v) for v in (args.edges,args.users_text)]
    if sources != after:
        raise RuntimeError('Original input changed during run')
    write_json(args.out/'run_status.json',{'completed':True,'seeds':args.seeds,'version':VERSION,
        'sources_unchanged':True,'evaluation_models_fixed_across_profiles':True,
        'one_selection_round_per_model_seed':True,'shuffle_repeats':args.shuffle_repeats,
        'temporal_text_audit_resolved':False,'environment':{'python':platform.python_version(),
        **{k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-learn','torch')}}})
    log(f'Completed: {args.out}')

if __name__=='__main__':
    train_main()
