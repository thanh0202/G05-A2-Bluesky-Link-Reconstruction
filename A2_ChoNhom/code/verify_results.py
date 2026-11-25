#!/usr/bin/env python3
"""Kiểm tra dữ liệu, phép chia và kết quả có khớp quy tắc hay không.
Đây là phần kiểm toán; có thể đọc sau phần mô hình chính."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
import joblib
import numpy as np
from collections import defaultdict
import argparse,csv,hashlib,json,time
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
import ast
import io
from run_pipeline import validate_seeds
from summarize_results import (threshold_read, threshold_save_json, threshold_fingerprint, proposal_source_inventory, proposal_sha256, proposal_derive, proposal_json_bytes, PROPOSAL_VERSION)

REQUIRED_MODELS = frozenset(('Random', 'Directed_TwoHop', 'Directed_Jaccard',
    'Directed_AdamicAdar', 'PA_OutIn', 'Directed_RA', 'Text_SBERT',
    'Reverse_Edge_Control', 'Structural_LR', 'Structural_RF', 'DirectedWalk_LR',
    'Structure_DirectedWalk_RF', 'Structure_Text_RF', 'DirectedWalk_Text_RF',
    'Fusion_RF', 'Directed_GraphSAGE'))

def verify_seed_coverage(root, status=None):
    """Yêu cầu đủ đúng các seed đã khai báo, trước khi làm kiểm toán tốn thời gian."""
    root = Path(root)
    if status is None:
        status = json.loads((root / 'run_status.json').read_text(encoding='utf-8'))
    seeds = status.get('seeds')
    if not isinstance(seeds, list) or not seeds:
        raise ValueError('run_status.seeds must be a nonempty list')
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('Seeds must be integer values in [0, 2**32)')
    if len(set(seeds)) != len(seeds):
        raise ValueError('Declared seeds must be distinct')
    expected = {f'seed{seed}' for seed in seeds}
    actual = {p.name for p in root.glob('seed*') if p.is_dir()}
    if actual != expected:
        raise ValueError(f'Seed coverage mismatch: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}')
    return seeds

def _unique_records(records, fields, description):
    if not records:
        raise ValueError(f'Empty table: {description}')
    result = {}
    for row in records:
        try:
            key = tuple(str(row[field]) for field in fields)
        except KeyError as exc:
            raise ValueError(f'Missing key column in {description}: {exc}') from exc
        if key in result:
            raise ValueError(f'Duplicate key in {description}: {key}')
        result[key] = row
    return result

def _finite_number(value, description):
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'Expected numeric value in {description}: {value!r}') from exc
    if not np.isfinite(number):
        raise ValueError(f'Nonfinite numeric value in {description}')
    return number

def verify_aggregate_tables(root, seeds, expected_models=None):
    """Tính lại các bảng tổng hợp từ từng seed, không tin số mean/std đã ghi.

    expected_models chỉ dùng để kiểm thử helper với bảng nhỏ; kiểm toán chính
    luôn yêu cầu đủ 16 phương pháp của REQUIRED_MODELS.
    """
    root = Path(root)
    models = set(REQUIRED_MODELS if expected_models is None else expected_models)
    if not models or not seeds:
        raise ValueError('Nonempty seeds and model names required')
    families = (
        ('metrics', ('random', 'joint_matched'), 'metrics.csv',
         ('roc_auc', 'average_precision', 'f1', 'precision', 'recall')),
        ('ranking', ('ratio10', 'ratio100'), 'metrics.csv',
         ('n_queries', 'n_candidates', 'n_positive', 'mrr',
          'precision_at_10', 'recall_at_10', 'ndcg_at_10',
          'precision_at_20', 'recall_at_20', 'ndcg_at_20')),
        ('orientation', ('random', 'joint_matched'), 'orientation_metrics.csv',
         ('paired_direction_win_rate_ties_half',)),
    )
    details = {}
    for name, profiles, filename, metric_names in families:
        per_seed = []
        for seed in seeds:
            for profile in profiles:
                path = root / f'seed{seed}' / profile / filename
                source = rows(path)
                lookup = _unique_records(source, ('model',), str(path))
                if set(lookup) != {(m,) for m in models}:
                    raise ValueError(f'Method coverage mismatch: {path}')
                for row in source:
                    if str(row.get('seed')) != str(seed) or row.get('profile') != profile:
                        raise ValueError(f'Seed/profile does not match table location: {path}')
                    if name == 'metrics' and row.get('split') != 'test':
                        raise ValueError(f'Only test rows belong in aggregate tables: {path}')
                per_seed.extend(source)
        base_fields = set(per_seed[0])
        if any(set(row) != base_fields for row in per_seed):
            raise ValueError(f'Inconsistent columns among {name} per-seed tables')
        global_path = root / f'{name}_all_seeds.csv'
        global_rows = rows(global_path)
        actual = _unique_records(global_rows, ('seed', 'profile', 'model'), str(global_path))
        expected = _unique_records(per_seed, ('seed', 'profile', 'model'), f'{name} source tables')
        if actual.keys() != expected.keys():
            raise ValueError(f'Row coverage mismatch: {global_path}')
        for key, reference in expected.items():
            saved = actual[key]
            if set(saved) != base_fields:
                raise ValueError(f'Column mismatch: {global_path}')
            for field, value in reference.items():
                if field in ('profile', 'model', 'split'):
                    if saved[field] != value:
                        raise ValueError(f'Categorical value mismatch: {global_path}/{key}/{field}')
                else:
                    a = _finite_number(saved[field], f'{global_path}/{field}')
                    b = _finite_number(value, f'{name} source/{field}')
                    if not np.isclose(a, b, rtol=0, atol=2e-10):
                        raise ValueError(f'Value mismatch: {global_path}/{key}/{field}')
        metrics = tuple(sorted(base_fields - {'seed', 'profile', 'model'})) if metric_names is None else metric_names
        summary_path = root / f'{name}_summary.csv'
        summary = _unique_records(rows(summary_path), ('profile', 'model'), str(summary_path))
        expected_groups = {(profile, model) for profile in profiles for model in models}
        if set(summary) != expected_groups:
            raise ValueError(f'Summary row coverage mismatch: {summary_path}')
        expected_fields = {'profile', 'model', 'n_seeds'} | {
            metric + suffix for metric in metrics for suffix in ('_mean', '_std')}
        for group, saved in summary.items():
            if set(saved) != expected_fields:
                raise ValueError(f'Summary column mismatch: {summary_path}')
            if _finite_number(saved['n_seeds'], 'n_seeds') != len(seeds):
                raise ValueError(f'Incorrect n_seeds: {summary_path}/{group}')
            reference = [r for r in per_seed if (r['profile'], r['model']) == group]
            if len(reference) != len(seeds):
                raise ValueError(f'Incomplete seed coverage in group: {summary_path}/{group}')
            for metric in metrics:
                values = np.array([_finite_number(r[metric], metric) for r in reference])
                mean = _finite_number(saved[metric + '_mean'], 'summary mean')
                if not np.isclose(mean, values.mean(), rtol=0, atol=2e-10):
                    raise ValueError(f'Incorrect mean: {summary_path}/{group}/{metric}')
                std_value = saved[metric + '_std']
                if len(seeds) == 1:
                    if std_value not in ('', None):
                        raise ValueError(f'Single-seed sample std must be blank: {summary_path}/{metric}')
                else:
                    std = _finite_number(std_value, 'summary sample std')
                    if not np.isclose(std, values.std(ddof=1), rtol=0, atol=2e-10):
                        raise ValueError(f'Incorrect sample std: {summary_path}/{group}/{metric}')
        details[name] = {'all_seed_rows_checked': len(actual), 'summary_rows_checked': len(summary)}
    return details

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def pair_rows(path):
    values = rows(path)
    pairs = np.asarray([(int(r['u']), int(r['v'])) for r in values], dtype=np.int64).reshape(-1, 2)
    labels = np.asarray([int(r['label']) for r in values], dtype=np.int8) if values and 'label' in values[0] else None
    return pairs, labels, values

def pairs_set(pairs):
    return set(map(tuple, np.asarray(pairs, dtype=np.int64).tolist()))

def dyads(pairs):
    return {(min(int(u), int(v)), max(int(u), int(v))) for u, v in pairs}

def close(actual, expected, name, atol=2e-10):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=atol):
        raise AssertionError(f'{name}: saved {actual!r}, recomputed {expected!r}')

def binary_metrics(y, score, threshold):
    """AP gom các điểm bằng nhau; AUC đếm thắng/thua với tie = một nửa."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    assert len(y) == len(score) and np.isfinite(score).all()
    positives, negatives = int(y.sum()), int((y == 0).sum())
    assert positives and negatives
    order = np.argsort(-score, kind='stable')
    sorted_y, sorted_score = y[order], score[order]

    boundaries = np.r_[np.flatnonzero(np.diff(sorted_score) != 0) + 1, len(y)]
    total_pos = np.cumsum(sorted_y)
    ap, before = 0., 0
    for end in boundaries:
        gained = total_pos[end - 1] - (total_pos[before - 1] if before else 0)
        ap += gained / positives * (total_pos[end - 1] / end)
        before = int(end)
    correct_pairs, seen_pos, before = 0., 0, 0
    for end in boundaries:
        group = sorted_y[before:end]
        p = int(group.sum())
        n = len(group) - p

        correct_pairs += seen_pos * n + .5 * p * n
        seen_pos += p
        before = int(end)
    predicted = score >= float(threshold)
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = negatives - fp
    fn = positives - tp
    return {'average_precision': ap, 'roc_auc': correct_pairs / (positives * negatives),
            'precision': tp / (tp + fp) if tp + fp else 0.,
            'recall': tp / positives, 'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            'true_positive': tp, 'false_positive': fp, 'true_negative': tn, 'false_negative': fn,
            'n_pairs': len(y), 'n_positive': positives, 'n_negative': negatives}

def check_binary_file(metric_path, prediction_rows, thresholds):
    y = np.array([int(r['label']) for r in prediction_rows])
    checked = 0
    for saved in rows(metric_path):
        model = saved['model']
        score = np.array([float(r[model]) for r in prediction_rows])
        threshold = float(saved['threshold_from_validation'])
        close(threshold, thresholds[model], f'{metric_path}/{model}/threshold')
        computed = binary_metrics(y, score, threshold)
        for key, value in computed.items():
            if key in saved:
                close(saved[key], value, f'{metric_path}/{model}/{key}')
        checked += 1
    return checked

# [GIỮA KỲ - CODE CŨ] Midterm1/code/verify_results.py:76-82.
#     val = metrics.loc[metrics.model.eq(row.model) & metrics.split.eq('validation')].iloc[0]
#     assert math.isclose(val.threshold_from_validation, row.threshold_from_validation)
# checks['saved_test_metrics_recompute_from_predictions'] = True
# # Mô hình được chọn phải thắng trên validation AP, không dựa vào test AP.
# valid = metrics.loc[metrics.split.eq('validation')]
# selected = valid.loc[valid.average_precision.idxmax(), 'model']
# assert selected == manifest['selected_model_by_validation_ap']
# [SAU GÓP Ý] Bản cũ so lựa chọn mô hình chung với validation AP. Hàm dưới tính lại F1 cho
# mọi ngưỡng trên validation, kiểm grid theo từng mô hình và kiểm AP chọn cấu hình GNN.
def check_validation_choices(folder, prediction_rows, models):
    """Ngưỡng đạt F1 tốt nhất trên validation; grid thắng dùng AP validation."""
    labels = np.array([int(r['label']) for r in prediction_rows])
    for model, threshold in models['thresholds'].items():
        score = np.array([float(r[model]) for r in prediction_rows])
        order = np.argsort(score, kind='stable')
        sorted_scores, sorted_labels = score[order], labels[order]
        before = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
        cumulative = np.r_[0, np.cumsum(sorted_labels)]
        true_positive = labels.sum() - cumulative[before]
        predicted_positive = len(labels) - before
        all_f1 = 2 * true_positive / (labels.sum() + predicted_positive)
        selected_f1 = binary_metrics(labels, score, threshold)['f1']

        close(selected_f1, all_f1.max(), f'validation optimal F1/{model}', atol=2e-12)
        assert threshold in score, f'validation threshold not from validation scores/{model}'
    tuning = rows(folder / 'tuning.csv')
    for model, chosen in models['learned'].items():
        candidates = [r for r in tuning if r['model'] == model]
        best = max(candidates, key=lambda r: float(r['validation_ap']))
        close(chosen['setting'], best['parameter'], 'validation grid winner')
        close(chosen['validation_ap'], best['validation_ap'], 'validation grid AP')
    gnn = json.loads((folder / 'gnn_metadata.json').read_text(encoding='utf-8'))
    assert gnn['message_edge_count'] == len(pair_rows(folder / 'prepared' / 'context_edges.csv')[0])
    close(gnn['best_validation_ap'], max(t['best_validation_ap'] for t in gnn['trials']), 'GNN grid maximum')

# [GIỮA KỲ - CODE CŨ] Midterm1/code/verify_results.py:53-61.
# neighbors = [set() for _ in range(len(nodes))]
# for a, b in message:
#     neighbors[a].add(b)
#     neighbors[b].add(a)
# for row in predictions.sample(n=min(100, len(predictions)), random_state=23).itertuples():
#     common = neighbors[row.u] & neighbors[row.v]
#     assert row.Common_Neighbors == len(common)
#     expected = sum(1 / math.log(len(neighbors[c])) for c in common)
#     assert math.isclose(row.Adamic_Adar, expected, rel_tol=2e-6, abs_tol=2e-6)
# [SAU GÓP Ý] Bản cũ dựng láng giềng hai chiều để thử CN/AA. Bản dưới dựng các tập vào/ra riêng
# để tính lại đặc trưng trên đồ thị có hướng và đối chiếu xác suất mô hình đã lưu.
class IndependentFeatures:

    def __init__(self, n, context, source, target, text):
        self.outgoing = [set() for _ in range(n)]
        self.incoming = [set() for _ in range(n)]
        for u, v in context:
            self.outgoing[int(u)].add(int(v))
            self.incoming[int(v)].add(int(u))
        self.dout = np.array([len(x) for x in self.outgoing], np.float32)
        self.din = np.array([len(x) for x in self.incoming], np.float32)
        self.source, self.target, self.text = source, target, text
        self.total = self.dout + self.din

    # Đầu vào: danh sách cặp. Đầu ra: các ma trận đặc trưng, có Fusion74.
    def transform(self, pairs):
        structure = np.zeros((len(pairs), 7), np.float32)
        for i, (u, v) in enumerate(pairs):
            u, v = int(u), int(v)
            neighbors = self.outgoing[u] & self.incoming[v]
            union = len(self.outgoing[u] | self.incoming[v])
            total = self.total
            structure[i] = [len(neighbors), len(neighbors) / union if union else 0.,
                            sum(1 / math.log(float(total[w])) for w in neighbors), self.dout[u] * self.din[v],
                            sum(1 / float(total[w]) for w in neighbors), self.dout[u], self.din[v]]
        u, v = pairs[:, 0], pairs[:, 1]

        embedding = np.column_stack((self.source[u] * self.target[v], np.abs(self.source[u] - self.target[v])))
        text = np.column_stack(((self.text[u] * self.text[v]).sum(1), np.ones(len(pairs)), np.zeros(len(pairs)))).astype(np.float32)
        return {'structure': structure, 'embedding': embedding, 'text': text,
                'structure_embedding': np.column_stack((structure, embedding)),
                'structure_text': np.column_stack((structure, text)),
                'embedding_text': np.column_stack((embedding, text)),
                'fusion': np.column_stack((structure, embedding, text))}

def gnn_predictor(folder, context, features, text, jobs):
    from embedding_models import DirectedSAGE
    import torch
    torch.set_num_threads(jobs)
    checkpoint = torch.load(folder / 'gnn_checkpoint.pt', map_location='cpu', weights_only=False)
    model = DirectedSAGE(**checkpoint['model_init'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    n = len(text)
    operators = {}

    for name, pairs in [('incoming', context[:, ::-1]), ('outgoing', context)]:
        degree = np.bincount(pairs[:, 0], minlength=n)
        value = np.asarray(1. / degree[pairs[:, 0]], dtype=np.float32)
        operators[name] = torch.sparse_coo_tensor(torch.tensor(pairs.T.copy()), torch.tensor(value), (n, n), check_invariants=True).coalesce()
    x = torch.tensor(np.column_stack((text, np.log1p(features.dout), np.log1p(features.din))).astype(np.float32))
    with torch.no_grad():
        encoded = model.encode(x, **operators)

    def predict(pairs):
        with torch.no_grad():
            return torch.sigmoid(model.decode(encoded, torch.from_numpy(np.ascontiguousarray(pairs)))).numpy()
    return predict

def replay(pairs, pred_rows, models, feature_builder, gnn, cap=None):
    ids = np.arange(len(pairs)) if cap is None or len(pairs) <= cap else np.linspace(0, len(pairs) - 1, cap, dtype=int)
    subpairs = pairs[ids]
    features = feature_builder.transform(subpairs)
    count = 0
    for model, item in models['learned'].items():
        calculated = item['model'].predict_proba(features[item['group']])[:, 1]
        saved = np.array([float(pred_rows[int(i)][model]) for i in ids])

        np.testing.assert_allclose(saved, calculated, rtol=0, atol=1e-10, err_msg=model)
        count += len(ids)
    if pred_rows and 'Directed_GraphSAGE' in pred_rows[0]:
        calculated = gnn(subpairs)
        saved = np.array([float(pred_rows[int(i)]['Directed_GraphSAGE']) for i in ids])
        np.testing.assert_allclose(saved, calculated, rtol=0, atol=2e-6, err_msg='GNN inference')
        count += len(ids)
    return count

# [GIỮA KỲ - CODE CŨ] Midterm1/code/verify_results.py:29-38.
# for name in ('train', 'validation', 'test'):
#     table = pd.read_csv(prepared / f'{name}_pairs.csv')
#     pos = {tuple(pair) for pair in table.loc[table.label.eq(1), ['u', 'v']].to_numpy().tolist()}
#     neg = {tuple(pair) for pair in table.loc[table.label.eq(0), ['u', 'v']].to_numpy().tolist()}
#     assert len(pos) == len(neg) == len(table) // 2
#     assert not (pos & positives or neg & negatives or pos & message or neg & edges)
#     positives |= pos
#     negatives |= neg
#     pairs_by_split[name] = table
# assert positives | message == edges
# [SAU GÓP Ý] Bản cũ yêu cầu đúng 1:1 và chặn trùng theo cặp. Hàm dưới chặn trùng cả dyad
# qua các block và yêu cầu có cặp âm ngược chiều khi chỉ thấy một chiều dương.
def check_labels(context, observed, positives, datasets):
    allocated, ordered = dyads(context), pairs_set(context)
    for split in ('train', 'validation', 'test'):
        pairs, labels = datasets[split]
        assert len(pairs_set(pairs)) == len(pairs), f'duplicate {split}'
        assert not (dyads(pairs) & allocated), f'cross-block dyad {split}'
        assert not (pairs_set(pairs) & ordered), f'cross-block ordered pair {split}'
        assert all(u != v for u, v in pairs), f'self-loop {split}'
        pos, neg = pairs_set(pairs[labels == 1]), pairs_set(pairs[labels == 0])
        assert pos == pairs_set(positives[split]), f'positive labels differ {split}'
        assert pos <= observed and not (neg & observed), f'invalid ground truth {split}'

        required_reverse = {(v, u) for u, v in pos if (v, u) not in observed}
        assert required_reverse <= neg, f'missing reverse negatives {split}'
        assert all((v, u) not in observed or (v, u) in pos for u, v in neg), f'reverse clue from another block {split}'
        allocated |= dyads(pairs)
        ordered |= pairs_set(pairs)
    return True

def check_sampling_metadata(folder, context, observed, positives, builder):
    """Đối chiếu từng bản ghi matching; không chỉ tin cờ audit ghi sẵn."""
    metadata = json.loads((folder / 'negative_sampling.json').read_text(encoding='utf-8'))

    assert metadata['fixed_scales_not_fit_on_labels'] == {
        'log1p_target_in_degree': 1., 'log1p_two_hop_paths': 1., 'text_cosine': .15}
    absent_used = set()
    joint_by_split = {}
    for profile in ('random', 'joint_matched'):
        datasets = {}
        for split in positives:
            pair, label, _ = pair_rows(folder / 'sampling_pairs' / profile / (split + '.csv'))
            datasets[split] = pair, label
            absent = {(int(u), int(v)) for (u, v), y in zip(pair, label)
                      if y == 0 and (int(v), int(u)) not in observed}
            assert len(absent) == len(positives[split]), f'{profile}/{split} absent count'
            assert not (dyads(absent) & absent_used), 'absent dyad reused across profiles'
            absent_used |= dyads(absent)
        check_labels(context, observed, positives, datasets)
        if profile == 'joint_matched':
            joint_by_split = datasets
    normalized = builder.text / np.linalg.norm(builder.text, axis=1, keepdims=True)
    positive_sets = {split: pairs_set(value) for split, value in positives.items()}
    negative_sets = {split: pairs_set(pair[label == 0]) for split, (pair, label) in joint_by_split.items()}
    match_lookup = {}
    for match in metadata['matches']:
        split = match['split']
        u, v, w = (int(match[k]) for k in ('source', 'positive_target', 'negative_target'))
        assert (u, v) in positive_sets[split]
        assert (u, w) in negative_sets[split]

        assert (u, w) not in observed and (w, u) not in observed
        assert (split, u, v) not in match_lookup, 'repeated positive matching'
        path_pos = len(builder.outgoing[u] & builder.incoming[v])
        path_neg = len(builder.outgoing[u] & builder.incoming[w])
        close(match['positive_two_hop'], path_pos, 'matching positive path')
        close(match['negative_two_hop'], path_neg, 'matching negative path')
        close(match['positive_target_in_degree'], builder.din[v], 'matching positive degree')
        close(match['negative_target_in_degree'], builder.din[w], 'matching negative degree')
        close(match['positive_cosine'], np.dot(normalized[u], normalized[v]), 'matching positive cosine', atol=3e-6)
        close(match['negative_cosine'], np.dot(normalized[u], normalized[w]), 'matching negative cosine', atol=3e-6)
        same_status = (path_pos > 0) == (path_neg > 0)
        assert match['same_two_hop_status'] == same_status
        assert match['same_status_pool_exhausted_fallback'] == (not same_status)
        match_lookup[split, u, v] = match
    assert len(match_lookup) == sum(map(len, positives.values()))
    return {'matched_pairs_verified': len(match_lookup), 'crossprofile_absent_dyads': len(absent_used)}

# [GIỮA KỲ - CODE CŨ] Midterm1/code/verify_results.py:99-105.
# per_user = pd.read_csv(folder / 'ranking_per_user.csv')
# ranking_metrics = pd.read_csv(folder / 'ranking_metrics.csv')
# for row in ranking_metrics.itertuples():
#     for k in (10, 20, 50):
#         values = per_user.loc[per_user.model.eq(row.model) & per_user.k.eq(k)]
#         assert math.isclose(values.precision_at_k.mean(), getattr(row, f'precision_at_{k}'), abs_tol=1e-10)
#         assert math.isclose(values.recall_at_k.mean(), getattr(row, f'recall_at_{k}'), abs_tol=1e-10)
# [SAU GÓP Ý] Bản cũ lấy trung bình Precision/Recall@10,20,50 từ bảng per-user đã xuất.
# Bản dưới tính trực tiếp từ nhãn và thứ tự điểm từng query, thêm MRR và nDCG với K=10,20.
def ranking_formula(labels, scores, query_ids, ks=(10, 20)):
    records = []
    grouped = np.argsort(query_ids, kind='stable')
    grouped_queries = query_ids[grouped]
    bounds = np.r_[0, np.flatnonzero(np.diff(grouped_queries) != 0) + 1, len(grouped)]
    for begin, end in zip(bounds[:-1], bounds[1:]):
        ids = grouped[begin:end]
        query = query_ids[ids[0]]
        y = labels[ids][np.argsort(-scores[ids], kind='stable')]

        total = int(y.sum())
        assert total
        record = {'query_id': int(query), 'n_candidates': len(y), 'n_positive': total,
                  'mrr': 1 / (int(np.flatnonzero(y)[0]) + 1)}
        for k in ks:
            stop = min(k, len(y))
            hits = int(y[:stop].sum())
            discounts = 1 / np.log2(np.arange(stop) + 2)
            record[f'precision_at_{k}'] = hits / stop
            record[f'recall_at_{k}'] = hits / total

            record[f'ndcg_at_{k}'] = float(np.sum(y[:stop] * discounts) / np.sum(discounts[:min(total, stop)]))
        records.append(record)
    fields = [k for k in records[0] if k not in ('query_id', 'n_candidates', 'n_positive')]
    return records, {k: float(np.mean([r[k] for r in records])) for k in fields}

def resolve_source_path(root, original_path):
    """Tìm đường dẫn nguồn cho cả results/ và run_output/results/ trong gói."""
    path = Path(original_path)
    if path.is_file():
        return path
    root = Path(root).resolve()
    for parent in (root.parent, root.parent.parent, root.parent.parent.parent):
        candidate = parent / 'data' / path.name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Original source missing: {original_path}')

def check_source_graph(root, text):
    """Đọc lại hai CSV gốc; kiểm tra hướng follower→followed và mapping."""
    fingerprints = json.loads((root / 'source_fingerprints.json').read_text(encoding='utf-8'))
    paths = []
    for entry in fingerprints:
        path = resolve_source_path(root, entry['path'])
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        assert digest.hexdigest() == entry['sha256'], f'Source changed: {path}'
        paths.append(path)
    csv.field_size_limit(2**30)
    users = rows(paths[1])
    handles = sorted((r['handle'] or '').strip().lower() for r in users)
    assert len(set(handles)) == len(handles) == len(text)
    index = {h: i for i, h in enumerate(handles)}
    expected = set()
    with paths[0].open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            u = (record['handleSeguidor'] or '').strip().lower()
            v = (record['handle'] or '').strip().lower()
            if u in index and v in index and (u != v):
                expected.add((index[u], index[v]))
    provenance = json.loads((root / 'text_provenance.json').read_text(encoding='utf-8'))
    assert provenance['metadata']['uses_edge_labels'] is False
    assert provenance['mapping_and_documents_verified'] is True

    assert provenance['temporal_window_verified'] is False
    return handles, expected

# Kiểm tra lại dữ liệu, split, model và metric của lần chạy đầy đủ.
# [LOGIC] Đối chiếu kết quả thật với quy tắc thí nghiệm, không chỉ tin cờ completed.
# Đầu vào: output đầy đủ có cặp/nhãn, vector, model/checkpoint và metric đã lưu.
# Xử lý: kiểm hash/split/nhãn, tính lại feature/metric và replay điểm RF/GNN.
# Vì sao: bắt cạnh lộ vào context, chọn cấu hình sai hoặc bảng không khớp dự đoán.
# Đầu ra: independent_verification.json; kiểm toán cấu trúc không chứng minh hết leakage thời gian.
def verify_core(root, jobs=4):
    if type(jobs) is not int or jobs < 1:
        raise ValueError('jobs must be a positive integer')
    if not __debug__:
        raise RuntimeError('Do not run verification with Python -O: assertion checks would be disabled')
    start = time.perf_counter()
    root = Path(root)
    status = json.loads((root / 'run_status.json').read_text(encoding='utf-8'))
    assert status.get('completed') is True
    declared_seeds = verify_seed_coverage(root, status)
    aggregate_checks = verify_aggregate_tables(root, declared_seeds)
    text = np.load(root / 'frozen_text_vectors.npy', allow_pickle=False)
    np.testing.assert_allclose(np.linalg.norm(text, axis=1), 1., atol=3e-6)
    source_handles, source_edges = check_source_graph(root, text)
    result = {'success': False, 'seeds': [], 'declared_seeds_checked': declared_seeds,
              'aggregate_tables': aggregate_checks,
              'independence': 'Own labels/metrics/features/operators; trained decoder class reused only for replay'}
    for seed in declared_seeds:
        folder = root / f'seed{seed}'
        print(f'Independent verification: {folder.name}', flush=True)
        prepared = folder / 'prepared'
        assert [r['handle'] for r in rows(prepared / 'nodes.csv')] == source_handles
        context, _, _ = pair_rows(prepared / 'context_edges.csv')
        edges, _, _ = pair_rows(prepared / 'edges_directed.csv')
        observed = pairs_set(edges)
        assert observed == source_edges, 'Prepared graph differs from original directed CSV'
        positives = {s: pair_rows(prepared / (s + '_positive.csv'))[0] for s in ('train', 'validation', 'test')}
        assert len(observed) == len(edges)
        blocks = [pairs_set(context), *(pairs_set(positives[s]) for s in positives)]

        assert set.union(*blocks) == observed
        for i, block in enumerate(blocks):
            for earlier in blocks[:i]:
                assert not dyads(block) & dyads(earlier)
        train_p, train_y, _ = pair_rows(folder / 'train_pairs.csv')
        valid_p, valid_y, _ = pair_rows(folder / 'validation_pairs.csv')
        _, _, valid_prediction = pair_rows(folder / 'validation_predictions.csv')
        assert np.array_equal(pair_rows(folder / 'validation_predictions.csv')[0], valid_p)
        assert np.array_equal(pair_rows(folder / 'validation_predictions.csv')[1], valid_y)
        models = joblib.load(folder / 'classifiers.joblib')
        check_validation_choices(folder, valid_prediction, models)
        source = np.load(folder / 'source_vectors.npy', allow_pickle=False)
        target = np.load(folder / 'target_vectors.npy', allow_pickle=False)
        assert source.shape == target.shape == (len(text), 32)
        builder = IndependentFeatures(len(text), context, source, target, text)
        gnn = gnn_predictor(folder, context, builder, text, jobs)
        seed_result = {'seed': folder.name, 'protocols_checked': [], 'metric_rows': 0, 'replayed_probabilities': 0, 'ranking': []}
        seed_result['sampling'] = check_sampling_metadata(folder, context, observed, positives, builder)
        seed_result['replayed_probabilities'] += replay(valid_p, valid_prediction, models, builder, gnn)
        seed_result['metric_rows'] += check_binary_file(folder / 'validation_metrics.csv', valid_prediction, models['thresholds'])
        protocol = json.loads((folder / 'main_train_protocol.json').read_text(encoding='utf-8'))
        assert protocol['test_used_for_model_selection'] is False
        assert protocol['evaluation_profiles_share_identical_models_and_thresholds'] is True
        assert protocol['classifier_file_sha256'] == hashlib.sha256((folder / 'classifiers.joblib').read_bytes()).hexdigest()
        assert protocol['context_sha256'] == hashlib.sha256(np.ascontiguousarray(context).tobytes()).hexdigest()
        assert protocol['train_pairs_sha256'] == hashlib.sha256(np.ascontiguousarray(train_p).tobytes()).hexdigest()
        assert protocol['validation_pairs_sha256'] == hashlib.sha256(np.ascontiguousarray(valid_p).tobytes()).hexdigest()

        shared_scores = None
        for profile in ('random', 'joint_matched'):
            pf = folder / profile
            test_p, test_y, _ = pair_rows(pf / 'test_pairs.csv')
            pred_p, pred_y, prediction = pair_rows(pf / 'test_predictions.csv')
            assert np.array_equal(pred_p, test_p) and np.array_equal(pred_y, test_y)
            check_labels(context, observed, positives, {'train': (train_p, train_y), 'validation': (valid_p, valid_y), 'test': (test_p, test_y)})
            seed_result['protocols_checked'].append(profile)
            seed_result['metric_rows'] += check_binary_file(pf / 'metrics.csv', prediction, models['thresholds'])
            seed_result['replayed_probabilities'] += replay(test_p, prediction, models, builder, gnn)
            score_map = {tuple(p): {m: float(r[m]) for m in models['thresholds']} for p, r in zip(test_p, prediction)}
            if shared_scores is None:
                shared_scores = score_map
            else:
                for pair in shared_scores.keys() & score_map.keys():
                    for model in models['thresholds']:
                        close(shared_scores[pair][model], score_map[pair][model], 'common testpair fixedmodel',
                              atol=2e-6 if model == 'Directed_GraphSAGE' else 1e-10)
            reverse_mask = np.array([(int(v), int(u)) in observed for u, v in test_p]) & (test_y == 0)
            kinds = {'positive': test_y == 1, 'absent_dyad_negative': (test_y == 0) & ~reverse_mask,
                     'reverse_negative': reverse_mask, 'all_negative': test_y == 0}
            for difficulty in rows(pf / 'difficulty.csv'):
                mask = kinds[difficulty['kind']]
                f = builder.transform(test_p[mask])
                close(difficulty['two_hop_nonzero_fraction'], np.mean(f['structure'][:, 0] > 0), 'difficulty twohop')
                close(difficulty['mean_cosine'], np.mean(f['text'][:, 0]), 'difficulty cosine', atol=2e-7)
            index = {tuple(p): i for i, p in enumerate(test_p)}
            forward_ids = [i for i, (u, v) in enumerate(test_p) if test_y[i] and (int(v), int(u)) not in observed]
            reverse_ids = [index[tuple(test_p[i][::-1])] for i in forward_ids]
            for saved in rows(pf / 'orientation_metrics.csv'):
                model = saved['model']
                scores = np.array([float(r[model]) for r in prediction])
                delta = scores[forward_ids] - scores[reverse_ids]
                close(saved['paired_direction_win_rate_ties_half'], np.mean((delta > 0) + .5 * (delta == 0)), 'direction win')
                close(saved['n_dyads'], len(forward_ids), 'direction n')
        ranked_sets = []

        shuffle = np.load(folder / 'label_shuffle_predictions.npz', allow_pickle=False)
        joint_pairs, joint_y, _ = pair_rows(folder / 'joint_matched' / 'test_pairs.csv')
        assert np.array_equal(shuffle['pairs'], joint_pairs)
        assert np.array_equal(shuffle['labels'], joint_y)
        shuffle_rows = rows(folder / 'label_shuffle.csv')
        assert shuffle['scores'].shape == (len(joint_y), len(shuffle_rows))
        for column, saved in enumerate(shuffle_rows):
            result_metrics = binary_metrics(joint_y, shuffle['scores'][:, column], float(saved['threshold_from_validation']))
            for key, value in result_metrics.items():
                if key in saved:
                    close(saved[key], value, f'shuffle repeat {column}/{key}')
        seed_result['shuffle_metric_rows'] = len(shuffle_rows)
        for ratio in ('ratio10', 'ratio100'):
            pf = folder / ratio
            values = np.load(pf / 'predictions.npz', allow_pickle=False)
            pairs = values['pairs']
            labels = values['labels']
            query = values['query_ids']
            scores = values['scores']
            names = list(values['model_names'])
            assert pairs.shape == (len(labels), 2) and scores.shape == (len(labels), len(names))
            assert np.isfinite(scores).all() and len(pairs_set(pairs)) == len(pairs)
            assert np.array_equal(query, pairs[:, 0])
            test_positive = pairs_set(positives['test'])
            assert pairs_set(pairs[labels == 1]) == test_positive
            assert not (pairs_set(pairs[labels == 0]) & observed)

            non_test_dyads = dyads(context) | dyads(train_p) | dyads(valid_p)
            assert not (dyads(pairs) & non_test_dyads)
            assert all(u != v for u, v in pairs)
            ranked_sets.append(pairs_set(pairs))
            saved = {r['model']: r for r in rows(pf / 'metrics.csv')}
            for column, model in enumerate(names):
                per_query, aggregate = ranking_formula(labels, scores[:, column], query)
                aliases = {'mrr': ('mrr', 'MRR'), **{f'{m}_at_{k}': (f'{m}_at_{k}', f'{m}@{k}', f'{m}_{k}') for m in ('precision', 'recall', 'ndcg') for k in (10,20)}}
                for key, value in aggregate.items():
                    matching = [field for field in aliases[key] if field in saved[model]]
                    assert matching, f'Unknown ranking metric schema: {key}, {list(saved[model])}'
                    close(saved[model][matching[0]], value, f'{ratio}/{model}/{key}', atol=2e-10)

            ids = np.linspace(0, len(pairs) - 1, min(2048, len(pairs)), dtype=int)
            prediction = [{'u': int(pairs[i,0]), 'v': int(pairs[i,1]), **{str(m): float(scores[i,j]) for j,m in enumerate(names)}} for i in ids]
            seed_result['replayed_probabilities'] += replay(pairs[ids], prediction, models, builder, gnn)
            seed_result['ranking'].append({'profile': ratio, 'n_pairs': len(pairs), 'n_queries': len(np.unique(query)), 'models': len(names)})
        assert ranked_sets[0] <= ranked_sets[1], 'ratio10 is not a subset of ratio100'
        result['seeds'].append(seed_result)
        print(f'{folder.name}: labels, matching, selection, predictions and ranking verified', flush=True)
    assert result['seeds'], 'No seed outputs'
    result['success'] = True
    result['seconds'] = time.perf_counter() - start
    (root / 'independent_verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def read_pairs(path):
    values = read_rows(path)
    return np.array([(int(r['u']), int(r['v'])) for r in values], np.int64).reshape(-1, 2)

def pair_set(pairs):
    return set(map(tuple, np.asarray(pairs, np.int64).tolist()))

def dyad_set(pairs):
    return {(min(int(u),int(v)), max(int(u),int(v))) for u,v in pairs}

def positive_close(actual, expected, name, atol=2e-10):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=atol):
        raise AssertionError(f'{name}: saved={actual}, expected={expected}')

def fingerprint(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()

def independent_metrics(y, scores, threshold):
    """AP tính theo từng nhóm điểm hòa; AUC đếm cặp thắng, hòa tính nửa."""
    y, scores = np.asarray(y, np.int8), np.asarray(scores, float)
    assert len(y) == len(scores) and len(y) and np.isfinite(scores).all()
    pos, neg = int(y.sum()), int((y==0).sum())
    assert pos and neg
    order = np.argsort(-scores, kind='stable')
    sy, ss = y[order], scores[order]

    ends = np.r_[np.flatnonzero(np.diff(ss)!=0)+1, len(y)]
    ap = auc = 0.0
    before = seen_pos = 0
    for end in ends:
        group = sy[before:end]
        gp = int(group.sum())
        gn = len(group) - gp

        ap += gp/pos * ((seen_pos+gp)/end)
        auc += seen_pos*gn + .5*gp*gn
        seen_pos += gp
        before = int(end)
    pred=scores>=threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = pos - tp
    tn = neg - fp
    return {'n_pairs':len(y),'n_positive':pos,'n_negative':neg,
        'average_precision':ap,'roc_auc':auc/(pos*neg),
        'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/pos,
        'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'true_positive':tp,'false_positive':fp,'true_negative':tn,'false_negative':fn,
        'positive_prevalence':pos/len(y),'threshold_from_validation':float(threshold)}

def independent_positive_features(source, seed, text):
    folder=source/f'seed{seed}'
    context=read_pairs(folder/'prepared/context_edges.csv')
    observed=pair_set(read_pairs(folder/'prepared/edges_directed.csv'))
    outgoing=[set() for _ in range(len(text))]
    incoming=[set() for _ in range(len(text))]
    for u,v in context:
        outgoing[int(u)].add(int(v))
        incoming[int(v)].add(int(u))
    result={}
    for split in ('train','validation','test'):
        values=[]
        for u,v in read_pairs(folder/f'prepared/{split}_positive.csv'):
            u,v=int(u),int(v)
            values.append({'u':u,'v':v,'two_hop':len(outgoing[u]&incoming[v]),
                'cosine':float(np.sum(text[u]*text[v])),
                'cold_endpoint':len(outgoing[u])==0 or len(incoming[v])==0,
                'source_out_degree':len(outgoing[u]),'target_in_degree':len(incoming[v]),
                'reciprocal_in_snapshot':(v,u) in observed})
        result[split]=values
    return result, context, observed

# Kiểm tra lại ngưỡng phân nhóm, cặp dương/âm và metric theo nhóm.
# [LOGIC] Kiểm tra nhóm cạnh được tạo đúng trước khi diễn giải nhóm nào khó/dễ.
# Đầu vào: kết quả core và positive_audit đã xuất, phải đủ mọi seed của nguồn.
# Xử lý: dựng lại feature, Q25/Q75 TRAIN, thành viên nhóm và đúng cặp âm matched.
# Vì sao: nhóm/cặp bị chọn sai có thể làm metric đẹp hơn dù điểm mô hình không đổi.
# Đầu ra: đối chiếu count/metric/summary/hash và ghi independent_verification.json.
# [BỔ SUNG SAU GÓP Ý] Tự dựng lại đặc trưng, mặt nạ nhóm độ khó và mẫu âm ghép để so với bảng audit đã ghi.
def verify_positive(source, audit):
    if not __debug__:
        raise RuntimeError('Verification requires assertions; do not use python -O')
    started = time.perf_counter()
    source = Path(source).resolve()
    audit = Path(audit).resolve()
    status=json.loads((audit/'run_status.json').read_text(encoding='utf-8'))
    source_status=json.loads((source/'run_status.json').read_text(encoding='utf-8'))
    seeds=validate_seeds(source_status['seeds'])
    if not source_status.get('completed') or set(validate_seeds(status['seeds']))!=set(seeds):
        raise ValueError('Positive audit must cover all seeds declared by source results')
    expected_dirs={f'seed{s}' for s in seeds}
    if {p.name for p in audit.glob('seed*') if p.is_dir()}!=expected_dirs:
        raise ValueError('Positive audit seed directories differ from declared source seeds')
    assert status['completed'] and status['original_full_positive_set_preserved']
    assert not status['trained_new_models'] and not status['groups_selected_using_model_test_scores']

    hashes=json.loads((audit/'source_checksums.json').read_text(encoding='utf-8'))
    for rel,expected in hashes.items():
        assert fingerprint(source/rel)==expected['sha256'],f'Source changed: {rel}'
    text=np.load(source/'frozen_text_vectors.npy',allow_pickle=False)
    text=text/np.linalg.norm(text,axis=1,keepdims=True)
    verified = []
    all_actual = []
    all_counts = []
    for seed in status['seeds']:
        folder = source / f'seed{seed}'
        dest = audit / f'seed{seed}'
        features,context,observed=independent_positive_features(source,seed,text)
        context_dyads=dyad_set(context)
        assert not (dyad_set([(r['u'],r['v']) for r in features['test']])&context_dyads)

        q25,q75=np.quantile([r['cosine'] for r in features['train']],[.25,.75])
        thresholds=json.loads((dest/'thresholds.json').read_text(encoding='utf-8'))
        positive_close(thresholds['semantic_q25_from_train_positive'],q25,'train q25',2e-7)
        positive_close(thresholds['semantic_q75_from_train_positive'],q75,'train q75',2e-7)
        assert thresholds['threshold_fit_split']=='train_positive_only'
        assert thresholds['group_selection_uses_model_scores'] is False
        groups={name:[] for name in ('all','structure_no_twohop','structure_with_twohop',
            'semantic_low_q25','semantic_mid_q25_q75','semantic_high_q75',
            'both_weak','both_strong','cold_endpoint','both_weak_warm','both_weak_cold')}
        memberships={}
        for row in features['test']:
            pair = (row['u'], row['v'])
            no_path = row['two_hop'] == 0
            low = row['cosine'] <= q25
            high = row['cosine'] >= q75 and (not low)
            weak = no_path and low
            cold = row['cold_endpoint']
            active={'all':True,'structure_no_twohop':no_path,'structure_with_twohop':not no_path,
                'semantic_low_q25':low,'semantic_mid_q25_q75':not low and not high,
                'semantic_high_q75':high,'both_weak':weak,'both_strong':not no_path and high,
                'cold_endpoint':cold,'both_weak_warm':weak and not cold,'both_weak_cold':weak and cold}
            memberships[pair]=active
            for group,flag in active.items():
                if flag:
                    groups[group].append(pair)
        saved_features=read_rows(dest/'positive_difficulty.csv')
        assert len(saved_features)==len(features['test'])
        feature_lookup={(r['u'],r['v']):r for r in features['test']}
        for row in saved_features:
            p = (int(row['source']), int(row['target']))
            expected = feature_lookup[p]
            for key in ('cosine','two_hop','source_out_degree','target_in_degree'):
                positive_close(row[key],expected[key],f'positive feature {key}',2e-7)
            for group, flag in memberships[p].items():
                assert (row[group] == 'True') == flag
        matching_json=json.loads((folder/'negative_sampling.json').read_text(encoding='utf-8'))
        matching={(int(r['source']),int(r['positive_target'])):(int(r['source']),int(r['negative_target']))
            for r in matching_json['matches'] if r['split']=='test'}
        prediction=read_rows(folder/'joint_matched/test_predictions.csv')
        index={(int(r['u']),int(r['v'])):r for r in prediction}
        models=[k for k in prediction[0] if k not in ('u','v','label')]
        frozen_thresholds={r['model']:float(r['threshold_from_validation'])
            for r in read_rows(folder/'joint_matched/metrics.csv')}
        original_positive={p for p,r in index.items() if int(r['label'])==1}

        assert set(groups['all'])==original_positive
        saved_members={}
        for r in read_rows(dest/'group_pairs.csv'):
            key = (r['group'], r['scheme'])
            value = (int(r['u']), int(r['v']), int(r['label']))
            existing=saved_members.setdefault(key,set())
            assert value not in existing, 'Repeated group member'
            existing.add(value)
        metrics_rows=read_rows(dest/'metrics.csv')
        metric_lookup={(r['group'],r['scheme'],r['model']):r for r in metrics_rows}
        assert len(metric_lookup)==len(metrics_rows),'Duplicate per-seed positive metric rows'
        counts_lookup={(r['group'],r['scheme']):r for r in read_rows(dest/'groups.csv')}
        calculated=[]
        for group,positives in groups.items():
            for scheme in ('balanced_matched','matched_plus_reverse'):
                expected=[]
                for u,v in positives:
                    a, b = matching[u, v]
                    assert a == u and (a, b) not in observed and ((b, a) not in observed)
                    expected.extend([(u,v,1),(a,b,0)])
                    if scheme == 'matched_plus_reverse' and (v, u) not in observed:
                        expected.append((v, u, 0))
                assert len(set(expected))==len(expected)
                assert saved_members.get((group,scheme),set())==set(expected)
                pos = len(positives)
                neg = len(expected) - pos
                count=counts_lookup[group,scheme]
                positive_close(count['n_positive'],pos,'group positive count')
                positive_close(count['n_negative'],neg,'group negative count')
                if not pos:
                    continue

                if scheme == 'balanced_matched':
                    assert pos == neg
                if group == 'all' and scheme == 'matched_plus_reverse':
                    assert {(u, v) for u, v, y in expected} == set(index)
                y=np.array([label for u,v,label in expected],np.int8)
                for model in models:
                    s=np.array([float(index[u,v][model]) for u,v,label in expected])
                    for u, v, label in expected:
                        assert int(index[u, v]['label']) == label

                    metric=independent_metrics(y,s,frozen_thresholds[model])
                    tpr = metric['recall']
                    tnr = metric['true_negative'] / neg
                    metric.update(positive_recall_at_fixed_validation_threshold=tpr,
                        negative_false_positive_rate_at_fixed_validation_threshold=1-tnr,
                        specificity=tnr,balanced_accuracy=(tpr+tnr)/2)
                    saved=metric_lookup[group,scheme,model]
                    for key, value in metric.items():
                        positive_close(saved[key], value, f'{seed}/{group}/{scheme}/{model}/{key}')
                    calculated.append({'seed':seed,'group':group,'scheme':scheme,'model':model,**metric})
        orientation=read_rows(dest/'orientation_metrics.csv')
        for saved in orientation:
            selected=[(u,v) for u,v in groups[saved['group']] if (v,u) not in observed]
            model = saved['model']
            wins = []
            for u,v in selected:
                a,b=float(index[u,v][model]),float(index[v,u][model])
                wins.append(1. if a>b else .5 if a==b else 0.)
            positive_close(saved['n_one_way_dyads'],len(wins),'orientation count')
            positive_close(saved['paired_direction_win_rate_ties_half'],np.mean(wins),'orientation wins')
        all_actual.extend(calculated)
        verified.append({'seed':seed,'original_test_positives':len(original_positive),
            'groups':{g:len(p) for g,p in groups.items()},'metrics_recomputed':len(calculated),
            'group_pair_memberships_checked':sum(len(v) for v in saved_members.values()),
            'orientation_rows_checked':len(orientation)})

    global_rows=read_rows(audit/'metrics_all_seeds.csv')
    key_fields=('seed','group','scheme','model')
    key=lambda r:tuple(str(r[k]) for k in key_fields)
    expected_global = {key(r): r for r in all_actual}
    saved_global = {key(r): r for r in global_rows}
    assert len(saved_global)==len(global_rows) and saved_global.keys()==expected_global.keys()
    for k,reference in expected_global.items():
        saved = saved_global[k]
        assert set(saved) == set(reference)
        for field,value in reference.items():
            if field in key_fields:assert str(saved[field])==str(value)
            else:positive_close(saved[field],value,f'global positive metric {field}')
    summary=read_rows(audit/'metrics_summary.csv')
    grouped={}
    for r in all_actual:
        grouped.setdefault((r['group'], r['scheme'], r['model']), []).append(r)
    summary_keys={(r['group'],r['scheme'],r['model']) for r in summary}
    assert len(summary_keys)==len(summary) and summary_keys==grouped.keys(),'Positive summary coverage mismatch'
    numeric=('n_positive','n_negative','positive_prevalence','average_precision','roc_auc','f1',
        'positive_recall_at_fixed_validation_threshold','negative_false_positive_rate_at_fixed_validation_threshold',
        'specificity','balanced_accuracy')
    expected_columns={'group','scheme','model','n_seeds'}|{k+s for k in numeric for s in ('_mean','_std')}
    for saved in summary:
        assert set(saved)==expected_columns,'Positive summary columns mismatch'
        values=grouped[saved['group'],saved['scheme'],saved['model']]
        assert int(saved['n_seeds'])==len(values)
        for key in values[0]:
            if key in ('seed', 'group', 'scheme', 'model') or key + '_mean' not in saved:
                continue
            a=np.array([r[key] for r in values],float)
            positive_close(saved[key+'_mean'],a.mean(),f'summary {key} mean')
            if len(a)>1:positive_close(saved[key+'_std'],a.std(ddof=1),f'summary {key} std')
            else:assert saved[key+'_std'] in ('',None),'Single-seed std must be blank'

    result={'success':True,'seeds':verified,'source_hashes_verified':len(hashes),
        'group_thresholds_use_train_only':True,'model_scores_and_thresholds_frozen':True,
        'independent_formulas':True,'seconds':time.perf_counter()-started,
        'limitations':['Proxy difficulty is not guaranteed difficulty.',
            'No additional training; existing held-out predictions are stratified.',
            'Temporal text provenance remains unresolved.']}
    (audit/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

# Kiểm tra lại việc chọn ngưỡng validation và kết quả test.
# [LOGIC] Kiểm tra ngưỡng được chọn từ validation và áp nhất quán lên test.
# Đầu vào: điểm validation/test và ba chính sách ngưỡng đã lưu.
# Xử lý: chọn lại ngưỡng bằng sklearn ROC rồi tính metric bằng công thức verifier riêng.
# Vì sao: phát hiện chọn ngưỡng bằng test hoặc tổng hợp mean/SD sai; không tối ưu lại model.
# Đầu ra: independent_verification.json của threshold audit khi mọi đối chiếu đạt.
# [BỔ SUNG SAU GÓP Ý] Tính lại lựa chọn ngưỡng từ validation và các chỉ số phát sinh khi áp lên test.
def verify_threshold(results,out):
    """Đối chiếu lựa chọn bằng sklearn ROC và metric bằng công thức verifier riêng."""
    if not __debug__:
        raise RuntimeError('Verification requires assertions; do not use python -O')
    results = Path(results)
    out = Path(out)
    status = json.loads((out / 'run_status.json').read_text(encoding='utf-8'))
    assert status['completed']
    source_status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    assert source_status['completed'] and set(validate_seeds(status['seeds']))==set(validate_seeds(source_status['seeds']))
    assert {p.name for p in out.glob('seed*') if p.is_dir()}=={f'seed{s}' for s in status['seeds']}
    for rel, h in json.loads((out / 'source_checksums.json').read_text(encoding='utf-8')).items():
        assert threshold_fingerprint(results / rel) == h
    n = 0
    recomputed = []
    for seed in status['seeds']:
        f = results / f'seed{seed}'
        dest = out / f'seed{seed}'
        val = threshold_read(f / 'validation_predictions.csv')
        y = np.array([int(r['label']) for r in val])
        chosen = json.loads((dest / 'thresholds.json').read_text(encoding='utf-8'))
        assert set(chosen)==set(val[0])-{'u','v','label'},'Threshold model coverage mismatch'
        originals={r['model']:float(r['threshold_from_validation']) for r in threshold_read(f/'validation_metrics.csv')}
        for model,policies in chosen.items():
            s = np.array([float(r[model]) for r in val])
            fpr, tpr, t = roc_curve(y, s, drop_intermediate=False)
            t[0] = np.nextafter(s.max(), np.inf)
            ba = (tpr + 1 - fpr) / 2
            best=max(range(len(t)),key=lambda i:(ba[i],t[i]))
            feasible=np.flatnonzero(fpr<=.1+1e-15)
            constrained=max(feasible,key=lambda i:(tpr[i],-fpr[i],t[i]))
            assert policies['f1_validation']==originals[model]
            assert policies['balanced_accuracy_validation']==t[best]
            assert policies['fpr10_validation']==t[constrained]
        for profile in ('random','joint_matched'):
            test = threshold_read(f / profile / 'test_predictions.csv')
            yt = np.array([int(r['label']) for r in test])
            saved=[r for r in threshold_read(dest/'metrics.csv') if r['profile']==profile]
            assert len(saved)==len(chosen)*3
            for row in saved:
                model = row['model']
                threshold = chosen[model][row['policy']]
                scores=np.array([float(r[model]) for r in test])
                metric=independent_metrics(yt,scores,threshold)
                p = metric['n_positive']
                negative = metric['n_negative']
                metric.update(positive_recall=metric['true_positive']/p,
                    negative_false_positive_rate=metric['false_positive']/negative,
                    specificity=metric['true_negative']/negative,
                    balanced_accuracy=(metric['true_positive']/p+metric['true_negative']/negative)/2)
                for key,value in metric.items():
                    if key in row:
                        assert np.isclose(float(row[key]), value, rtol=0, atol=2e-10), (key, row[key], value)
                expected_row={'seed':seed,'profile':profile,'model':model,'policy':row['policy'],
                    **{k:value for k,value in metric.items() if k!='recall'}}
                assert set(row)==set(expected_row),'Threshold metric columns differ'
                recomputed.append(expected_row)
                n+=1
    global_rows = threshold_read(out / 'metrics_all_seeds.csv')
    key_fields = ('seed', 'profile', 'model', 'policy')
    key=lambda r:tuple(str(r[k]) for k in key_fields)
    global_lookup = {key(r): r for r in global_rows}
    expected = {key(r): r for r in recomputed}
    assert len(global_lookup)==len(global_rows) and global_lookup.keys()==expected.keys()
    groups=defaultdict(list)
    for k,r in expected.items():
        assert set(global_lookup[k])==set(r)
        for field,value in r.items():
            if field not in key_fields:
                assert np.isclose(float(global_lookup[k][field]), value, atol=2e-10, rtol=0)
        groups[r['profile'],r['model'],r['policy']].append(r)
    summary = threshold_read(out / 'metrics_summary.csv')
    summary_lookup = {(r['profile'], r['model'], r['policy']): r for r in summary}
    assert len(summary_lookup)==len(summary) and summary_lookup.keys()==groups.keys()
    for key,rr in groups.items():
        saved = summary_lookup[key]
        assert int(saved['n_seeds']) == len(rr)
        for field in ('roc_auc','average_precision','positive_recall','negative_false_positive_rate','balanced_accuracy','precision','f1'):
            values=np.array([r[field] for r in rr])
            assert np.isclose(float(saved[field+'_mean']),values.mean(),atol=2e-10,rtol=0)
            if len(values)>1:assert np.isclose(float(saved[field+'_std']),values.std(ddof=1),atol=2e-10,rtol=0)
            else:assert saved[field+'_std'] in ('',None)
    result={'success':True,'seeds':status['seeds'],'metric_rows_recomputed':n,
        'selection_verified_with_independent_ROC_implementation':True,'source_hashes_verified':True}
    threshold_save_json(out / 'independent_verification.json', result)
    return result

# Kiểm tra tính tái lập và hash của bằng chứng đã xuất.
# [LOGIC] Kiểm tính tái lập và toàn vẹn của bảng bằng chứng dùng viết báo cáo.
# Đầu vào: nguồn core/phân nhóm và proposal_evidence đã xuất.
# Xử lý: DÙNG LẠI proposal_derive để tạo byte dự kiến, so file, ngưỡng và hash nguồn/code.
# Vì sao: đây là kiểm tái lập cùng hàm dựng bảng, không phải thuật toán kiểm chứng độc lập hoàn toàn.
# Đầu ra: independent_verification.json; sửa chú thích đổi hash nên không sửa provenance cũ để ép khớp.
# [BỔ SUNG SAU GÓP Ý] Kiểm tra giá trị và nguồn của bảng bằng chứng đã xuất trước khi dùng trong báo cáo.
def verify_proposal(results, positive, output):
    """Tính lại toàn bộ bảng và kiểm cả byte/hash, không tin cờ completed đơn lẻ."""
    results, positive, output = map(lambda p: Path(p).resolve(), (results, positive, output))
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output)
           for source in (results, positive)):
        raise ValueError("Output must be separate from source")
    seeds, paths = proposal_source_inventory(results, positive)
    provenance = json.loads((output / "evidence_provenance.json").read_text(encoding="utf-8"))
    if provenance.get("seeds") != seeds or not provenance.get("completed"):
        raise ValueError("Export provenance seed coverage/completion mismatch")
    hashes = {name: proposal_sha256(path) for name, path in paths.items()}
    if provenance.get("source_sha256") != hashes:
        raise ValueError("Source hashes differ from exported provenance")
    outputs, thresholds = proposal_derive(results, positive, seeds)
    if set(provenance.get("output_sha256", {})) != set(outputs):
        raise ValueError("Output coverage mismatch")
    for name, expected in outputs.items():
        if (output / name).read_bytes() != expected or proposal_sha256(output / name) != provenance["output_sha256"][name]:
            raise ValueError(f"Derived output differs: {name}")
    if {name: proposal_sha256(path) for name, path in paths.items()} != hashes:
        raise ValueError("Source files changed during verification")
    if provenance.get("thresholds_from_saved_models") != thresholds:
        raise ValueError("Saved validation threshold provenance mismatch")
    if provenance.get("script_sha256") != proposal_sha256(Path(__file__).with_name('summarize_results.py')):
        raise ValueError("Exporter code differs from recorded script")
    result = {"success": True, "seeds": seeds, "derived_files_recomputed": len(outputs),
        "source_files_hashed": len(paths), "source_unchanged": True,
        "no_training_or_prediction": True, "version": PROPOSAL_VERSION}
    (output / "independent_verification.json").write_bytes(proposal_json_bytes(result))
    return result

# ĐIỂM BẮT ĐẦU: nhận tham số và gọi các bước theo thứ tự.
def main(argv=None):
    """Chọn đúng bước kiểm toán; không huấn luyện, không sửa bảng nguồn.

    core: kiểm cả dữ liệu, model selection, inference replay và ranking.
    positive: tính lại nhóm dương/âm và metric bằng công thức riêng.
    threshold: đối chiếu lựa chọn trên validation bằng sklearn ROC.
    export: tính lại bảng báo cáo, đối chiếu byte/hash và nguồn exporter.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('core','positive','threshold','export'),default='core')
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--positive-results','--positive','--audit',dest='positive_results',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args(argv)
    if args.stage=='core':
        value=verify_core(args.results,args.jobs)
    elif args.stage=='positive':
        destination=args.out or args.positive_results
        if destination is None:
            parser.error('--out hoặc --positive-results bắt buộc cho positive')
        value=verify_positive(args.results,destination)
    elif args.stage=='threshold':
        if args.out is None:
            parser.error('--out bắt buộc cho threshold')
        value=verify_threshold(args.results,args.out)
    else:
        if args.out is None:
            parser.error('--out bắt buộc cho export')
        positive=args.positive_results or args.results.resolve().parent/'positive_audit_results'
        value=verify_proposal(args.results,positive,args.out)
    print(json.dumps(value,ensure_ascii=False,indent=2))
    return value

if __name__=='__main__':
    main()
