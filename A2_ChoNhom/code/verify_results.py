#!/usr/bin/env python3
"""Kiểm toán kết quả sau góp ý, phát triển từ verify_results.py giữa kỳ.

Bốn bước kiểm được gom theo chức năng; công thức độc lập và inference replay
được giữ nguyên. Các cạnh và nhãn vẫn có hướng; dyad chỉ dùng chặn rò rỉ.
Ví dụ: python code/verify_results.py --stage core --results run_output/results
Không chạy Python -O vì các assert là điều kiện bắt buộc của kiểm toán."""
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
import sys
CODE_DIR = Path(__file__).resolve().parent
# Các mô-đun đánh giá và huấn luyện nằm cùng thư mục code/.
from run_pipeline import validate_seeds
from summarize_results import (threshold_read, threshold_save_json, threshold_fingerprint, proposal_source_inventory, proposal_sha256, proposal_derive, proposal_json_bytes, PROPOSAL_VERSION)

# [SAU-GK] Các kiểm toán nằm trong một file gốc. Không có module mã ẩn.
# Đầu vào là kết quả đã lưu; chỉ ghi JSON xác nhận sau khi mọi phép kiểm đạt.



# ==================== CT10a | Kiểm toán huấn luyện, split, metric và ranking ====================
# HƯỚNG DẪN KIỂM TOÁN KẾT QUẢ ĐÃ LƯU, KHÔNG HUẤN LUYỆN MỚI.
# Lệnh: python evaluation/verify_results.py --stage core --results results_chay_moi --jobs 4
# Đầu vào: toàn bộ kết quả run_pipeline.py cùng hai CSV nguồn (hoặc data/ trong ZIP).
# Đầu ra: results_chay_moi/independent_verification.json với từng seed và số
# bản ghi đã kiểm; chỉ success=True khi tất cả phép kiểm đều vượt qua.
# Đọc chính: check_source_graph -> check_labels -> check_sampling_metadata ->
# check_validation_choices -> check_binary_file/replay -> ranking_formula.
# Các công thức metric, đặc trưng và graph operator được dựng lại riêng.
# Lớp decoder GNN đã huấn luyện chỉ được dùng để nạp và đối chiếu inference.
# Metric được tính từ điểm ĐÃ LƯU, vì cộng cây RF song song có thể làm thay
# đổi vài chữ số cuối và cách tách nhóm hòa điểm; replay so xác suất với
# sai số nhỏ được quy định rõ. Không sửa kết quả để làm cho kiểm tra đạt.
# Kiểm toán này không kiểm được timestamp bài đăng khi thiếu dữ liệu thô.
# """Kiểm tra độc lập kết quả robust: nhãn/cạnh, metric, ranking và dự đoán.
# 
# Không huấn luyện lại hay sửa kết quả. Các công thức metric và đặc trưng được
# viết lại ở đây để tránh chỉ gọi lại chính hàm vừa sinh kết quả. Replay model
# so sánh xác suất với sai số số thực; metric được tính CHÍNH XÁC từ CSV/NPZ đã
# lưu, vì thứ tự cộng cây RF có thể làm vỡ các nhóm điểm bằng nhau.
# """




# Danh sách phương pháp của protocol này. Kiểm tra đủ phương pháp tránh báo
# thành công khi một bảng bị cắt mất hàng hoặc thiếu baseline GNN.
REQUIRED_MODELS = frozenset(('Random', 'Directed_TwoHop', 'Directed_Jaccard',
    'Directed_AdamicAdar', 'PA_OutIn', 'Directed_RA', 'Text_SBERT',
    'Reverse_Edge_Control', 'Structural_LR', 'Structural_RF', 'DirectedWalk_LR',
    'Structure_DirectedWalk_RF', 'Structure_Text_RF', 'DirectedWalk_Text_RF',
    'Fusion_RF', 'Directed_GraphSAGE'))


# [GK-CU BEGIN root-05]
# Nguon GK: verify_results.py:20-41; luu nguyen van, KHONG thuc thi.
# [GIU-NGUYEN + MO-RONG] GK da kiem partition/negative/targetcontext. Ban moi them directed/dyad, seedcoverage va aggregate.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# |     """Đối chiếu một thư mục seed và ghi verification.json nếu mọi bước đều qua."""
# |     # 1. Đọc cấu hình và các cạnh đã lưu để dựng lại tập dữ liệu cần kiểm tra.
# |     manifest = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
# |     prepared = folder / 'prepared'
# |     edges = {tuple(pair) for pair in pd.read_csv(prepared / 'edges_clean.csv').to_numpy().tolist()}
# |     message = {tuple(pair) for pair in pd.read_csv(prepared / 'message_edges.csv').to_numpy().tolist()}
# |     positives, negatives = set(), set()
# |     pairs_by_split = {}
# |     # 2. Mỗi tập phải cân bằng 1:1, không trùng mẫu và không đưa cạnh mục tiêu vào ngữ cảnh.
# |     for name in ('train', 'validation', 'test'):
# |         table = pd.read_csv(prepared / f'{name}_pairs.csv')
# |         pos = {tuple(pair) for pair in table.loc[table.label.eq(1), ['u', 'v']].to_numpy().tolist()}
# |         neg = {tuple(pair) for pair in table.loc[table.label.eq(0), ['u', 'v']].to_numpy().tolist()}
# |         assert len(pos) == len(neg) == len(table) // 2
# |         assert not (pos & positives or neg & negatives or pos & message or neg & edges)
# |         positives |= pos
# |         negatives |= neg
# |         pairs_by_split[name] = table
# |     assert positives | message == edges
# |     checks = {'saved_splits_partition_observed_edges': True,
# |               'saved_negatives_are_disjoint_and_not_observed_edges': True,
# |               'saved_supervision_edges_absent_from_context': True}
# [GK-CU END root-05]
# [CAU-TRUC CT10] [PROPOSAL: muc 4, 8.1; TN3]
# [CONG-THUC V01] set(seed_folders) == set(seed_declared), khong chi subset.
# Day la kiem tra day du bang chung; thieu seed khong duoc bao pass3seed.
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


# [CAU-TRUC CT10] [CONG-THUC V02] saved_mean==sum(x_seed)/S;
# saved_std==sqrt(sum((x_seed-mean)^2)/(S-1)) voi S>=2, trong atol da khai bao.
# Bat missing/duplicate/nonfinite va khong de bang tong hop sai vuot qua kiem tra
# chi vi tung seed van dung. Khong day la phep kiem dinh y nghia thong ke.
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


# Đọc CSV thành dict để các phép kiểm độc lập dùng cùng dữ liệu đã lưu.
def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


# Trả pairs (n,2), labels (n,) nếu có, và bản ghi gốc chứa điểm các model.
def pair_rows(path):
    values = rows(path)
    pairs = np.asarray([(int(r['u']), int(r['v'])) for r in values], dtype=np.int64).reshape(-1, 2)
    labels = np.asarray([int(r['label']) for r in values], dtype=np.int8) if values and 'label' in values[0] else None
    return pairs, labels, values


# Giữ hướng cạnh khi tạo set; dùng kiểm cạnh có tồn tại/được lặp hay không.
def pairs_set(pairs):
    return set(map(tuple, np.asarray(pairs, dtype=np.int64).tolist()))


# Tạo cặp tài khoản chuẩn hóa chỉ phục vụ chặn rò rỉ giữa block.
# Không biến graph đầu vào thành vô hướng.
def dyads(pairs):
    return {(min(int(u), int(v)), max(int(u), int(v))) for u, v in pairs}


# Kiểm chênh lệch số thực bằng sai số tuyệt đối cố định; quá sai số sẽ báo lỗi.
def close(actual, expected, name, atol=2e-10):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=atol):
        raise AssertionError(f'{name}: saved {actual!r}, recomputed {expected!r}')


# Tự tính AP, ROC-AUC và TP/FP/TN/FN từ điểm đã lưu.
# AP không phải accuracy; AP ngẫu nhiên phụ thuộc tỷ lệ dương của tập đánh giá.
# [GK-CU BEGIN root-06]
# Nguon GK: verify_results.py:64-82; luu nguyen van, KHONG thuc thi.
# [GIU-NGUYEN + MO-RONG] GK da tinh lai AP/AUC/F1 tu predictions; nay kiem nhieu profile/model va replay.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# |     metrics = pd.read_csv(folder / 'metrics.csv', float_precision='round_trip')
# |     truth = predictions.label.to_numpy()
# |     for row in metrics.loc[metrics.split.eq('test')].itertuples():
# |         scores = predictions[row.model].to_numpy()
# |         assert math.isclose(roc_auc_score(truth, scores), row.roc_auc, abs_tol=1e-9)
# |         assert math.isclose(average_precision_score(truth, scores), row.average_precision, abs_tol=1e-9)
# |         predicted = scores >= row.threshold_from_validation
# |         tp = int(((truth == 1) & predicted).sum())
# |         fp = int(((truth == 0) & predicted).sum())
# |         fn = int(((truth == 1) & ~predicted).sum())
# |         expected_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
# |         assert math.isclose(expected_f1, row.f1, abs_tol=1e-10)
# |         val = metrics.loc[metrics.model.eq(row.model) & metrics.split.eq('validation')].iloc[0]
# |         assert math.isclose(val.threshold_from_validation, row.threshold_from_validation)
# |     checks['saved_test_metrics_recompute_from_predictions'] = True
# |     # Mô hình được chọn phải thắng trên validation AP, không dựa vào test AP.
# |     valid = metrics.loc[metrics.split.eq('validation')]
# |     selected = valid.loc[valid.average_precision.idxmax(), 'model']
# |     assert selected == manifest['selected_model_by_validation_ap']
# [GK-CU END root-06]
# [CAU-TRUC CT10] [CONG-THUC V03]
# yhat=1[score>=tau_val]; P=TP/(TP+FP); R=TP/(TP+FN);
# F1=2TP/(2TP+FP+FN); AP=sum_groups(delta_recall*precision).
# AUC=Pr(score_pos>score_neg)+0.5*Pr(score_pos=score_neg).
# Tinh lai doc lap tu score/label; khong dung nhan test chon tau hoac model.
def binary_metrics(y, score, threshold):
    """AP gom các điểm bằng nhau; AUC đếm thắng/thua với tie = một nửa."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    assert len(y) == len(score) and np.isfinite(score).all()
    positives, negatives = int(y.sum()), int((y == 0).sum())
    assert positives and negatives
    order = np.argsort(-score, kind='stable')
    sorted_y, sorted_score = y[order], score[order]
    # AP phải gom hòa điểm giống định nghĩa chuẩn, không tùy thứ tự các hàng có cùng score.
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
        p = int(group.sum()); n = len(group) - p
        # Với thứ tự giảm dần, dương đã thấy thắng âm hiện tại; dương và âm cùng điểm thắng nửa.
        correct_pairs += seen_pos * n + .5 * p * n
        seen_pos += p; before = int(end)
    predicted = score >= float(threshold)
    tp = int(np.sum(predicted & (y == 1))); fp = int(np.sum(predicted & (y == 0)))
    tn = negatives - fp; fn = positives - tp
    return {'average_precision': ap, 'roc_auc': correct_pairs / (positives * negatives),
            'precision': tp / (tp + fp) if tp + fp else 0.,
            'recall': tp / positives, 'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            'true_positive': tp, 'false_positive': fp, 'true_negative': tn, 'false_negative': fn,
            'n_pairs': len(y), 'n_positive': positives, 'n_negative': negatives}


# Đọc từng dòng metric đã xuất, tự tính lại từ prediction CSV và so từng giá trị.
# Ngưỡng phải đúng ngưỡng validation được lưu cùng bộ model.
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


# Kiểm ngưỡng đạt F1 validation tốt nhất và cấu hình thắng theo AP validation.
# Không dùng AP/F1 test để xác nhận hoặc thay đổi lựa chọn đã được chốt.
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
        # Kiểm lựa chọn trên validation, không tính lại ngưỡng từ test để tăng F1.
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


# Bộ đặc trưng kiểm toán được viết độc lập với Features của pipeline huấn luyện.
# [CAU-TRUC CT05/CT10] [CONG-THUC V04]
# Tu dung lai S7=[C,J,AA,dout(u)*din(v),RA,dout(u),din(v)] tu context;
# E64=[source[u]*target[v] || abs(source[u]-target[v])]; T3=[cos,1,0].
# Khong goi lai Features.transform can duoc kiem tra, de tranh lap cung loi.
class IndependentFeatures:
    # Dựng các tập hàng xóm, bậc vào/ra từ context cho bộ đặc trưng kiểm tra độc lập.
    def __init__(self, n, context, source, target, text):
        self.outgoing = [set() for _ in range(n)]
        self.incoming = [set() for _ in range(n)]
        for u, v in context:
            self.outgoing[int(u)].add(int(v)); self.incoming[int(v)].add(int(u))
        self.dout = np.array([len(x) for x in self.outgoing], np.float32)
        self.din = np.array([len(x) for x in self.incoming], np.float32)
        self.source, self.target, self.text = source, target, text
        self.total = self.dout + self.din

    # Tự tạo lại S7 + E64 + T3 = 74 đặc trưng cho từng cặp có hướng.
    # Nguồn/đích dùng hai vai trò embedding khác nhau nên phép đổi u,v có ý nghĩa.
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
        # 32 tích theo chiều + 32 trị tuyệt đối sai khác = 64 đặc trưng cặp theo vai trò source/target.
        embedding = np.column_stack((self.source[u] * self.target[v], np.abs(self.source[u] - self.target[v])))
        text = np.column_stack(((self.text[u] * self.text[v]).sum(1), np.ones(len(pairs)), np.zeros(len(pairs)))).astype(np.float32)
        return {'structure': structure, 'embedding': embedding, 'text': text,
                'structure_embedding': np.column_stack((structure, embedding)),
                'structure_text': np.column_stack((structure, text)),
                'embedding_text': np.column_stack((embedding, text)),
                'fusion': np.column_stack((structure, embedding, text))}


# Nạp checkpoint; dựng mean-operator incoming/outgoing bằng công thức riêng.
# Trả một hàm inference dùng embedding đã encode, không có bước cập nhật trọng số.
def gnn_predictor(folder, context, features, text, jobs):
    from embedding_models import DirectedSAGE
    import torch
    torch.set_num_threads(jobs)
    checkpoint = torch.load(folder / 'gnn_checkpoint.pt', map_location='cpu', weights_only=False)
    model = DirectedSAGE(**checkpoint['model_init'])
    model.load_state_dict(checkpoint['model_state_dict']); model.eval()
    n = len(text); operators = {}
    # Dựng mean-neighbor operator bằng context: mỗi hàng chia cho bậc của hàng.
    # Incoming đảo chỉ số để gom nút tiền nhiệm; không thêm cạnh thật mới vào graph.
    for name, pairs in [('incoming', context[:, ::-1]), ('outgoing', context)]:
        degree = np.bincount(pairs[:, 0], minlength=n)
        value = np.asarray(1. / degree[pairs[:, 0]], dtype=np.float32)
        operators[name] = torch.sparse_coo_tensor(torch.tensor(pairs.T.copy()), torch.tensor(value), (n, n), check_invariants=True).coalesce()
    x = torch.tensor(np.column_stack((text, np.log1p(features.dout), np.log1p(features.din))).astype(np.float32))
    with torch.no_grad():
        encoded = model.encode(x, **operators)
    # Chỉ giải mã các cặp bằng checkpoint cố định; torch.no_grad ngăn ghi gradient.
    def predict(pairs):
        with torch.no_grad():
            return torch.sigmoid(model.decode(encoded, torch.from_numpy(np.ascontiguousarray(pairs)))).numpy()
    return predict


# Tạo lại đặc trưng và dự đoán bằng model đã lưu, rồi so xác suất với kết quả.
# Tệp metric vẫn được đối chiếu từ điểm lưu, tránh lỗi AP do vỡ hòa ở sai số rất nhỏ.
# [CAU-TRUC CT10] [CONG-THUC V05] max_abs(saved_score - replay_score) <= atol.
# Nap dung model/checkpoint va dung thu tu cap; doi chieu khong huan luyen lai.
# Replay dung khong tu dong xac minh timestamp cua text.
def replay(pairs, pred_rows, models, feature_builder, gnn, cap=None):
    ids = np.arange(len(pairs)) if cap is None or len(pairs) <= cap else np.linspace(0, len(pairs) - 1, cap, dtype=int)
    subpairs = pairs[ids]
    features = feature_builder.transform(subpairs)
    count = 0
    for model, item in models['learned'].items():
        calculated = item['model'].predict_proba(features[item['group']])[:, 1]
        saved = np.array([float(pred_rows[int(i)][model]) for i in ids])
        # RF cộng cây song song có sai số ở chữ số cuối; so xác suất với atol rất nhỏ.
        # Không so AP của một lần inference lại để thay thế AP tính từ điểm đã lưu.
        np.testing.assert_allclose(saved, calculated, rtol=0, atol=1e-10, err_msg=model)
        count += len(ids)
    if pred_rows and 'Directed_GraphSAGE' in pred_rows[0]:
        calculated = gnn(subpairs)
        saved = np.array([float(pred_rows[int(i)]['Directed_GraphSAGE']) for i in ids])
        np.testing.assert_allclose(saved, calculated, rtol=0, atol=2e-6, err_msg='GNN inference')
        count += len(ids)
    return count


# Kiểm ground truth, self-loop, cạnh/dyad trùng giữa context/train/val/test.
# Âm đảo chiều chỉ hợp lệ khi chiều thuận là dương cùng block và chiều đảo chưa quan sát.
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
        # Âm đảo chiều phải nằm cùng block dương; chiều đã quan sát ở graph gốc không thể gán âm.
        required_reverse = {(v, u) for u, v in pos if (v, u) not in observed}
        assert required_reverse <= neg, f'missing reverse negatives {split}'
        assert all((v, u) not in observed or (v, u) in pos for u, v in neg), f'reverse clue from another block {split}'
        allocated |= dyads(pairs); ordered |= pairs_set(pairs)
    return True


# Đối chiếu từng cặp ghép bằng đặc trưng tính lại; không chỉ tin cờ kiểm tra ghi trong JSON.
# Xác nhận thang đo matching cố định và absent-dyad không bị dùng lại giữa profile/split.
def check_sampling_metadata(folder, context, observed, positives, builder):
    """Đối chiếu từng bản ghi matching; không chỉ tin cờ audit ghi sẵn."""
    metadata = json.loads((folder / 'negative_sampling.json').read_text(encoding='utf-8'))
    # Ba thang đo matching được cố định trước chạy, không học theo nhãn test.
    assert metadata['fixed_scales_not_fit_on_labels'] == {
        'log1p_target_in_degree': 1., 'log1p_two_hop_paths': 1., 'text_cosine': .15}
    absent_used = set(); joint_by_split = {}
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
        if profile == 'joint_matched': joint_by_split = datasets
    normalized = builder.text / np.linalg.norm(builder.text, axis=1, keepdims=True)
    positive_sets = {split: pairs_set(value) for split, value in positives.items()}
    negative_sets = {split: pairs_set(pair[label == 0]) for split, (pair, label) in joint_by_split.items()}
    match_lookup = {}
    for match in metadata['matches']:
        split = match['split']; u, v, w = (int(match[k]) for k in ('source', 'positive_target', 'negative_target'))
        assert (u, v) in positive_sets[split]
        assert (u, w) in negative_sets[split]
        # Absent-dyad nghĩa là cả hai hướng chưa quan sát. Khác với loại âm đảo chiều một chiều.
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


# Tự tính MRR, Precision/Recall/nDCG@K theo từng nguồn, rồi lấy trung bình nguồn.
# Stable sort giữ quy tắc hòa đã xáo độc lập nhãn trong bộ ứng viên.
# [CAU-TRUC CT08/CT10] [CONG-THUC V06]
# K_eff=min(K,n_candidates_query); P@K=hits_topK_eff/K_eff;
# R@K=hits_topK_eff/total_positive_query;
# MRR=mean_query(1/rank_first_positive), khong co hit thi0.
# DCG@K=sum_{r<=K_eff} y_r/log2(r+1); NDCG=DCG/IDCG, IDCG cung cat K_eff.
# Tong hop bang mean theo query. Mau so P@K dung K_eff dung nhu code hien tai.
# Ham nay tinh lai, khong dung truc tiep ham ranking vua tao bang.
# Tie ordering va denominator theo code ben duoi, khong tu doi thanh metric khac.
def ranking_formula(labels, scores, query_ids, ks=(10, 20)):
    records = []
    grouped = np.argsort(query_ids, kind='stable')
    grouped_queries = query_ids[grouped]
    bounds = np.r_[0, np.flatnonzero(np.diff(grouped_queries) != 0) + 1, len(grouped)]
    for begin, end in zip(bounds[:-1], bounds[1:]):
        ids = grouped[begin:end]; query = query_ids[ids[0]]
        y = labels[ids][np.argsort(-scores[ids], kind='stable')]
        # Mỗi query là một source có ít nhất một dương test; không suy rộng sang mọi tài khoản.
        total = int(y.sum()); assert total
        record = {'query_id': int(query), 'n_candidates': len(y), 'n_positive': total,
                  'mrr': 1 / (int(np.flatnonzero(y)[0]) + 1)}
        for k in ks:
            stop = min(k, len(y)); hits = int(y[:stop].sum())
            discounts = 1 / np.log2(np.arange(stop) + 2)
            record[f'precision_at_{k}'] = hits / stop
            record[f'recall_at_{k}'] = hits / total
            # nDCG dùng relevance nhị phân và mức chiết khấu 1/log2(rank+1); chuẩn hóa bằng xếp hạng lý tưởng.
            record[f'ndcg_at_{k}'] = float(np.sum(y[:stop] * discounts) / np.sum(discounts[:min(total, stop)]))
        records.append(record)
    fields = [k for k in records[0] if k not in ('query_id', 'n_candidates', 'n_positive')]
    return records, {k: float(np.mean([r[k] for r in records])) for k in fields}


# Đọc lại CSV gốc, kiểm SHA-256, mapping tài khoản và hướng follower->followed.
# Nếu đường dẫn máy cũ không còn, tìm CSV cùng tên trong data/ của gói đã giải nén.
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
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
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
            if u in index and v in index and u != v: expected.add((index[u], index[v]))
    provenance = json.loads((root / 'text_provenance.json').read_text(encoding='utf-8'))
    assert provenance['metadata']['uses_edge_labels'] is False
    assert provenance['mapping_and_documents_verified'] is True
    # Tái dùng text hợp lệ theo mapping/nhãn không đồng nghĩa xác minh thời gian bài đăng.
    assert provenance['temporal_window_verified'] is False
    return handles, expected


# Điều phối toàn bộ kiểm toán: nguồn -> split -> nhãn -> model selection -> điểm -> ranking.
# File success chỉ được ghi sau khi mọi điều kiện đã được kiểm cho đủ các seed.
def verify_core(root, jobs=4):
    if type(jobs) is not int or jobs < 1:
        raise ValueError('jobs must be a positive integer')
    if not __debug__:
        raise RuntimeError('Do not run verification with Python -O: assertion checks would be disabled')
    start = time.perf_counter(); root = Path(root)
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
        edges, _, _ = pair_rows(prepared / 'edges_directed.csv'); observed = pairs_set(edges)
        assert observed == source_edges, 'Prepared graph differs from original directed CSV'
        positives = {s: pair_rows(prepared / (s + '_positive.csv'))[0] for s in ('train', 'validation', 'test')}
        assert len(observed) == len(edges)
        blocks = [pairs_set(context), *(pairs_set(positives[s]) for s in positives)]
        # Tổng context và mọi dương phải khôi phục đúng graph gốc, không tự sinh hoặc mất cạnh.
        assert set.union(*blocks) == observed
        for i, block in enumerate(blocks):
            for earlier in blocks[:i]: assert not (dyads(block) & dyads(earlier))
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
        # Hai profile test đổi âm nhưng dùng cùng model; các cặp chung phải giữ cùng điểm.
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
        # Đối chiếu đối chứng xáo NHÃN TRAIN; nhãn test và tập cặp phải nguyên như benchmark gốc.
        shuffle = np.load(folder / 'label_shuffle_predictions.npz', allow_pickle=False)
        joint_pairs, joint_y, _ = pair_rows(folder / 'joint_matched' / 'test_pairs.csv')
        assert np.array_equal(shuffle['pairs'], joint_pairs)
        assert np.array_equal(shuffle['labels'], joint_y)
        shuffle_rows = rows(folder / 'label_shuffle.csv')
        assert shuffle['scores'].shape == (len(joint_y), len(shuffle_rows))
        for column, saved in enumerate(shuffle_rows):
            result_metrics = binary_metrics(joint_y, shuffle['scores'][:, column], float(saved['threshold_from_validation']))
            for key, value in result_metrics.items():
                if key in saved: close(saved[key], value, f'shuffle repeat {column}/{key}')
        seed_result['shuffle_metric_rows'] = len(shuffle_rows)
        for ratio in ('ratio10', 'ratio100'):
            pf = folder / ratio
            values = np.load(pf / 'predictions.npz', allow_pickle=False)
            pairs = values['pairs']; labels = values['labels']; query = values['query_ids']
            scores = values['scores']; names = list(values['model_names'])
            assert pairs.shape == (len(labels), 2) and scores.shape == (len(labels), len(names))
            assert np.isfinite(scores).all() and len(pairs_set(pairs)) == len(pairs)
            assert np.array_equal(query, pairs[:, 0])
            test_positive = pairs_set(positives['test'])
            assert pairs_set(pairs[labels == 1]) == test_positive
            assert not (pairs_set(pairs[labels == 0]) & observed)
            # Cấm cả mẫu âm đã dùng train/validation khỏi ranking test; nếu chỉ cấm cạnh dương
            # thì model có thể gặp lại cặp âm đã học và tạo đánh giá lạc quan.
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
            # Metric ranking được kiểm trên toàn bộ ứng viên; inference replay lấy mẫu tối đa
            # 2.048 cặp/profile để kiểm xác suất mà không chạy lại toàn bộ vài trăm nghìn cặp.
            ids = np.linspace(0, len(pairs) - 1, min(2048, len(pairs)), dtype=int)
            prediction = [{'u': int(pairs[i,0]), 'v': int(pairs[i,1]), **{str(m): float(scores[i,j]) for j,m in enumerate(names)}} for i in ids]
            seed_result['replayed_probabilities'] += replay(pairs[ids], prediction, models, builder, gnn)
            seed_result['ranking'].append({'profile': ratio, 'n_pairs': len(pairs), 'n_queries': len(np.unique(query)), 'models': len(names)})
        assert ranked_sets[0] <= ranked_sets[1], 'ratio10 is not a subset of ratio100'
        result['seeds'].append(seed_result)
        print(f'{folder.name}: labels, matching, selection, predictions and ranking verified', flush=True)
    assert result['seeds'], 'No seed outputs'
    result['success'] = True; result['seconds'] = time.perf_counter() - start
    (root / 'independent_verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


# ==================== CT10b | Kiểm toán nhóm dương và âm ====================
# HƯỚNG DẪN KIỂM TRA ĐỘC LẬP PHẦN PHÂN NHÓM DƯƠNG-ÂM.
# Lệnh: python code/verify_positive_stress.py --results results --audit positive_audit_chay_moi
# Đầu vào: kết quả gốc đã huấn luyện và thư mục phân tích dương-âm.
# Đầu ra: independent_verification.json trong thư mục phân tích, success=True
# chỉ sau khi toàn bộ assert và phép đối chiếu hoàn tất.
# File này tự tính lại nhóm từ context/train, tự tính AP/AUC/confusion;
# không gọi hàm tạo nhóm hoặc metric của summarize_results.py.
# Điểm và ngưỡng vẫn lấy từ lần chạy gốc; không huấn luyện lại mô hình.
# Đạt kiểm tra chứng minh các điều kiện đã kiểm được, không chứng minh mọi
# rò rỉ đều đã bị loại; thời điểm văn bản vẫn là giới hạn chưa giải quyết.
# """Kiểm tra độc lập đánh giá theo độ khó của cạnh dương.
# 
# Không gọi logic tạo nhóm/metric của summarize_results.py, không huấn luyện
# lại. Đọc context, train dương và dự đoán gốc để tự tính lại nhóm và kết quả.
# """




# Đọc nguyên các hàng CSV phục vụ đối chiếu; không sửa tệp nguồn.
def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


# Đọc cặp ordered u,v dạng int64; cặp (u,v) khác (v,u).
def read_pairs(path):
    values = read_rows(path)
    return np.array([(int(r['u']), int(r['v'])) for r in values], np.int64).reshape(-1, 2)


# Set cạnh có hướng để phát hiện lặp hoặc khác biệt tập nhãn.
def pair_set(pairs):
    return set(map(tuple, np.asarray(pairs, np.int64).tolist()))


# Chuẩn hóa thứ tự CHỈ để kiểm trùng cặp tài khoản giữa các block.
# Đây không phải thao tác gộp hai chiều thành cạnh vô hướng trong mô hình.
def dyad_set(pairs):
    return {(min(int(u),int(v)), max(int(u),int(v))) for u,v in pairs}


# Đối chiếu số thực với atol cố định, rtol=0; khác quá mức thì dừng và báo vị trí.
def positive_close(actual, expected, name, atol=2e-10):
    if not np.isclose(float(actual), float(expected), rtol=0, atol=atol):
        raise AssertionError(f'{name}: saved={actual}, expected={expected}')


# Tính SHA-256 theo từng khối, xác nhận dữ liệu dùng phân tích chưa bị sửa.
def fingerprint(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


# Tự viết lại metric từ nhãn/điểm/ngưỡng để tránh gọi lại chính hàm vừa tạo kết quả.
# Các điểm bằng nhau được gom chung khi tính AP và cho nửa chiến thắng khi tính AUC.
# [CAU-TRUC CT09/CT10] [BO-SUNG KIEM TOAN DOC LAP]
# [CONG-THUC VP01] TP/FP/TN/FN tu score>=tau_val;
# recall=TP/(TP+FN), FPR=FP/(FP+TN), F1=2TP/(2TP+FP+FN).
# AP cong theo NHOM score hoa; AUC cho nua diem voi pos-neg hoa.
# Khong import ham metric/group dang duoc kiem tra; moi nhom can doc ca so am/duong.
def independent_metrics(y, scores, threshold):
    """AP tính theo từng nhóm điểm hòa; AUC đếm cặp thắng, hòa tính nửa."""
    y, scores = np.asarray(y, np.int8), np.asarray(scores, float)
    assert len(y) == len(scores) and len(y) and np.isfinite(scores).all()
    pos, neg = int(y.sum()), int((y==0).sum())
    assert pos and neg
    order = np.argsort(-scores, kind='stable')
    sy, ss = y[order], scores[order]
    # Chỉ cắt tại ranh giới điểm khác nhau: các dự đoán bằng điểm phải xử lý như một nhóm.
    ends = np.r_[np.flatnonzero(np.diff(ss)!=0)+1, len(y)]
    ap=auc=0.; before=seen_pos=0
    for end in ends:
        group=sy[before:end]; gp=int(group.sum()); gn=len(group)-gp
        # AP = tổng (số dương mới / tổng dương) * precision sau nhóm điểm.
        # AUC đếm các cặp dương-âm xếp đúng; hòa điểm đóng góp 0,5.
        ap += gp/pos * ((seen_pos+gp)/end)
        auc += seen_pos*gn + .5*gp*gn
        seen_pos += gp; before=int(end)
    pred=scores>=threshold
    tp=int(np.sum(pred&(y==1)));fp=int(np.sum(pred&(y==0)))
    fn=pos-tp;tn=neg-fp
    return {'n_pairs':len(y),'n_positive':pos,'n_negative':neg,
        'average_precision':ap,'roc_auc':auc/(pos*neg),
        'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/pos,
        'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'true_positive':tp,'false_positive':fp,'true_negative':tn,'false_negative':fn,
        'positive_prevalence':pos/len(y),'threshold_from_validation':float(threshold)}


# Tự dựng tập hàng xóm vào/ra từ context và đọc dương train/val/test.
# Trả đặc trưng từng dương, context, graph gốc; không dùng cạnh bị ẩn làm hàng xóm.
# [CAU-TRUC CT09] [CONG-THUC VP02]
# C(u,v)=|Nout_context(u) intersect Nin_context(v)|;
# cos=e_u dot e_v khi e da L2normalize; cold=(dout(u)==0 OR din(v)==0).
# Tu tinh lai feature nhom tu context va frozen text, khong dua vao model scores.
def independent_positive_features(source, seed, text):
    folder=source/f'seed{seed}'
    context=read_pairs(folder/'prepared/context_edges.csv')
    observed=pair_set(read_pairs(folder/'prepared/edges_directed.csv'))
    outgoing=[set() for _ in range(len(text))]
    incoming=[set() for _ in range(len(text))]
    for u,v in context:
        outgoing[int(u)].add(int(v));incoming[int(v)].add(int(u))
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


# Đối chiếu hash, ngưỡng TRAIN, toàn bộ nhóm, từng cặp dương-âm và metric đã lưu.
# Kiểm fullcase giữ đủ dương/âm của lần chạy gốc, rồi mới ghi success=True.
# [CAU-TRUC CT09/CT10] [CONG-THUC VP03]
# q25,q75=quantile(cosine_train_positive,[0.25,0.75]); khong fit phan vi test.
# Doc lap dung lai masks, paired negatives, metric tung nhom/seed va aggregate.
# Them reverse thi prevalence khac1:1; khong so AP khac scheme nhu cung bai toan.
def verify_positive(source, audit):
    if not __debug__:raise RuntimeError('Verification requires assertions; do not use python -O')
    started=time.perf_counter();source=Path(source).resolve();audit=Path(audit).resolve()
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
    # Tự kiểm hash hiện tại với hash trước/sau do script phân tích lưu; không chỉ tin cờ unchanged.
    hashes=json.loads((audit/'source_checksums.json').read_text(encoding='utf-8'))
    for rel,expected in hashes.items():
        assert fingerprint(source/rel)==expected['sha256'],f'Source changed: {rel}'
    text=np.load(source/'frozen_text_vectors.npy',allow_pickle=False)
    text=text/np.linalg.norm(text,axis=1,keepdims=True)
    verified=[];all_actual=[];all_counts=[]
    for seed in status['seeds']:
        folder=source/f'seed{seed}';dest=audit/f'seed{seed}'
        features,context,observed=independent_positive_features(source,seed,text)
        context_dyads=dyad_set(context)
        assert not (dyad_set([(r['u'],r['v']) for r in features['test']])&context_dyads)
        # Tính lại ngưỡng chỉ từ dương train, sau đó tự dựng các nhóm test.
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
            pair=row['u'],row['v'];no_path=row['two_hop']==0
            low=row['cosine']<=q25; high=row['cosine']>=q75 and not low
            weak=no_path and low;cold=row['cold_endpoint']
            active={'all':True,'structure_no_twohop':no_path,'structure_with_twohop':not no_path,
                'semantic_low_q25':low,'semantic_mid_q25_q75':not low and not high,
                'semantic_high_q75':high,'both_weak':weak,'both_strong':not no_path and high,
                'cold_endpoint':cold,'both_weak_warm':weak and not cold,'both_weak_cold':weak and cold}
            memberships[pair]=active
            for group,flag in active.items():
                if flag:groups[group].append(pair)
        saved_features=read_rows(dest/'positive_difficulty.csv')
        assert len(saved_features)==len(features['test'])
        feature_lookup={(r['u'],r['v']):r for r in features['test']}
        for row in saved_features:
            p=int(row['source']),int(row['target']);expected=feature_lookup[p]
            for key in ('cosine','two_hop','source_out_degree','target_in_degree'):
                positive_close(row[key],expected[key],f'positive feature {key}',2e-7)
            for group,flag in memberships[p].items():assert (row[group]=='True')==flag
        matching_json=json.loads((folder/'negative_sampling.json').read_text(encoding='utf-8'))
        matching={(int(r['source']),int(r['positive_target'])):(int(r['source']),int(r['negative_target']))
            for r in matching_json['matches'] if r['split']=='test'}
        prediction=read_rows(folder/'joint_matched/test_predictions.csv')
        index={(int(r['u']),int(r['v'])):r for r in prediction}
        models=[k for k in prediction[0] if k not in ('u','v','label')]
        frozen_thresholds={r['model']:float(r['threshold_from_validation'])
            for r in read_rows(folder/'joint_matched/metrics.csv')}
        original_positive={p for p,r in index.items() if int(r['label'])==1}
        # Nhóm all phải giữ tất cả dương test; không được bỏ cạnh dự đoán sai để nâng điểm.
        assert set(groups['all'])==original_positive
        saved_members={}
        for r in read_rows(dest/'group_pairs.csv'):
            key=r['group'],r['scheme'];value=(int(r['u']),int(r['v']),int(r['label']))
            existing=saved_members.setdefault(key,set())
            assert value not in existing,'Repeated group member';existing.add(value)
        metrics_rows=read_rows(dest/'metrics.csv')
        metric_lookup={(r['group'],r['scheme'],r['model']):r for r in metrics_rows}
        assert len(metric_lookup)==len(metrics_rows),'Duplicate per-seed positive metric rows'
        counts_lookup={(r['group'],r['scheme']):r for r in read_rows(dest/'groups.csv')}
        calculated=[]
        for group,positives in groups.items():
            for scheme in ('balanced_matched','matched_plus_reverse'):
                expected=[]
                for u,v in positives:
                    a,b=matching[u,v];assert a==u and (a,b) not in observed and (b,a) not in observed
                    expected.extend([(u,v,1),(a,b,0)])
                    if scheme=='matched_plus_reverse' and (v,u) not in observed:expected.append((v,u,0))
                assert len(set(expected))==len(expected)
                assert saved_members.get((group,scheme),set())==set(expected)
                pos=len(positives);neg=len(expected)-pos
                count=counts_lookup[group,scheme]
                positive_close(count['n_positive'],pos,'group positive count')
                positive_close(count['n_negative'],neg,'group negative count')
                if not pos:continue
                # Tỷ lệ 1:1 giúp giữ AP baseline khoảng 0,5 khi so các nhóm; augmented có prior khác.
                if scheme=='balanced_matched':assert pos==neg
                if group=='all' and scheme=='matched_plus_reverse':assert {(u,v) for u,v,y in expected}==set(index)
                y=np.array([label for u,v,label in expected],np.int8)
                for model in models:
                    s=np.array([float(index[u,v][model]) for u,v,label in expected])
                    for u,v,label in expected:assert int(index[u,v]['label'])==label
                    # Điểm đến từ prediction gốc, ngưỡng đến từ validation; không fit hay chọn lại theo nhóm.
                    metric=independent_metrics(y,s,frozen_thresholds[model])
                    tpr=metric['recall'];tnr=metric['true_negative']/neg
                    metric.update(positive_recall_at_fixed_validation_threshold=tpr,
                        negative_false_positive_rate_at_fixed_validation_threshold=1-tnr,
                        specificity=tnr,balanced_accuracy=(tpr+tnr)/2)
                    saved=metric_lookup[group,scheme,model]
                    for key,value in metric.items():positive_close(saved[key],value,f'{seed}/{group}/{scheme}/{model}/{key}')
                    calculated.append({'seed':seed,'group':group,'scheme':scheme,'model':model,**metric})
        orientation=read_rows(dest/'orientation_metrics.csv')
        for saved in orientation:
            selected=[(u,v) for u,v in groups[saved['group']] if (v,u) not in observed]
            model=saved['model'];wins=[]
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
    # Kiểm thêm bảng tổng hợp: mean và độ lệch chuẩn mẫu phải đúng từ ba seed.
    # Kiểm cả bảng tổng hợp, không chỉ từng bảng con: tránh PASS khi mean/std
    # hoặc một nhóm kết quả dùng trong báo cáo bị mất/sửa sai.
    global_rows=read_rows(audit/'metrics_all_seeds.csv')
    key_fields=('seed','group','scheme','model')
    key=lambda r:tuple(str(r[k]) for k in key_fields)
    expected_global={key(r):r for r in all_actual};saved_global={key(r):r for r in global_rows}
    assert len(saved_global)==len(global_rows) and saved_global.keys()==expected_global.keys()
    for k,reference in expected_global.items():
        saved=saved_global[k];assert set(saved)==set(reference)
        for field,value in reference.items():
            if field in key_fields:assert str(saved[field])==str(value)
            else:positive_close(saved[field],value,f'global positive metric {field}')
    summary=read_rows(audit/'metrics_summary.csv')
    grouped={}
    for r in all_actual:grouped.setdefault((r['group'],r['scheme'],r['model']),[]).append(r)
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
            if key in ('seed','group','scheme','model') or key+'_mean' not in saved:continue
            a=np.array([r[key] for r in values],float)
            positive_close(saved[key+'_mean'],a.mean(),f'summary {key} mean')
            if len(a)>1:positive_close(saved[key+'_std'],a.std(ddof=1),f'summary {key} std')
            else:assert saved[key+'_std'] in ('',None),'Single-seed std must be blank'
    # Chỉ ghi thành công khi tất cả nhãn, membership, đặc trưng và metric đều đã đối chiếu.
    result={'success':True,'seeds':verified,'source_hashes_verified':len(hashes),
        'group_thresholds_use_train_only':True,'model_scores_and_thresholds_frozen':True,
        'independent_formulas':True,'seconds':time.perf_counter()-started,
        'limitations':['Proxy difficulty is not guaranteed difficulty.',
            'No additional training; existing held-out predictions are stratified.',
            'Temporal text provenance remains unresolved.']}
    (audit/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


# ==================== CT10c | Kiểm toán ngưỡng validation ====================
# [PROPOSAL: mục4 Evaluation,9 Results,10.2; Appendix3 BT4 bổ sung]
# select_thresholds chỉ đọc validation để chọn BAmax hoặc FPRvalidation<=10%.
# measure chấm test giữ nguyên model/score. AP/AUC không thay theo ngưỡng.
# Ràng buộc FPRvalidation không bảo đảm FPRtest; đọc tradeoff recall-FPR.
# """Đánh giá ngưỡng bằng VALIDATION, giữ nguyên model và thứ hạng điểm.
# 
# Ngưỡng tối đa F1 có thể báo nhầm nhiều. Bổ sung hai operating point:
# balanced accuracy lớn nhất và FPR validation <=10%. Không bảo đảm FPR test <=10%.
# AP/AUC không đổi theo ngưỡng; giữ nguyên bảng F1 chính để đối chiếu công bằng.
# """












# [GK-CU BEGIN GK-F1-THRESHOLD]
# Nguồn nguyên văn: run_pipeline.py:346-350 (bản giữa kỳ đã nộp).
# [GIU-NGUYEN] Tối đa F1 VALIDATION có từ GK và vẫn truyền qua original_threshold. [BO-SUNG] BA/FPR là hai chính sách mới, không thay model/score.
# Chỉ lưu bằng chú thích; không bỏ dấu # để chạy cùng logic hiện tại.
# def best_threshold(labels, scores):
#     """Tìm ngưỡng có F1 cao nhất trên VALIDATION, sau đó giữ nguyên cho test."""
#     precision, recall, thresholds = precision_recall_curve(labels, scores)
#     f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
#     return float(thresholds[int(np.argmax(f1))])
# [GK-CU END GK-F1-THRESHOLD]

# [CAU-TRUC CT10 | CHỌN NGƯỠNG VALIDATION] [PROPOSAL mục4; feedback BT4]
# [CONG-THUC TH01] tau_F1=argmax_tau F1_val(tau) là ngưỡng gốc đã lưu;
# hàm không học lại tau_F1, không nhận nhãn TEST.
# Theta={cácscore validation khác nhau} hợp{nextafter(max(score),+inf)}.
# Ứng viên trên max cho tất cả âm, bảo đảm tồn tại phương án FPR=0.
# [CONG-THUC TH02] Sắp score giảm, chỉ lấy cuối mỗi nhóm đồng điểm:
# TP_j=cumsum(y)_j; FP_j=j-TP_j; TPR_j=TP_j/N_pos; FPR_j=FP_j/N_neg.
# BA_j=(TPR_j+1-FPR_j)/2; tau_BA=argmax_(tau trongTheta) BA_val(tau).
# Hòa BA chọn tau CAO hơn; không chọn theo TEST.
# [CONG-THUC TH03] tau_FPR10=argmax Recall_val(tau), với FPR_val(tau)<=0.10.
# Hòa Recall ưu tiên FPR thấp hơn, rồi tau cao hơn. Mức10% là tỷ lệ âm báo nhầm
# trên VALIDATION, KHÔNG phải tau=0.10 và KHÔNG bảođảm FPR_TEST<=10%.
# Các mứcscore hòa được xét đồng thời như cùng một ngưỡng.



# [CAU-TRUC CT10 | ÁP NGƯỠNG CỐ ĐỊNH] [PROPOSAL mục4,9]
# [CONG-THUC TH04] yhat=[s>=tau]; TP=sum[y=1 AND yhat]; FP=sum[y=0 AND yhat];
# TN=N_neg-FP; FN=N_pos-TP; Recall=TP/N_pos; FPR=FP/N_neg;
# specificity=1-FPR; BA=(Recall+1-FPR)/2;
# Precision=TP/(TP+FP); F1=2TP/(2TP+FP+FN), chia0 trả0 theo nhánhcode.
# [CONG-THUC TH05] AP=sum_j deltaRecall_j*Precision_j;
# AUC=Pr(s_pos>s_neg)+0.5Pr(s_pos=s_neg), dùngscore liên tục.
# Giữ s,y và chỉđổi tau thay TP/FP/TN/FN, nhưng KHÔNG đổi AP/AUC.
# Prevalence=N_pos/(N_pos+N_neg), không nhầm với accuracy.



# [CAU-TRUC CT10 | AUDIT NGƯỠNG, KHÔNG TRAIN MỚI]
# [BO-SUNG] Validation chọn chính sách; random/joint TEST dùngcùng điểm model đã lưu.
# Không tốiưu ngưỡngriêng theo từng profile TEST.
# [CONG-THUC TH06] mean=(sum_seed x_seed)/S;
# std=sqrt(sum_seed(x_seed-mean)^2/(S-1)) nếuS>=2, còn S=1 thìNone.
# Hashnguồn trước/sau phảibằngnhau. Đổi ngưỡng là trade-off,
# không phải huấn luyện lại hoặc tăng khả năng xếp hạng model.



# [CAU-TRUC CT10 | KIỂM TOÁN ĐỘC LẬP]
# [CONG-THUC TH07] ROC(drop_intermediate=False) tính lại(FPR_val,TPR_val,tau).
# Verifier chọn lại argmax BA, max TPR trongFPR<=0.1, rồi kiểm:
# |saved-recomputed|<=2e-10 với rtol=0; key model/seed/policy khớp chính xác,
# mean/std vàhashnguồn cũng khớp. Không chỉtin completed=True/filetồn tại.
# Không dùng python -O vì có assert bảo vệ.

def verify_threshold(results,out):
    """Đối chiếu lựa chọn bằng sklearn ROC và metric bằng công thức verifier riêng."""
    if not __debug__:raise RuntimeError('Verification requires assertions; do not use python -O')
    results=Path(results);out=Path(out)
    status=json.loads((out/'run_status.json').read_text(encoding='utf-8'));assert status['completed']
    source_status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    assert source_status['completed'] and set(validate_seeds(status['seeds']))==set(validate_seeds(source_status['seeds']))
    assert {p.name for p in out.glob('seed*') if p.is_dir()}=={f'seed{s}' for s in status['seeds']}
    for rel,h in json.loads((out/'source_checksums.json').read_text(encoding='utf-8')).items():assert threshold_fingerprint(results/rel)==h
    n=0;recomputed=[]
    for seed in status['seeds']:
        f=results/f'seed{seed}';dest=out/f'seed{seed}';val=threshold_read(f/'validation_predictions.csv')
        y=np.array([int(r['label']) for r in val]);chosen=json.loads((dest/'thresholds.json').read_text(encoding='utf-8'))
        assert set(chosen)==set(val[0])-{'u','v','label'},'Threshold model coverage mismatch'
        originals={r['model']:float(r['threshold_from_validation']) for r in threshold_read(f/'validation_metrics.csv')}
        for model,policies in chosen.items():
            s=np.array([float(r[model]) for r in val]);fpr,tpr,t=roc_curve(y,s,drop_intermediate=False)
            t[0]=np.nextafter(s.max(),np.inf);ba=(tpr+1-fpr)/2
            best=max(range(len(t)),key=lambda i:(ba[i],t[i]))
            feasible=np.flatnonzero(fpr<=.1+1e-15)
            constrained=max(feasible,key=lambda i:(tpr[i],-fpr[i],t[i]))
            assert policies['f1_validation']==originals[model]
            assert policies['balanced_accuracy_validation']==t[best]
            assert policies['fpr10_validation']==t[constrained]
        for profile in ('random','joint_matched'):
            test=threshold_read(f/profile/'test_predictions.csv');yt=np.array([int(r['label']) for r in test])
            saved=[r for r in threshold_read(dest/'metrics.csv') if r['profile']==profile]
            assert len(saved)==len(chosen)*3
            for row in saved:
                model=row['model'];threshold=chosen[model][row['policy']]
                scores=np.array([float(r[model]) for r in test])
                metric=independent_metrics(yt,scores,threshold)
                p=metric['n_positive'];negative=metric['n_negative']
                metric.update(positive_recall=metric['true_positive']/p,
                    negative_false_positive_rate=metric['false_positive']/negative,
                    specificity=metric['true_negative']/negative,
                    balanced_accuracy=(metric['true_positive']/p+metric['true_negative']/negative)/2)
                for key,value in metric.items():
                    if key in row:assert np.isclose(float(row[key]),value,rtol=0,atol=2e-10),(key,row[key],value)
                expected_row={'seed':seed,'profile':profile,'model':model,'policy':row['policy'],
                    **{k:value for k,value in metric.items() if k!='recall'}}
                assert set(row)==set(expected_row),'Threshold metric columns differ'
                recomputed.append(expected_row)
                n+=1
    global_rows=threshold_read(out/'metrics_all_seeds.csv');key_fields=('seed','profile','model','policy')
    key=lambda r:tuple(str(r[k]) for k in key_fields)
    global_lookup={key(r):r for r in global_rows};expected={key(r):r for r in recomputed}
    assert len(global_lookup)==len(global_rows) and global_lookup.keys()==expected.keys()
    groups=defaultdict(list)
    for k,r in expected.items():
        assert set(global_lookup[k])==set(r)
        for field,value in r.items():
            if field not in key_fields:assert np.isclose(float(global_lookup[k][field]),value,atol=2e-10,rtol=0)
        groups[r['profile'],r['model'],r['policy']].append(r)
    summary=threshold_read(out/'metrics_summary.csv');summary_lookup={(r['profile'],r['model'],r['policy']):r for r in summary}
    assert len(summary_lookup)==len(summary) and summary_lookup.keys()==groups.keys()
    for key,rr in groups.items():
        saved=summary_lookup[key];assert int(saved['n_seeds'])==len(rr)
        for field in ('roc_auc','average_precision','positive_recall','negative_false_positive_rate','balanced_accuracy','precision','f1'):
            values=np.array([r[field] for r in rr])
            assert np.isclose(float(saved[field+'_mean']),values.mean(),atol=2e-10,rtol=0)
            if len(values)>1:assert np.isclose(float(saved[field+'_std']),values.std(ddof=1),atol=2e-10,rtol=0)
            else:assert saved[field+'_std'] in ('',None)
    result={'success':True,'seeds':status['seeds'],'metric_rows_recomputed':n,
        'selection_verified_with_independent_ROC_implementation':True,'source_hashes_verified':True}
    threshold_save_json(out/'independent_verification.json',result);return result


# ==================== CT10d | Đối chiếu bằng chứng xuất cho proposal ====================
#!/usr/bin/env python3
# """Xuất bằng chứng RQ1–RQ3 và TN1–TN4 từ kết quả đã có, không huấn luyện lại.
# 
# [PROPOSAL: mục 1, 8, 9; Appendix 3 Experimental plan]
# Đầu vào là models/điểm/ngưỡng validation đã lưu bởi run_pipeline.py và bảng phân
# nhóm của summarize_results.py. Bước xuất này KHÔNG fit, predict, đổi split,
# đổi nhãn, hay dùng test để chọn ngưỡng. Output mới nằm ngoài các nguồn đầu vào.
# 
# Chạy: python evaluation/verify_results.py --stage export --results run_output/results
#        --positive run_output/positive_audit_results --out proposal_results_moi
# Thêm --verify để tính lại và đối chiếu output đang có; không ghi đè bảng nguồn.
# Chỉ đọc classifiers.joblib do chính dự án tạo; không mở pickle từ nguồn lạ.
# """
















# [CAU-TRUC CT11] [BO-SUNG | TINH TOAN LAI CO NGUON]
# [CONG-THUC P04] seeds_thuc_te = seeds_khai_bao; H_before(file)=H_after(file),
# H la SHA256. Chi completed sau khi du nguon/seed; hash khong chung minh
# ngay bai dang, khong chung minh du lieu khong co selection bias.


# [CAU-TRUC CT11] [PROPOSAL: RQ3, muc 9.2; TN4]
# [GIU-NGUYEN] GK da co FP/FN; nay xuat du tat ca loi3seed va mau minh hoa.
# [CONG-THUC P01] yhat_i=1[score_i >= tau_validation];
# TP=sum 1[y=1,yhat=1]; FP=sum 1[y=0,yhat=1];
# TN=sum 1[y=0,yhat=0]; FN=sum 1[y=1,yhat=0].
# Lay toi da20FP score CAO va20FN score THAP/seed; la chon vi du, khong la
# mau dai dien thong ke va khong dung de tinh lai threshold.


# [GK-CU BEGIN root-04]
# Nguon GK: run_pipeline.py:636-641; luu nguyen van, KHONG thuc thi.
# [GIU-NGUYEN] GK DA CO feature importance; ban moi tu dong xuat74chieu/nhom/top va doi chieu nguon.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# |         importance = []
# |         for name, fitted in learned.items():
# |             if hasattr(fitted['model'], 'feature_importances_'):
# |                 importance += [{'model': name, 'feature': feature, 'impurity_importance': float(value)}
# |                                for feature, value in
# |                                zip(group_names[fitted['group']], fitted['model'].feature_importances_)]
# [GK-CU END root-04]
# [CAU-TRUC CT11] [PROPOSAL: RQ1-RQ3; TN1-TN4; Appendix 3]
# [CONG-THUC P02] I_group(seed)=sum_{j trong group} I_j(seed).
# I_j la impurity importance do RF da fit cung cap, khong phai permutation importance.
# O mot split cua cay, weighted decrease la p(t)*i(t)-p(L)*i(L)-p(R)*i(R);
# sklearn cong split theo feature, chuan hoa va tong hop qua cac cay. Script NAY
# chi doc feature_importances_, khong tu tinh lai cay hay hoc lai.
# Group S=[0:7], E=[7:71], T=[71:74], mean/std tinh giua seed (ddof=1).
# Nhom co64chieu co the nhan tong lon hon nhom3chieu; correlation anh huongMDI.
# [CONG-THUC P03] delta_metric = metric(Fusion)-metric(no_text/baseline),
# chi doi chieu cung profile/scheme/group. Khong suy dien nhan qua hay significant
# tu chenh trung binh nho. H2 phai doc ca no_twohop va both_weak.


# [BO-SUNG] Xuat moi vao thu muc tach khoi results/positive; source khong bi sua.
# [CONG-THUC P05] output_table = derive(saved_models,saved_predictions,tau_val).
# Khong fit, khong predict lai, khong thay y/score/tau; provenance luu hash.


# [BO-SUNG] Kiem lai tung byte bang xuat va nguon, khong chi tin completed=True.
# [CONG-THUC P06] saved_table == derive(current_sources) AND H_source==H_recorded.
# Verifier chi ghi independent_verification.json o output, khong sua model/metric.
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
        if destination is None:parser.error('--out hoặc --positive-results bắt buộc cho positive')
        value=verify_positive(args.results,destination)
    elif args.stage=='threshold':
        if args.out is None:parser.error('--out bắt buộc cho threshold')
        value=verify_threshold(args.results,args.out)
    else:
        if args.out is None:parser.error('--out bắt buộc cho export')
        positive=args.positive_results or args.results.resolve().parent/'positive_audit_results'
        value=verify_proposal(args.results,positive,args.out)
    print(json.dumps(value,ensure_ascii=False,indent=2))
    return value


if __name__=='__main__':
    main()


# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: verify_results.py
# SHA256 nguồn: a5771d47bb9adfefde53407248b8c0adfbe03d7d5089c48b5a79f99738253fb4
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# """Kiểm tra độc lập các file kết quả đã lưu, không huấn luyện lại mô hình.
# 
# Mục đích: phát hiện lệch nhãn, nhầm node, lộ cạnh test hoặc chỉ số không khớp
# với điểm dự đoán. Các kiểm tra dùng file trên đĩa, không chỉ dữ liệu trong RAM.
# """
# import argparse
# import csv
# import json
# import math
# from pathlib import Path
# 
# import numpy as np
# import pandas as pd
# from sklearn.metrics import average_precision_score, roc_auc_score
# 
# from run_pipeline import canonical
# 
# 
# def verify(folder):
#     """Đối chiếu một thư mục seed và ghi verification.json nếu mọi bước đều qua."""
#     # 1. Đọc cấu hình và các cạnh đã lưu để dựng lại tập dữ liệu cần kiểm tra.
#     manifest = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
#     prepared = folder / 'prepared'
#     edges = {tuple(pair) for pair in pd.read_csv(prepared / 'edges_clean.csv').to_numpy().tolist()}
#     message = {tuple(pair) for pair in pd.read_csv(prepared / 'message_edges.csv').to_numpy().tolist()}
#     positives, negatives = set(), set()
#     pairs_by_split = {}
#     # 2. Mỗi tập phải cân bằng 1:1, không trùng mẫu và không đưa cạnh mục tiêu vào ngữ cảnh.
#     for name in ('train', 'validation', 'test'):
#         table = pd.read_csv(prepared / f'{name}_pairs.csv')
#         pos = {tuple(pair) for pair in table.loc[table.label.eq(1), ['u', 'v']].to_numpy().tolist()}
#         neg = {tuple(pair) for pair in table.loc[table.label.eq(0), ['u', 'v']].to_numpy().tolist()}
#         assert len(pos) == len(neg) == len(table) // 2
#         assert not (pos & positives or neg & negatives or pos & message or neg & edges)
#         positives |= pos
#         negatives |= neg
#         pairs_by_split[name] = table
#     assert positives | message == edges
#     checks = {'saved_splits_partition_observed_edges': True,
#               'saved_negatives_are_disjoint_and_not_observed_edges': True,
#               'saved_supervision_edges_absent_from_context': True}
#     # 3. Giữ chính xác số thực khi đọc CSV. Làm tròn có thể phá hòa các điểm RF bằng nhau.
#     predictions = pd.read_csv(folder / 'predictions_test.csv', float_precision='round_trip')
#     test = pairs_by_split['test']
#     np.testing.assert_array_equal(predictions[['u', 'v', 'label']].to_numpy(), test.to_numpy())
#     nodes = pd.read_csv(prepared / 'nodes.csv')
#     # Kiểm tra ID số trong dự đoán có trỏ đúng tên tài khoản ở nodes.csv hay không.
#     for column, handle_column in (('u', 'handle_u'), ('v', 'handle_v')):
#         expected = nodes.set_index('node_id').loc[predictions[column], 'handle'].to_numpy()
#         np.testing.assert_array_equal(expected, predictions[handle_column].to_numpy())
#     checks['prediction_rows_and_handles_match_saved_test'] = True
#     # 4. Tự dựng lại láng giềng rồi tính CN/AA cho 100 cặp để đối chiếu công thức.
#     neighbors = [set() for _ in range(len(nodes))]
#     for a, b in message:
#         neighbors[a].add(b)
#         neighbors[b].add(a)
#     for row in predictions.sample(n=min(100, len(predictions)), random_state=23).itertuples():
#         common = neighbors[row.u] & neighbors[row.v]
#         assert row.Common_Neighbors == len(common)
#         expected = sum(1 / math.log(len(neighbors[c])) for c in common)
#         assert math.isclose(row.Adamic_Adar, expected, rel_tol=2e-6, abs_tol=2e-6)
#     checks['saved_CN_and_AA_scores_match_context_graph_spot_checks'] = True
#     # 5. Tính lại ROC-AUC, AP và F1 từ file điểm dự đoán, đối chiếu bảng metric.
#     metrics = pd.read_csv(folder / 'metrics.csv', float_precision='round_trip')
#     truth = predictions.label.to_numpy()
#     for row in metrics.loc[metrics.split.eq('test')].itertuples():
#         scores = predictions[row.model].to_numpy()
#         assert math.isclose(roc_auc_score(truth, scores), row.roc_auc, abs_tol=1e-9)
#         assert math.isclose(average_precision_score(truth, scores), row.average_precision, abs_tol=1e-9)
#         predicted = scores >= row.threshold_from_validation
#         tp = int(((truth == 1) & predicted).sum())
#         fp = int(((truth == 0) & predicted).sum())
#         fn = int(((truth == 1) & ~predicted).sum())
#         expected_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
#         assert math.isclose(expected_f1, row.f1, abs_tol=1e-10)
#         val = metrics.loc[metrics.model.eq(row.model) & metrics.split.eq('validation')].iloc[0]
#         assert math.isclose(val.threshold_from_validation, row.threshold_from_validation)
#     checks['saved_test_metrics_recompute_from_predictions'] = True
#     # Mô hình được chọn phải thắng trên validation AP, không dựa vào test AP.
#     valid = metrics.loc[metrics.split.eq('validation')]
#     selected = valid.loc[valid.average_precision.idxmax(), 'model']
#     assert selected == manifest['selected_model_by_validation_ap']
#     checks['selected_model_matches_validation_AP_winner'] = True
#     # 6. Ứng viên ranking dương phải là cạnh TEST; âm phải là nonedge chưa dùng để fit.
#     rankings = pd.read_csv(prepared / 'ranking_candidates.csv')
#     test_positive_pairs = {tuple(pair) for pair in test.loc[test.label.eq(1), ['u', 'v']].to_numpy().tolist()}
#     forbidden = set()
#     for name in ('train', 'validation'):
#         table = pairs_by_split[name]
#         forbidden.update(tuple(pair) for pair in table.loc[table.label.eq(0), ['u', 'v']].to_numpy().tolist())
#     for row in rankings.itertuples():
#         pair = (row.u, row.v)
#         assert row.query_user in pair
#         if row.label == 0:
#             assert pair not in edges and pair not in forbidden
#         else:
#             assert pair in test_positive_pairs and pair not in message
#     # Tính trung bình theo user, tránh nhầm thành trung bình trên toàn bộ cặp.
#     per_user = pd.read_csv(folder / 'ranking_per_user.csv')
#     ranking_metrics = pd.read_csv(folder / 'ranking_metrics.csv')
#     for row in ranking_metrics.itertuples():
#         for k in (10, 20, 50):
#             values = per_user.loc[per_user.model.eq(row.model) & per_user.k.eq(k)]
#             assert math.isclose(values.precision_at_k.mean(), getattr(row, f'precision_at_{k}'), abs_tol=1e-10)
#             assert math.isclose(values.recall_at_k.mean(), getattr(row, f'recall_at_{k}'), abs_tol=1e-10)
#     checks['ranking_candidates_and_macro_user_averages_valid'] = True
#     # 7. Hàng X phải khớp hàng y/cặp node. Các nhóm ablation phải ghép đúng cột.
#     for name, table in pairs_by_split.items():
#         with np.load(folder / 'features' / f'{name}_features.npz') as arrays:
#             np.testing.assert_array_equal(arrays['pairs'], table[['u', 'v']].to_numpy())
#             np.testing.assert_array_equal(arrays['labels'], table['label'].to_numpy())
#             np.testing.assert_allclose(arrays['fusion'], np.hstack([arrays['structure'], arrays['embedding'], arrays['text']]))
#             np.testing.assert_allclose(arrays['embedding_text'], np.hstack([arrays['embedding'], arrays['text']]))
#     checks['saved_features_match_labels_and_ablation_blocks'] = True
#     # 8. Có đủ full model và ba cách bỏ Text, Node2Vec, Structure.
#     ablation = pd.read_csv(folder / 'ablation_metrics.csv', float_precision='round_trip')
#     assert set(ablation.variant) == {'Full', 'No_text', 'No_graph_embedding', 'No_structure'}
#     for row in ablation.itertuples():
#         original = metrics.loc[metrics.split.eq('test') & metrics.model.eq(row.model)].iloc[0]
#         assert math.isclose(original.average_precision, row.average_precision, abs_tol=1e-12)
#     checks['three_ablations_plus_full_model_present'] = True
#     # 9. Với cấu hình giữa kỳ, đúng 4.506 node và văn bản phải cùng thứ tự mapping.
#     expected = manifest['configuration'].get('expected_nodes')
#     if expected is not None:
#         assert len(nodes) == expected == manifest['graph_stats']['nodes']
#         user_text = pd.read_csv(prepared / 'users_text.csv', dtype=str, keep_default_na=False)
#         np.testing.assert_array_equal(user_text.handle.to_numpy(), nodes.handle.to_numpy())
#         assert not user_text.combined_text.str.strip().eq('').any()
#         checks['fixed_cohort_node_count_and_text_alignment_valid'] = True
#     # [THAY ĐỔI 12 | kiểm tra đầu ra] Bổ sung đối chiếu vector, đặc trưng cặp,
#     # metadata p/q, SBERT chia đoạn và checkpoint. Các phép đối chiếu này không fit lại.
#     # 10. Kiểm tra thành phần mới bằng vector đã lưu, không dựa vào tên mô hình.
#     graph_vectors = np.load(folder / 'models' / 'node_embeddings.npy')
#     text_vectors = np.load(folder / 'models' / 'text_embeddings.npy')
#     assert graph_vectors.shape == (len(nodes), 32)
#     assert text_vectors.shape == (len(nodes), 384)
#     for vectors in (graph_vectors, text_vectors):
#         assert np.isfinite(vectors).all()
#         np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)
#     checks['saved_graph_and_SBERT_vectors_are_finite_normalized_and_aligned'] = True
#     for name, table in pairs_by_split.items():
#         a, b = table['u'].to_numpy(), table['v'].to_numpy()
#         expected_graph = np.hstack([graph_vectors[a] * graph_vectors[b],
#                                    np.abs(graph_vectors[a] - graph_vectors[b])])
#         expected_cosine = (text_vectors[a] * text_vectors[b]).sum(axis=1)
#         with np.load(folder / 'features' / f'{name}_features.npz') as arrays:
#             np.testing.assert_allclose(arrays['embedding'], expected_graph, atol=1e-7)
#             np.testing.assert_allclose(arrays['text'][:, 0], expected_cosine, atol=1e-7)
#         if name == 'test':
#             np.testing.assert_allclose(predictions['Text_SBERT'].to_numpy(), expected_cosine, atol=1e-7)
#     checks['saved_modern_pair_features_recompute_from_vectors'] = True
#     metadata = json.loads((folder / 'models' / 'embedding_metadata.json').read_text(encoding='utf-8'))
#     assert metadata == manifest['embedding_metadata']
#     assert metadata['graph']['p'] == 1 and metadata['graph']['q'] == 0.5
#     assert metadata['text']['chunk_tokens'] == 240 and metadata['text']['revision']
#     assert (folder / 'models' / 'node2vec_state.pt').is_file()
#     checks['modern_encoder_configuration_and_checkpoint_present'] = True
#     # Chỉ ghi passed=True sau tất cả kiểm tra; assert lỗi sẽ dừng trước dòng này.
#     result = {'passed': True, 'checks': checks, 'models_evaluated': len(ranking_metrics),
#               'test_pairs': len(predictions), 'ranking_queries': rankings.query_user.nunique()}
#     (folder / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
#     print(json.dumps(result, indent=2))
# 
# 
# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('results', type=Path)
#     verify(parser.parse_args().results.resolve())
