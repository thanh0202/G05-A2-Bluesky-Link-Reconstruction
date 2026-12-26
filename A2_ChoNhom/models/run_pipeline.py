#!/usr/bin/env python3
"""Huấn luyện mô hình khôi phục liên kết có hướng trong một snapshot."""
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

# [PHÁT TRIỂN TỪ GK — 2026-11-22]
# Vẫn giữ vai trò run_pipeline.py: dữ liệu -> graph/split -> đặc trưng -> học -> đánh giá.
# CT01/02: load_graph, split_grouped; CT03: build_profiles; CT04/06: Features,
# train_classifiers; CT07: gọi embedding_models; CT08: evaluate_ranking;
# CT09/10: difficulty/orientation/run_shuffle; CT11: summarize_rows.
# Mỗi phần có công thức và liên hệ proposal ngay trước hàm liên quan.
# Thu thập và tiền xử lý là hai script riêng trong code/data_preparation/.
# Chạy đầy đủ tám bước bằng run_training.py. Chạy riêng file này chỉ tạo kết quả core.
# SBERT được kiểm tra và dùng lại từ text_assets; không tự encode văn bản mới.
# Đồ thị có hướng: follower -> followed. Dyad chỉ dùng chia block, không gộp nhãn.
# Toàn bộ mã GK gốc nằm ở cuối file dưới dạng #; không thực thi đồng thời.



# ==================== 00. KIỂM TRA THAM SỐ VÀ BẢO VỆ NGUỒN ====================
MAX_SEED=2**32


# [CAU-TRUC CT00] [BO-SUNG KIEM TRA SOM]
# [CONG-THUC I01] seed la integer va 0 <= seed < 2**32; |set(seeds)|=|seeds|>0.
# Khong dung seed thay timestamp, khong co nghia3seed la3dataset doc lap.
def validate_seeds(seeds):
    values=list(seeds)
    if not values or len(set(values))!=len(values):
        raise ValueError('Seeds must be nonempty and distinct')
    if any(isinstance(s,bool) or not isinstance(s,int) or not 0<=s<MAX_SEED for s in values):
        raise ValueError('Each seed must be an integer in [0, 2**32)')
    return values


# [CAU-TRUC CT00] [CONG-THUC I02] out!=input AND out khong la ancestor/descendant
# cua input; out moi/rong. Day la dieu kien toan ven file, khong la mo hinh du doan.
def ensure_separate_output(output,inputs):
    """Cấm output trùng, nằm trong hoặc bao quanh bất kỳ nguồn nào."""
    output=Path(output).resolve()
    if output.exists():
        if not output.is_dir():raise ValueError('Output path is a file; choose a new directory')
        if any(output.iterdir()):raise ValueError('Choose a NEW empty output directory')
    for value in inputs:
        source=Path(value).resolve()
        if output==source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f'Output must be separate from source: {source}')
    return output


def require_files(paths):
    missing=[str(Path(p)) for p in paths if not Path(p).is_file()]
    if missing:raise ValueError('Required input files missing: '+', '.join(missing))


# [CAU-TRUC CT04] [GIU-NGUYEN] Luong hien tai tai su dung SBERT da dong bang.
# Can5asset mapping/documents/manifest/metadata/vector; ham nay chi kiem file,
# load_frozen_text moi kiem hash/thu tu/noidung/shape/norm. Khong tu tao SBERT moi.
def require_text_assets(folder):
    base=Path(folder)/'results'/'seed42'
    require_files(base/p for p in ('split_manifest.json','prepared/nodes.csv',
        'prepared/users_text.csv','models/text_embeddings.npy','models/embedding_metadata.json'))


def validate_training_args(args):
    args.seeds=validate_seeds(args.seeds)
    if min(args.jobs,args.gnn_epochs,args.shuffle_repeats)<1:
        raise ValueError('jobs, gnn-epochs and shuffle-repeats must be >= 1')
    args.out=ensure_separate_output(args.out,[args.edges,args.users_text,args.midterm_dir])
    require_files([args.edges,args.users_text]);require_text_assets(args.midterm_dir)
    return args


# ==================== 01–02. ĐỌC ĐỒ THỊ CÓ HƯỚNG, CHIA DYAD, KIỂM TRA CONTEXT ====================
SPLITS = ("train", "validation", "test")
SAMPLING_STATS: dict = {}


# Đầu vào: danh sách/mảng các cặp (u,v). Đầu ra: int64 có dạng [số_cặp,2].
# Chuẩn hóa cả trường hợp rỗng để các bước chia/lấy mẫu không nhận mảng sai chiều.
# [CAU-TRUC CT01] Chuẩn hóa kiểu/kích thước, không phải mô hình học máy.
# [CONG-THUC D01] pairs thuộc Z^(m x 2), hàng i=(u_i,v_i); m=0 vẫn có shape (0,2).
# Không hoán đổi cột: cột 0 là source, cột 1 là target.
def _pairs(values) -> np.ndarray:
    a = np.asarray(values, dtype=np.int64)
    if not a.size:
        return np.empty((0, 2), dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Pairs must have shape (number_of_pairs, 2).")
    return a


# Chuyển các cặp có thứ tự thành set để kiểm tra tồn tại và loại dòng trùng.
# (A,B) khác (B,A), nên hàm này vẫn bảo toàn hướng follow.
# [CONG-THUC D02] E={(u_i,v_i): i=1..m}; (u,v) != (v,u) khi u!=v.
# Set chỉ bỏ bản ghi trùng cùng thứ tự; không chiếu OR hai chiều.
def _edge_set(values) -> set[tuple[int, int]]:
    return set(map(tuple, _pairs(values).tolist()))


# Chỉ tạo khóa cặp tài khoản không xét thứ tự cho mục đích chia block.
# Ví dụ A->B và B->A có cùng dyad {A,B}; không vì vậy mà gộp hai nhãn cạnh.
# [GK-CU DATA-GK-01] NGUYEN VAN DOAN GIUA KY; CHI LA CHU THICH, KHONG THUC THI.
# Nguồn: run_pipeline.py:59-61; bản đầy đủ trước tinh gọn giữ mã gốc; trích đoạn dưới đây vẫn nguyên văn.
# Lý do lưu: GK dùng canonical cho cạnh vô hướng; nay chỉ dùng cùng quy tắc cho khóa chia dyad, không cho nhãn.
# [BEGIN DATA-GK-01]
# def canonical(a, b):
#     """Đưa cạnh vô hướng về thứ tự nhỏ-trước để (A,B) và (B,A) chỉ tính một lần."""
#     return (a, b) if a < b else (b, a)
# [END DATA-GK-01]
# [THAY-THE] Mã không có dấu # bên dưới mới là phần hiện đang được gọi.
# [CONG-THUC D03] delta(u,v)=(min(u,v),max(u,v)); D={delta(e):e thuộc E}.
# |D| đếm cặp tài khoản, |E| đếm cạnh có hướng. delta chỉ làm khóa block.
# Ví dụ E={(A,B),(B,A)} có |E|=2 nhưng |D|=1.
def _dyads(values) -> set[tuple[int, int]]:
    return {(min(u, v), max(u, v)) for u, v in _edge_set(values)}


# Kiểm tra tên cột ngay khi đọc CSV; báo lỗi rõ file thiếu cột thay vì tiếp tục sai dữ liệu.
# [CAU-TRUC CT01] Kiểm tra schema I/O: required_columns phải là tập con fieldnames.
# Không có công thức dự đoán ở hàm này; thiếu cột thì dừng thay vì tự đoán tên.
def _require_columns(reader, columns, path):
    missing = set(columns) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")


# Đầu vào: đường dẫn CSV quan hệ và CSV văn bản đã chuẩn bị.
# Trả về (handles, edges, texts, stats): handles/texts cùng thứ tự node ID;
# edges[i]=[source_id,target_id], stats mô tả từng loại dòng bị lọc.
# [GK-CU DATA-GK-02] NGUYEN VAN DOAN GIUA KY; CHI LA CHU THICH, KHONG THUC THI.
# Nguồn: run_pipeline.py:135-146; bản đầy đủ trước tinh gọn giữ mã gốc; trích đoạn dưới đây vẫn nguyên văn.
# Lý do lưu: Đoạn gộp OR mất hướng follow được thay bằng follower -> account; vẫn giữ lọc cohort/self-loop.
# [BEGIN DATA-GK-02]
#         for a, b in chunk[['handle', 'handleSeguidor']].itertuples(index=False, name=None):
#             if not a or not b:
#                 counts['missing_endpoint_rows'] += 1
#             elif a == b:
#                 counts['self_loop_rows'] += 1
#                 if a in ids:
#                     counts['selected_self_loop_rows'] += 1
#             elif a not in ids or b not in ids:
#                 counts['outside_scope_rows'] += 1
#             else:
#                 counts['in_scope_rows_before_dedup'] += 1
#                 edges.add(canonical(ids[a], ids[b]))
# [END DATA-GK-02]
# [THAY-THE] Mã không có dấu # bên dưới mới là phần hiện đang được gọi.
# [CONG-THUC D04] V=sort(unique(normalize(handle) từ bảng text)); id:V -> {0,...,n-1}.
# E={(id(handleSeguidor),id(handle)): cả hai thuộc V, source!=target}, bỏ trùng cùng hướng.
# Văn bản cắt tối đa 10.000 ký tự, giữ thứ tự trùng với id; không tạo embedding tại đây.
# [THAY-THE] Hướng đúng là follower -> tài khoản được follow, khác OR projection ở GK.
# FechaHora chỉ thống kê thời gian audit/capture, không phải ngày tạo follow.
def load_graph(edges_path, users_path):
    """Stream the original CSV, restrict to user scope, and retain ordered edges.

    User handles must be nonempty and unique. Empty edge handles, out-of-scope
    edges, loops, and repeated ordered edges are counted and removed. A reverse
    observed edge is independently retained. Text is truncated at 10,000 chars.
    """
    # CSV co the chua mot o van ban rat dai; khong doc ca 4 trieu dong vao RAM.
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
    if not users:
        raise ValueError("User scope is empty.")
    # Sắp xếp handle giúp mapping tái lập và khớp đúng hàng vector SBERT đã lưu.
    # index dùng node ID từ 0 đến n-1; không dùng trực tiếp chuỗi handle trong mô hình.
    handles = sorted(users)
    index = {h: i for i, h in enumerate(handles)}
    n = len(handles)
    # Mã u*n+v biểu diễn duy nhất một cạnh có hướng. Cạnh v->u có mã khác.
    # Đọc từng dòng CSV lớn để không phải nạp toàn bộ bảng quan hệ vào RAM.
    seen: set[int] = set()
    counts = {k: 0 for k in ("input_edge_rows", "empty_handle_rows", "outside_scope_rows",
                            "self_loop_rows", "duplicate_ordered_rows")}
    date_min = date_max = None
    with Path(edges_path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        _require_columns(reader, ("handle", "handleSeguidor"), edges_path)
        for row in reader:
            counts["input_edge_rows"] += 1
            # HUONG BAT BUOC: nguoi theo doi -> tai khoan duoc theo doi.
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
            # Self-loop đã bị loại; ở đây chỉ loại trùng CÙNG chiều.
            # Không được bỏ cạnh ngược vì graph hiện tại là graph có hướng.
            # [CONG-THUC D05] code(u,v)=u*n+v là đơn ánh trên 0<=u,v<n.
            # Khôi phục: u=code//n, v=code%n; code(v,u) khác code(u,v) khi u!=v.
            key = u * n + v
            if key in seen:
                counts["duplicate_ordered_rows"] += 1
                continue
            seen.add(key)
            # FechaHora là mốc audit/capture của dataset, không chứng minh thời điểm
            # bắt đầu follow. Trường này chỉ được thống kê, không dùng chia tương lai.
            date = (row.get("FechaHora") or "").strip()
            if date:
                date_min = min(date_min, date) if date_min else date
                date_max = max(date_max, date) if date_max else date
    # Khôi phục cột source/target từ mã số, sắp xếp để đầu ra đọc CSV ổn định.
    # reciprocal đếm CẠNH có cạnh ngược tồn tại; mỗi dyad hai chiều đóng góp hai cạnh.
    codes = np.array(sorted(seen), dtype=np.int64)
    edges = np.column_stack((codes // n, codes % n)).astype(np.int64)
    if not len(edges):
        raise ValueError("No in-scope edges remain after cleaning.")
    es = _edge_set(edges)
    # [CONG-THUC D06] R=sum_{(u,v) thuộc E} 1[(v,u) thuộc E]; reciprocal_fraction=R/|E|.
    # R đếm CẠNH, nên một dyad hai chiều đóng góp 2, không phải 1.
    # Các nhóm dòng loại bỏ phía trên loại trừ lẫn nhau theo thứ tự continue; tổng phải khớp input.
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


# Đầu vào: toàn bộ cạnh đã làm sạch, số node và seed.
# Đầu ra: context và dict dương train/validation/test; không sửa edges gốc.
# Tỷ lệ áp dụng cho DYAD: context khoảng 70%*80%=56%; dương train 14%;
# validation 15%; test là phần còn lại khoảng 15%. Làm tròn và số chiều/dyad
# khiến tỷ lệ số cạnh có hướng thực tế khác các tỷ lệ danh nghĩa này.
# [GK-CU DATA-GK-03] NGUYEN VAN DOAN GIUA KY; CHI LA CHU THICH, KHONG THUC THI.
# Nguồn: run_pipeline.py:198-224; bản đầy đủ trước tinh gọn giữ mã gốc; trích đoạn dưới đây vẫn nguyên văn.
# Lý do lưu: GK chia cạnh vô hướng; nay xáo khóa dyad rồi đưa mọi cạnh có hướng cùng dyad vào một block.
# [BEGIN DATA-GK-03]
# def split_edges(edges, n, seed, message_fraction=0.8):
#     """Chia cạnh dương 70/15/15; tách train thành ngữ cảnh và nhãn classifier."""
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
#     negative_count = sum(len(positives[key]) for key in ('train', 'validation', 'test'))
#     negatives = sample_negatives(n, negative_count, edges, rng)
#     negatives = np.array(negatives, dtype=np.int32)[rng.permutation(negative_count)]
#     datasets, start = {}, 0
#     for key in ('train', 'validation', 'test'):
#         pos = positives[key]
#         neg = negatives[start:start + len(pos)]
#         start += len(pos)
#         pairs = np.concatenate([pos, neg])
#         labels = np.concatenate([np.ones(len(pos), dtype=np.int8), np.zeros(len(neg), dtype=np.int8)])
#         permutation = rng.permutation(len(pairs))
#         datasets[key] = (pairs[permutation], labels[permutation])
#     return positives['message'], datasets
# [END DATA-GK-03]
# [THAY-THE] Mã không có dấu # bên dưới mới là phần hiện đang được gọi.
# [CAU-TRUC CT02] Chia nhãn; chưa tạo mẫu âm. [PROPOSAL §3/§4, Appendix 3 Protocol].
# [CONG-THUC D07] M=|D|; T=floor(0.70*M); V=floor(0.15*M); C=floor(0.80*T).
# Số dyad: context=C, train-label=T-C, validation=V, test=M-T-V.
# Với M=17.833: C=9.986, train-label=2.497, validation=2.674, test=2.676.
# Tỷ lệ danh nghĩa 56/14/15/15 là theo DYAD; không phải cạnh có hướng chính xác.
# [CONG-THUC D08] block(u,v)=group_id(delta(u,v)); block(v,u)=block(u,v).
# Ánh xạ inverse đưa mọi hướng gốc về cùng block nhưng vẫn trả (u,v) có thứ tự.
# RNG(seed) chỉ quyết định phép xáo; không biến phép chia này thành time-aware splitting.
def split_grouped(edges, n, seed):
    """70/15/15 outer dyads; 80/20 of outer training is context/train targets."""
    edges = _pairs(edges)
    if len(edges) < 4 or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError("Need valid in-range directed edges for splitting.")
    if np.any(edges[:, 0] == edges[:, 1]) or len(_edge_set(edges)) != len(edges):
        raise ValueError("Split input must contain unique, loop-free ordered edges.")
    # canonical là danh sách dyad duy nhất; inverse ánh xạ mỗi cạnh về dyad của nó.
    # Chỉ thao tác trên khóa chia; các block kết quả vẫn lấy cạnh có hướng gốc.
    canonical, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    if len(canonical) < 8:
        raise ValueError("At least eight unordered dyads are required for four blocks.")
    # Cùng dữ liệu + cùng seed tạo cùng phép xáo dyad. Đổi seed để đánh giá
    # mức ổn định của kết quả trước những lần ẩn cạnh khác nhau.
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(canonical))
    n_outer_train = int(np.floor(0.70 * len(canonical)))
    n_validation = int(np.floor(0.15 * len(canonical)))
    n_context = int(np.floor(0.80 * n_outer_train))
    # Khong dung OR de hop canh: (u,v) va (v,u) van la hai nhan co huong.
    # Chi gom cung dyad de chan canh nguoc xuat hien trong context/split khac.
    group_ids = np.empty(len(canonical), dtype=np.int8)
    group_ids[permutation[:n_context]] = 0
    group_ids[permutation[n_context:n_outer_train]] = 1
    group_ids[permutation[n_outer_train:n_outer_train + n_validation]] = 2
    group_ids[permutation[n_outer_train + n_validation:]] = 3
    # Mọi chiều thuộc cùng dyad nhận cùng ID block, vì vậy không thể để A->B
    # ở test nhưng B->A còn xuất hiện trong context hoặc tập train.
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
    # Ở bước này mới có các cạnh dương, nên tạo nhãn 1 tạm để kiểm tra rằng
    # context + ba tập dương phân bổ đầy đủ mọi cạnh quan sát và không trùng dyad.
    assert_protocol(context, {s: (p, np.ones(len(p), dtype=np.int8))
                              for s, p in positive_splits.items()}, edges)
    return context, positive_splits


# Checker của protocol cũ: âm phải vắng mặt ở CẢ HAI chiều trong observed.
# Không dùng checker này cho tập âm đảo chiều mới; dùng assert_robust_protocol.
# Kiểm tra dương có trong đáp án, âm không phải cạnh thật, không trùng split/context.
# [GK-CU DATA-GK-04] NGUYEN VAN DOAN GIUA KY; CHI LA CHU THICH, KHONG THUC THI.
# Nguồn: run_pipeline.py:227-247; bản đầy đủ trước tinh gọn giữ mã gốc; trích đoạn dưới đây vẫn nguyên văn.
# Lý do lưu: Giữ nguyên nguyên tắc che target đã có ở GK; tăng kiểm tra directed và dyad, không gọi GK là chưa kiểm leakage.
# [BEGIN DATA-GK-04]
# def assert_protocol(message, datasets, edges):
#     """Dừng ngay nếu các tập bị trùng, mẫu âm sai hoặc cạnh mục tiêu lọt vào ngữ cảnh."""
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
#         positive_seen |= pos
#         negative_seen |= neg
#     if message_set | positive_seen != edges:
#         raise AssertionError('Some observed edges were lost during splitting')
#     return {'all_splits_disjoint': True, 'negatives_exclude_all_observed_edges': True,
#             'all_scored_positive_edges_absent_from_message_graph': True,
#             'message_and_supervision_partition_all_observed_edges': True}
# [END DATA-GK-04]
# [THAY-THE] Mã không có dấu # bên dưới mới là phần hiện đang được gọi.
# [CONG-THUC D09] E_context hợp P_train hợp P_val hợp P_test = E_observed.
# Các tập dyad giữa context/train/val/test giao nhau rỗng; P_s là tập con E_observed.
# N_s giao E_observed = rỗng; checker này còn đòi reverse(N_s) giao E_observed = rỗng.
# [GIU-NGUYEN] GK đã kiểm che target/nhãn/giao split; điều kiện dyad directed được tăng cường.
# [LUONG LEGACY] Checker này dùng cho các block chỉ dương ban đầu hoặc sampler legacy.
# KHÔNG dùng điều kiện cấm mọi reverse ở đây để phủ nhận âm đảo chiều hiện tại;
# sampler chính gọi robust_sampling.assert_robust_protocol cho phép reverse âm cùng block.
def assert_protocol(context, splits_pairs_labels: Mapping, all_edges):
    """Raise AssertionError on ordered overlap, dyad leakage, or invalid labels."""
    observed = _edge_set(all_edges)
    context = _pairs(context)
    context_set = _edge_set(context)
    assert len(context_set) == len(context), "Repeated ordered context edge"
    assert context_set <= observed, "Context contains a non-observed edge"
    assert all(u != v for u, v in context_set), "Self loop in context"
    used_ordered = set(context_set)
    # Dùng cả kiểm tra ordered edge lẫn dyad để bắt trường hợp gợi ý đảo chiều
    # bị chia sang block khác dù hai ordered edge không hoàn toàn giống nhau.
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
        # Nhau quan giua cac profile: am tinh khong co canh nguoc quan sat.
        assert not any((v, u) in observed for u, v in neg), "Negative has observed reverse edge"
        assert not (_dyads(pairs[labels == 0]) & _dyads(pairs[labels == 1])), "Contradictory dyad labels"
        all_target_positive.update(pos)
        used_ordered.update(ordered)
        used_dyads.update(dyads)
    assert context_set | all_target_positive == observed, "Observed edges not fully allocated"
    return True


# Từ context tạo hai danh sách set: outgoing[u] là các đích u follow;
# incoming[v] là các nguồn đang follow v. Đầu vào tuyệt đối không là full graph.
# [CONG-THUC D10] N_out(u)={v:(u,v) thuộc E_context}; N_in(v)={u:(u,v) thuộc E_context}.
# Hai tập riêng giữ chiều cạnh; không dùng N_out(u) thay N_in(u).
def _neighbors(context, n):
    outgoing = [set() for _ in range(n)]
    incoming = [set() for _ in range(n)]
    for u, v in _pairs(context):
        outgoing[int(u)].add(int(v))
        incoming[int(v)].add(int(u))
    return outgoing, incoming


# Tóm tắt phân bố số: mean/median/quantile và tỷ lệ 0/có tín hiệu.
# Đây là thống kê dữ liệu, không phải metric dự đoán của mô hình.
# [CONG-THUC D11] mean=(sum_i a_i)/m; zero_fraction=sum_i 1[a_i=0]/m;
# positive_fraction=sum_i 1[a_i>0]/m; median,Q25,Q75 tính bằng numpy.quantile.
# m=0 trả None cho đại lượng không xác định, không tự gán 0 để làm đẹp bảng.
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


# Đầu ra là dict ghi JSON: cạnh ngược nào còn thấy được, dương có bao nhiêu
# đường u->w->v, cùng outgoing/incoming neighbors. Cạnh ngược còn thấy là
# vấn đề protocol; đường đi hai bước từ context là tín hiệu hợp lệ, không tự nó
# chứng minh leakage. Trường negative_truth trong metadata mô tả protocol cũ.
# [CAU-TRUC CT02] Kiểm toán chỉ đọc, không sửa split hoặc nhãn.
# [CONG-THUC D12] reverse_visible_s=sum_{(u,v) thuộc P_s} 1[(v,u) thuộc E_context].
# reverse_visible_fraction_s=reverse_visible_s/|P_s|, cần bằng 0 theo dyad protocol.
# [CONG-THUC D13] C_out-in(u,v)=|N_out(u) giao N_in(v)| đếm u->w->v.
# C_out-out=|N_out(u) giao N_out(v)| và C_in-in=|N_in(u) giao N_in(v)| là hai nghĩa khác.
# Two-hop còn trong context là gợi ý hợp lệ có thể làm cạnh dễ, tự nó không chứng minh leakage.
# Metadata negative_truth bên dưới mô tả sampler legacy; main robust có reverse âm riêng.
def audit_context(context, positive_splits, n, all_edges):
    """JSON-ready reciprocity and directed two-hop/CN availability audit."""
    context = _pairs(context)
    es = _edge_set(context)
    outgoing, incoming = _neighbors(context, n)
    result = {}
    for split in SPLITS:
        pairs = _pairs(positive_splits[split])
        reverse = sum((int(v), int(u)) in es for u, v in pairs)
        # CN có hướng ở đây là N_out(u) giao N_in(v), tức số nút trung gian w
        # trong u->w->v. Khác với số người cùng được u và v follow.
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


# ==================== 03. MẪU ÂM GHÉP ĐỘ KHÓ VÀ ÂM ĐẢO CHIỀU ====================
SPLITS = ("train", "validation", "test")
PROFILES = ("random", "joint_matched")
# Cố định trước thực nghiệm; không fit bằng các cạnh dương/nhãn validation/test.
# [CONG-THUC N01] scales(log1p indegree, log1p twohop, cosine)=(1,1,0.15).
# Đây là hằng protocol, không phải trọng số RF/GNN và không được fit bằng AP test.
MATCH_SCALES = {"log1p_target_in_degree": 1.0,
                "log1p_two_hop_paths": 1.0, "text_cosine": 0.15}


# Chuẩn hóa các ordered pair thành mảng int64 [n_pairs,2], kể cả pool rỗng.
# [CAU-TRUC CT03] Kiểm tra dữ liệu: pairs có shape(m,2), mỗi hàng là ordered pair.
# Không có bước huấn luyện hoặc công thức xác suất ở hàm chuẩn hóa này.
def sampler_pairs(values):
    values = np.asarray(values, dtype=np.int64)
    if not values.size:
        return np.empty((0, 2), dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Pairs must have shape (n, 2).")
    return values


# Tập cạnh có thứ tự, dùng để đối chiếu nhãn với observed graph.
# [CONG-THUC N02] E=set((u,v)); giữ thứ tự để nhãn u->v khác nhãn v->u.
def _edges(values):
    return set(map(tuple, sampler_pairs(values).tolist()))


# Khóa không xét hướng chỉ phục vụ ngăn cùng cặp tài khoản xuất hiện khác split.
# [CONG-THUC N03] D(E)={(min(u,v),max(u,v)):(u,v) thuộc E}; chỉ là khóa kiểm giao block.
def sampler_dyads(values):
    return {(min(u, v), max(u, v)) for u, v in _edges(values)}


# Đầu vào: context, dict split -> (pairs,labels), toàn bộ cạnh đáp án.
# Trả True hoặc dừng AssertionError khi phát hiện overlap/nhãn sai.
# Khác checker cũ: CHO PHÉP dương u->v và âm v->u ở CÙNG split;
# vẫn cấm dyad này xuất hiện trong context hoặc split khác.
# [BO-SUNG] Checker có hướng cho absent âm và reverse âm. GK chưa có loại reverse âm này.
# [CONG-THUC N04] P_s thuộc E_obs; N_s giao E_obs=rỗng; E_context hợp mọi P_s=E_obs.
# D(context),D(train),D(validation),D(test) đôi một không giao nhau.
# R_s={(v,u):(u,v) thuộc P_s và (v,u) không thuộc E_obs}; reverse_neg_s phải bằng R_s.
# CHO PHÉP (u,v) dương và (v,u) âm cùng split; KHÔNG cho phép cùng dyad sang split khác.
# Nếu (v,u) thật sự thuộc E_obs thì nó phải giữ nhãn dương trong cùng split.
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
        # Tất cả cạnh dương một chiều của split phải có chiều đảo làm âm tại
        # chính split này. Nếu cả hai chiều đã quan sát thì cả hai đều là dương.
        expected_reverse = {(v, u) for u, v in pos if (v, u) not in observed}
        reverse_neg = {(u, v) for u, v in neg if (v, u) in observed}
        assert reverse_neg == expected_reverse, f"Missing/wrong reverse-negative allocation in {split}"
        # Tách reverse negative khỏi absent-dyad negative. Hai loại có cách
        # diễn giải khác nhau, nên không dùng quy tắc cấm reverse cho mọi âm.
        absent = neg - reverse_neg
        assert len(sampler_dyads(list(absent))) == len(absent), f"Duplicate absent dyad in {split}"
        assert not (sampler_dyads(list(absent)) & sampler_dyads(list(pos))), f"Contradictory absent dyad in {split}"
        # Một dyad quan sát ở hai chiều phải ở cùng block và giữ cả hai nhãn dương.
        assert all((v, u) not in observed or (v, u) in pos for u, v in pos), "Reciprocal positive split apart"
        all_positive.update(pos)
        seen_ordered.update(ordered)
        seen_dyads.update(dyads)
    assert _edges(context) | all_positive == observed, "Observed edges not fully allocated"
    return True


# Thống kê độ lệch ghép cặp; dùng để biết matching gần đúng tốt/xấu đến đâu.
# [CONG-THUC N05] mean=sum(a_i)/m, median=Q50(a), max=max(a); m=0 trả None.
# Đây là thống kê khoảng cách matching, không phải accuracy hoặc loss của mô hình.
def sampler_summary(values):
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "mean": float(a.mean()) if len(a) else None,
            "median": float(np.median(a)) if len(a) else None,
            "max": float(a.max()) if len(a) else None}


# Đầu vào: n node; edges gốc; context; positives của ba split; text[n,d]; seed.
# Đầu ra: profiles[name][split]=(pairs,labels) và metadata có từng cặp ghép.
# Mỗi split có n_pos dương + n_pos âm absent-dyad + toàn bộ âm đảo chiều hợp lệ.
# Vì thêm reverse ngoài tỷ lệ 1:1, tổng tập đánh giá thường có nhiều âm hơn dương.
# [GK-CU DATA-GK-05] NGUYEN VAN DOAN GIUA KY; CHI LA CHU THICH, KHONG THUC THI.
# Nguồn: run_pipeline.py:179-195; bản đầy đủ trước tinh gọn giữ mã gốc; trích đoạn dưới đây vẫn nguyên văn.
# Lý do lưu: Giữ random làm đối chứng nhưng không dùng nó làm đánh giá duy nhất; bổ sung matching và reverse có hướng.
# [BEGIN DATA-GK-05]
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
# [END DATA-GK-05]
# [THAY-THE] Mã không có dấu # bên dưới mới là phần hiện đang được gọi.
# [CAU-TRUC CT03] Nhận P_train/P_val/P_test đã chia từ CT02; không chia lại người dùng.
# [CONG-THUC N06] Absent(u,w): u!=w, (u,w) không thuộc E_obs và (w,u) không thuộc E_obs.
# Mỗi dương có đúng một absent âm trong mỗi profile. Hai profile dùng absent dyad riêng.
# [CONG-THUC N07] N_s=N_absent_s hợp R_s; |N_s|=|P_s|+|R_s|.
# Tổng cặp=2*|P_s|+|R_s|; prevalence=|P_s|/(2*|P_s|+|R_s|), KHÔNG luôn bằng 1/2.
# Ví dụ seed42 test: 4269 dương+4269 absent âm+1083 reverse âm=9621 cặp.
# Hai profile chia sẻ dương và reverse để so ảnh hưởng của cách chọn absent âm.
# Đây là matched case-control benchmark, không phải phân bố mọi cặp ngoài triển khai.
# Thời điểm text vẫn chưa được xác minh; việc lấy âm khó không sửa được giới hạn này.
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
    # Chuẩn hóa L2 để x[u] dot x[v] là cosine; không fit encoder bằng nhãn cạnh.
    # Việc này không tự xác minh thời điểm bài đăng, nên giới hạn thời gian còn nguyên.
    # [CONG-THUC N08] xhat_i=x_i/||x_i||_2; cosine(u,v)=xhat_u dot xhat_v.
    # Chuẩn hóa từng hàng node, không fit encoder text bằng nhãn cạnh; vector 0 bị từ chối.
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 0):
        raise ValueError("Every node needs a nonzero text embedding")
    x = x / norms[:, None]
    observed = _edges(edges)
    pos = {s: sampler_pairs(positives[s]) for s in SPLITS}
    # Kiểm tra phân chia trước khi dùng các cặp làm đích matching.
    # Tạo trước các reverse negative bắt buộc và kiểm tra block.
    # Lúc này chưa lấy âm absent-dyad, nhưng đã kiểm tra đầy đủ phân bổ dương.
    # [CONG-THUC N09] R_s={(v,u):(u,v) thuộc P_s, (v,u) không thuộc E_obs}.
    # Tạo reverse trước absent để kiểm phân bổ nhãn; không đổi một reverse đã quan sát thành âm.
    initial = {}
    for s in SPLITS:
        reverse = np.asarray([(v, u) for u, v in pos[s] if (int(v), int(u)) not in observed], dtype=np.int64).reshape(-1, 2)
        initial[s] = (np.vstack([pos[s], reverse]),
                      np.r_[np.ones(len(pos[s]), np.int8), np.zeros(len(reverse), np.int8)])
    assert_robust_protocol(context, initial, edges)
    # Tín hiệu matching chỉ được tính từ CONTEXT: ma trận thưa A, A@A đếm
    # đường đi u->w->v; bậc vào của target cũng chỉ đếm cạnh còn nhìn thấy.
    # [CONG-THUC N10] A_uv=1[(u,v) thuộc E_context]; C_uv=(A^2)_uv=sum_w A_uw*A_wv.
    # d_in(v)=sum_u A_uv. Chỉ E_context tạo A; hidden edge không được thêm vào ma trận này.
    adjacency = sparse.csr_matrix((np.ones(len(context), np.int32),
        (context[:, 0], context[:, 1])), shape=(n, n))
    two_hop = (adjacency @ adjacency).tocsr()
    in_degree = np.asarray(adjacency.sum(axis=0)).ravel().astype(np.float32)
    log_degree = np.log1p(in_degree)
    # 4506² float32 khoảng 81 MB; tính một lần, độc lập nhãn cạnh.
    cosine = np.clip(x @ x.T, -1., 1.)
    # observed chỉ dùng làm mặt nạ loại nhãn âm giả: chặn cả hai hướng của
    # mọi dyad đã quan sát và chặn đường chéo. Không đưa các cạnh bị ẩn vào A.
    # [CONG-THUC N11] blocked_uv=1[u=v hoặc (u,v) thuộc E_obs hoặc (v,u) thuộc E_obs].
    # Đây chỉ là mặt nạ đảm bảo nhãn absent đúng, không phải đặc trưng đầu vào mô hình.
    # Khi chọn absent(u,v), chặn cả delta(u,v) để nó không tái xuất ở profile/split khác.
    blocked = np.zeros((n, n), dtype=bool)
    blocked[edges[:, 0], edges[:, 1]] = True
    blocked[edges[:, 1], edges[:, 0]] = True
    np.fill_diagonal(blocked, True)
    # Có HAI profile, mỗi profile cần một absent-dyad negative cho mỗi dương.
    # Dành dyad riêng trên toàn bộ profile/split để không học rồi kiểm tra lại âm đó.
    # [CONG-THUC N12] available=n*(n-1)/2-|D_obs|;
    # required=2*sum_s |P_s| vì có 2 profile, mỗi profile 1 absent/dương, tất cả khác dyad.
    # Không đủ pool thì fail; không lặp âm để giả đủ kích thước.
    required = 2 * sum(len(p) for p in pos.values())
    available = n * (n - 1) // 2 - len(sampler_dyads(edges))
    if required > available:
        raise ValueError(f"Need {required} globally distinct absent dyads; only {available} available")
    profiles = {name: {} for name in PROFILES}
    matches, split_stats = [], {}
    # Duyệt theo split trước profile: không cho test tiêu thụ pool của train/val.
    # Thứ tự train -> validation -> test bảo đảm test không tiêu thụ pool
    # trước và làm thay đổi dữ liệu train/validation. RNG riêng cho từng bước.
    for split_id, split in enumerate(SPLITS):
        positive = pos[split]
        reverse = initial[split][0][len(positive):]
        split_stats[split] = {"positive": len(positive), "reverse_negative": len(reverse)}
        for profile_id, profile in enumerate(PROFILES):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), split_id, profile_id, 3107]))
            selected = []
            # Profile đối chứng: âm ngẫu nhiên thường cách dương khá xa về
            # cả cấu trúc và nội dung. Vẫn kiểm tra nhãn và dyad như mọi profile.
            # [GIU-NGUYEN/DOI-CHUNG] Random sampling vẫn có, nhưng nay giữ orientation được rút.
            # Rejection loại blocked; mỗi absent dyad được chọn tối đa một hướng.
            # GK đã có negative exclusion; điểm mới là có thêm profile matched và reverse negatives.
            if profile == "random":
                # Uniform ordered pair rejection, một orientation/absent dyad.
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
                # Chỉ dùng random tie-break khi các khoảng cách hoàn toàn bằng nhau.
                # Thứ tự positive là một phần protocol; lưu nguyên cả cặp matching.
                # Profile chính: với mỗi dương u->v, tìm âm u->target cùng u.
                # Do đó source-outdegree khớp chính xác; các tín hiệu khác ghép gần.
                # Cache cả hàng đường đi theo source để tránh tính lặp lại.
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
                    # Ưu tiên khớp có/không đường đi hai bước. Nếu hết ứng viên
                    # cùng trạng thái thì fallback được ghi rõ, không coi là khớp hoàn hảo.
                    # [CONG-THUC N13] Với dương(u,v), âm(u,w) giữ cùng source u.
                    # Ưu tiên 1[C_uw>0]=1[C_uv>0]. Khi pool cùng trạng thái hết, fallback sang
                    # mọi absent w hợp lệ cùng source; fallback được ghi, không giả là khớp hoàn hảo.
                    same_status = (paths[eligible] > 0) == (paths[v] > 0)
                    fallback = not bool(same_status.any())
                    candidates = eligible if fallback else eligible[same_status]
                    # Khoảng cách = (delta log(1+in_degree)/1)^2
                    #             + (delta log(1+two_hop)/1)^2 + (delta cosine/0.15)^2.
                    # Thang 1,1,0.15 cố định trước thực nghiệm, không ước lượng từ test.
                    # Chọn gần nhất đồng thời về cấu trúc và nội dung, không chỉ một phía.
                    # [CONG-THUC N14] D(w|u,v)=[log(1+d_in(w))-log(1+d_in(v))]^2
                    #                   +[log(1+C_uw)-log(1+C_uv)]^2
                    #                   +[(cos(u,w)-cos(u,v))/0.15]^2.
                    # Chọn w*=argmin D trong pool hợp lệ; tie chính xác dùng RNG(seed).
                    # d_out(u) khớp tuyệt đối vì cùng u; d_in, C, cosine chỉ khớp gần, không đảm bảo bằng nhau.
                    # Thang đã cố định trước; không chọn matching theo lỗi hoặc AP của mô hình test.
                    distances = ((log_degree[candidates]-log_degree[v]) / MATCH_SCALES["log1p_target_in_degree"])**2
                    distances += ((log_paths[candidates]-log_paths[v]) / MATCH_SCALES["log1p_two_hop_paths"])**2
                    distances += ((cosine[u, candidates]-cosine[u, v]) / MATCH_SCALES["text_cosine"])**2
                    # Khi có nhiều khoảng cách đúng bằng nhau, seed quyết định tie-break.
                    # Chặn cả dyad đã lấy để không chọn lại cùng cặp ở hướng khác.
                    best = np.flatnonzero(distances == distances.min())
                    at = int(rng.choice(best)); target = int(candidates[at])
                    blocked[u, target] = blocked[target, u] = True
                    selected.append((u, target))
                    # Lưu positive_target và negative_target cùng source, đường đi,
                    # cosine, bậc và cờ fallback để tái kiểm tra từng phép ghép.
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
            # Ghép nhãn thật: dương=1; absent và reverse=0. Xáo thứ tự sau khi
            # tạo nhãn để mô hình không học vị trí dòng trong bảng làm đáp án.
            # [CONG-THUC N15] y(e)=1 nếu e thuộc P_s; y(e)=0 nếu e thuộc N_absent_s hoặc R_s.
            # Áp cùng permutation cho pairs và y để giữ căn hàng, không làm model học vị trí dòng.
            # Nhãn 0 chỉ là chưa quan sát trong snapshot, không có nghĩa không thể follow trong tương lai.
            absent = np.asarray(selected, np.int64).reshape(-1, 2)
            pairs = np.vstack([positive, absent, reverse])
            labels = np.r_[np.ones(len(positive), np.int8), np.zeros(len(absent)+len(reverse), np.int8)]
            shuffle = np.random.default_rng(np.random.SeedSequence([int(seed), split_id, profile_id, 6199])).permutation(len(pairs))
            profiles[profile][split] = pairs[shuffle], labels[shuffle]
    for datasets in profiles.values():
        assert_robust_protocol(context, datasets, edges)
    # Kiểm tra chéo profile: absent dyads không bị dùng lại ở bất kỳ block nào.
    # Kiểm toán chéo cả hai profile: một absent dyad chỉ được dùng một lần.
    # Dương/reverse giống nhau giữa profile là có chủ ý để so sánh phép lấy âm.
    # [CONG-THUC N16] D(N_absent_{p,s}) giao D(N_absent_{q,t})=rỗng với (p,s)!=(q,t).
    # Chỉ absent âm phải khác giữa profile; P_s và R_s giống giữa profile là đối chứng có chủ đích.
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
    # Tổng hợp mức lệch cosine/bậc và số fallback; không che giấu những cặp
    # âm còn khác dương khá xa dù đã chọn gần nhất trong pool còn hợp lệ.
    # [CONG-THUC N17] fallback_count=sum_i 1[fallback_i]; thống kê |cos_pos-cos_neg|
    # và |log1p(d_pos)-log1p(d_neg)| để công khai độ lệch sau matching.
    # Chênh còn lớn không bị giấu hoặc xóa mẫu để làm kết quả đẹp hơn.
    summaries = {}
    for split in SPLITS:
        selected = [m for m in matches if m["split"] == split]
        summaries[split] = {"matched_pairs": len(selected),
            "same_status_fallback_count": sum(m["same_status_pool_exhausted_fallback"] for m in selected),
            "distance": sampler_summary([m["fixed_scaled_squared_distance"] for m in selected]),
            "absolute_cosine_gap": sampler_summary([abs(m["positive_cosine"]-m["negative_cosine"]) for m in selected]),
            "absolute_log1p_degree_gap": sampler_summary([abs(np.log1p(m["positive_target_in_degree"])-np.log1p(m["negative_target_in_degree"])) for m in selected])}
    # metadata là hồ sơ benchmark, không chứa trọng số mô hình học. Thiết kế
    # matched dùng đặc trưng của dương để tạo tập ứng viên có điều kiện; không
    # đồng nghĩa đây là tỷ lệ/phân bố cặp gặp ngoài triển khai thực tế.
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


# ==================== 04–06. SBERT ĐÓNG BĂNG, ĐẶC TRƯNG CẶP, LR/RF VÀ METRIC ====================
ROOT = Path(__file__).resolve().parent.parent
BASE_VERSION = 'directed-dyad-blocked-hard-negative-sage-v1'
# Tên 7 cột cấu trúc S có hướng; T có cosine và hai cờ về văn bản.
# Cohort hiện tại đều có text nên hai cờ là 1 và 0, chỉ giữ schema chứ không mang nhãn.
S_NAMES = ['directed_two_hop_paths', 'directed_two_hop_jaccard',
           'directed_two_hop_adamic_adar', 'preferential_attachment_out_in',
           'directed_two_hop_resource_allocation', 'source_out_degree', 'target_in_degree']
T_NAMES = ['sbert_cosine', 'both_have_text', 'one_has_text']
LOG_PATH = None


# Ghi cùng nội dung ra màn hình và run.log; flush giúp theo dõi khi chạy dài.
def log(text):
    line=f'[{time.strftime("%H:%M:%S")}] {text}'
    print(line, flush=True)
    if LOG_PATH is not None:
        with LOG_PATH.open('a',encoding='utf-8') as f: f.write(line+'\n')


# Lưu cấu hình/kiểm tra UTF-8; allow_nan=False chặn NaN làm số liệu mơ hồ.
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


# Lưu bảng có header và UTF-8 BOM để Excel Windows đọc đúng tiếng Việt.
# fields cho phép giữ schema khi generator không có bản ghi.
def write_csv(path, records, fields=None):
    records = list(records)
    fields = fields or (list(records[0]) if records else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


# Đọc bảng thành dictionary; utf-8-sig nhận được cả CSV có hoặc không BOM.
def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


# SHA256 kiểm tra nội dung; bytes/modified_ns phát hiện nguồn bị đổi khi chạy.
# Hash nguồn không bị sửa không đồng nghĩa đã xác minh thời gian bài đăng.
def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    s = path.stat()
    return {'path': str(path.resolve()), 'sha256': h.hexdigest(), 'bytes': s.st_size,
            'modified_ns': s.st_mtime_ns}


# Tái dùng SBERT đóng băng sau khi kiểm tra nguồn, mapping và tài liệu đúng.
# Đầu vào: gói text assets, handles đã sắp, văn bản đã cap, hash CSV nguồn.
# Đầu ra: ma trận (n,384) và provenance; không tái dùng embedding graph từ split khác.
# [GK-CU BEGIN models-01]
# Nguồn GK: embedding_models.py:179-211
# [THAY-THE] GK tạo/cache SBERT bằng chunk+weighted pooling; hiện tại chỉ tái dùng vector TEXT đã kiểm tra.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
#             token_ids = [model.tokenizer.unk_token_id]
#         for begin in range(0, len(token_ids), CHUNK_TOKENS):
#             part = token_ids[begin:begin + CHUNK_TOKENS]
#             chunks.append(model.tokenizer.decode(part, skip_special_tokens=True))
#             owners.append(node)
#             weights.append(len(part))
#     log(f'  SBERT: {len(chunks):,} đoạn cho {len(texts):,} tài khoản')
#     pooled = np.zeros((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float32)
#     totals = np.zeros(len(texts), dtype=np.float32)
#     for begin in range(0, len(chunks), 512):
#         stop = min(begin + 512, len(chunks))
#         vectors = model.encode(chunks[begin:stop], batch_size=32, show_progress_bar=False,
#                                normalize_embeddings=True, convert_to_numpy=True)
#         indices = np.asarray(owners[begin:stop])
#         batch_weights = np.asarray(weights[begin:stop], np.float32)
#         np.add.at(pooled, indices, vectors * batch_weights[:, None])
#         np.add.at(totals, indices, batch_weights)
#         log(f'  SBERT: đã encode {stop:,}/{len(chunks):,} đoạn')
#     # [THAY ĐỔI 07] Gộp vector đoạn bằng trung bình có trọng số số token,
#     # sau đó chuẩn hóa L2 thành một vector/user để tính cosine cho cặp tài khoản.
#     pooled /= np.maximum(totals[:, None], 1)
#     pooled = normalize(pooled).astype(np.float32)
#     metadata = {'model': SBERT_MODEL, 'revision': SBERT_REVISION,
#                 'chunk_tokens': CHUNK_TOKENS, 'chunks': len(chunks), 'users': len(texts),
#                 'maximum_document_wordpieces': max_tokens, 'dimensions': pooled.shape[1],
#                 'pooling': 'token-count-weighted mean of normalized chunk embeddings then L2 normalize',
#                 'encoding_seconds': time.perf_counter() - start, 'cache_hit': False,
#                 'uses_edge_labels': False}
#     np.savez_compressed(cache_file, embedding=pooled, metadata=json.dumps(metadata))
#     return pooled, metadata
# [GK-CU END models-01]
# [CAU-TRUC CT04 | TEXT] [PROPOSAL mục 3,6,8.2; Appendix3 Proposed Method]
# [CONG-THUC T01] Đoạn j của user u có vector e_uj đã L2-normalize, trọng số
# w_uj=số token: m_u=sum_j(w_uj*e_uj)/sum_j(w_uj), e_u=m_u/||m_u||_2.
# Đây là pooling đã chạy trong GK, KHÔNG phải lần encode mới ở loader hiện tại.
# Điều kiện tái dùng: shape=(n,384), ||e_u||_2 xấp xỉ1, hash/handle order/text khớp.
# [THAY-THE] Không đọc graph embedding GK vì graph/split đã đổi. Hash đúng chưa
# chứng minh mọi bài đăng có trước snapshot; temporal_window_verified vẫn False.
def load_frozen_text(midterm, handles, texts, users_hash):
    """Chỉ tái dùng SBERT độc lập nhãn; tuyệt đối không dùng graph embedding cũ.

    Kiểm tra hash bảng nguồn, mapping và từng chuỗi đã cap trước khi tái dùng.
    Dù hợp lệ theo snapshot, thời điểm bài đăng vẫn chưa được audit ở bước này.
    """
    folder = midterm / 'results' / 'seed42'
    if any(not text.strip() for text in texts):
        raise ValueError('This fixed-cohort experiment requires nonempty text for every user')
    # Kiểm tra hash CSV rồi kiểm tra từng handle theo đúng hàng vector.
    # Vector đúng số chiều nhưng sai mapping node vẫn làm đặc trưng sai nên phải dừng.
    manifest = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
    if not any(s['sha256'] == users_hash for s in manifest['sources']):
        raise ValueError('Text source hash differs from the frozen SBERT run')
    nodes = read_csv(folder / 'prepared' / 'nodes.csv')
    if [r['handle'] for r in nodes] != handles:
        raise ValueError('SBERT node order differs from current node mapping')
    csv.field_size_limit(10_000_000)
    docs = read_csv(folder / 'prepared' / 'users_text.csv')
    # Kiểm tra cả chuỗi văn bản đã cap, không chỉ tên model; phải đúng tài liệu đã encode.
    if [r['handle'] for r in docs] != handles or [r['combined_text'] for r in docs] != texts:
        raise ValueError('Frozen SBERT documents differ from current capped text')
    path = folder / 'models' / 'text_embeddings.npy'
    values = np.load(path, allow_pickle=False)
    if values.shape != (len(handles), 384) or not np.isfinite(values).all():
        raise ValueError('Invalid frozen SBERT vectors')
    np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1., atol=2e-6)
    metadata = json.loads((folder / 'models' / 'embedding_metadata.json').read_text(encoding='utf-8'))['text']
    # Encoder cần độc lập nhãn cạnh. temporal_window_verified=False vẫn được giữ:
    # nguồn/text hợp lệ không xác nhận mọi bài đăng có trước mốc snapshot.
    if metadata.get('uses_edge_labels') is not False:
        raise ValueError('Text provenance does not establish an encoder independent of edge labels')
    return values.astype(np.float32), {'source': fingerprint(path), 'metadata': metadata,
             'mapping_and_documents_verified': True, 'temporal_window_verified': False}


# Bộ trích xuất cho ordered pair (u,v), chỉ lưu adjacency/degree từ context.
# S=7 cấu trúc, E=64 từ hai vai trò 32 chiều, T=3 văn bản; Fusion=74.
# Cùng một extractor cố định được dùng cho train/validation/test.
# [GK-CU BEGIN models-02]
# Nguồn GK: run_pipeline.py:283-342
# [THAY-THE] Thay neighbor vô hướng, degree_min/max và embedding chung bằng cấu trúc có hướng và hai vai trò.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# class Features:
#     """Tạo ba nhóm đặc trưng: Structural + Node2Vec (PyTorch) + Sentence-BERT."""
# 
#     def __init__(self, n, message_edges, texts, present, seed, dimensions=32):
#         self.n = n
#         self.present = present
#         self.neighbors = [set() for _ in range(n)]
#         for a, b in message_edges:
#             self.neighbors[int(a)].add(int(b))
#             self.neighbors[int(b)].add(int(a))
#         self.degree = np.array([len(items) for items in self.neighbors], dtype=np.float32)
# 
#         self.inverse_log = np.zeros(n, dtype=np.float64)
#         mask = self.degree > 1
#         self.inverse_log[mask] = 1 / np.log(self.degree[mask])
#         self.inverse_degree = np.zeros(n, dtype=np.float64)
#         mask = self.degree > 0
#         self.inverse_degree[mask] = 1 / self.degree[mask]
# 
#         row = np.concatenate([message_edges[:, 0], message_edges[:, 1]])
#         col = np.concatenate([message_edges[:, 1], message_edges[:, 0]])
#         self.adjacency = sparse.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n))
# 
#         # [THAY ĐỔI 01] Thay lớp học embedding cũ bằng hàm trong module mới.
#         # Node2Vec chỉ thấy message_edges; SBERT chỉ thấy văn bản, không thấy nhãn cạnh.
#         self.embedding, self.graph_metadata, self.graph_state = train_node2vec(
#             self.neighbors, dimensions, seed, log)
#         cache_dir = os.environ.get('BLUESKY_CACHE_DIR', str(HERE.parent / 'models_cache'))
#         self.sbert_embedding, self.text_metadata = build_sbert_embeddings(texts, cache_dir, log)
# 
#     def transform(self, pairs):
#         """Đổi danh sách cặp node thành các ma trận đặc trưng cùng thứ tự hàng."""
#         structure = np.zeros((len(pairs), len(STRUCTURE_NAMES)), dtype=np.float32)
#         for i, (a, b) in enumerate(pairs):
#             a, b = int(a), int(b)
#             common = self.neighbors[a] & self.neighbors[b]
#             cn = len(common)
#             da, db = float(self.degree[a]), float(self.degree[b])
#             denominator = da + db - cn
#             structure[i] = [cn, cn / denominator if denominator else 0,
#                             sum(self.inverse_log[c] for c in common), da * db,
#                             sum(self.inverse_degree[c] for c in common), min(da, db), max(da, db)]
# 
#         a, b = pairs[:, 0], pairs[:, 1]
#         # Node2Vec latent: Tích Hadamard + Trị tuyệt đối hiệu (64 chiều)
#         product = self.embedding[a] * self.embedding[b]
#         difference = np.abs(self.embedding[a] - self.embedding[b])
#         latent = np.concatenate([product, difference], axis=1)
# 
#         # Sentence-BERT Cosine Similarity
#         cosine = (self.sbert_embedding[a] * self.sbert_embedding[b]).sum(axis=1).astype(np.float32)
#         both = self.present[a] & self.present[b]
#         one = self.present[a] ^ self.present[b]
#         text = np.column_stack([cosine, both, one]).astype(np.float32)
# 
#         return {'structure': structure, 'embedding': latent, 'text': text,
#                 'structure_text': np.concatenate([structure, text], axis=1),
#                 'structure_embedding': np.concatenate([structure, latent], axis=1),
#                 'embedding_text': np.concatenate([latent, text], axis=1),
#                 'fusion': np.concatenate([structure, latent, text], axis=1)}
# [GK-CU END models-02]
# [CAU-TRUC CT05 | ĐẶC TRƯNG CẶP] [PROPOSAL mục6,8.2; Appendix3 Proposed/Ablation]
# [CONG-THUC S01] Trên CONTEXT E_c: N+(u)={w:(u,w) in E_c}, N-(v)={w:(w,v) in E_c}.
# P_uv=N+(u) giao N-(v); mỗi w thuộc P_uv tạo đường u->w->v. d(w)=din(w)+dout(w).
# GK dùng N(u) giao N(v) với neighbor đối xứng, khác định nghĩa directed two-hop.
# transform chỉ nhận pairs, không nhận labels: dương/âm dùng cùng một phép tính.
# Toàn bộ neighbor và degree lấy từ context, không lấy từ full observed graph.
class Features:
    """Đặc trưng có hướng: quan hệ u→v dùng N_out(u) giao N_in(v).

    Hai embedding source/target khác vai trò nên product/absdiff không còn đối xứng.
    Khác bản 74 chiều giữa kỳ: ý nghĩa S và encoder graph đã đổi, phải chạy lại.
    """
    def __init__(self, n, context, source_vectors, target_vectors, text_vectors):
        # out[u] là người u follow trong context; inc[v] là người follow v.
        # Giao out[u] với inc[v] ứng với đường u->w->v còn nhìn thấy.
        self.out = [set() for _ in range(n)]
        self.inc = [set() for _ in range(n)]
        for u, v in context:
            self.out[int(u)].add(int(v)); self.inc[int(v)].add(int(u))
        self.dout = np.array([len(s) for s in self.out], np.float32)
        self.din = np.array([len(s) for s in self.inc], np.float32)
        self.total = self.dout + self.din
        self.source = source_vectors; self.target = target_vectors; self.text = text_vectors

    # Đầu vào (m,2); đầu ra dictionary ma trận đặc trưng cho baseline/ablation.
    # Không nhận y: đặc trưng dương/âm được tính bằng cùng quy tắc.
    def transform(self, pairs):
        s = np.zeros((len(pairs), 7), np.float32)
        for i, (u, v) in enumerate(pairs):
            u, v = int(u), int(v)
            common = self.out[u] & self.inc[v]
            count = len(common); union = len(self.out[u] | self.inc[v])
            # S lần lượt: số path hai bước; Jaccard out(u),in(v);
            # Adamic-Adar tổng 1/log(total_degree(w)); outdegree(u)*indegree(v);
            # Resource Allocation tổng 1/total_degree(w); outdegree(u); indegree(v).
            # Mọi degree đều từ context. Path gián tiếp hợp lệ khi target/đảo chiều đã bị ẩn.
            # [CONG-THUC S02] S1=|P_uv|; S2=|P_uv|/|N+(u) hợp N-(v)| (union0=>0).
            # S3=AA_dir=sum_{w in P_uv}1/ln(d(w)); S4=PA_dir=dout(u)*din(v).
            # S5=RA_dir=sum_{w in P_uv}1/d(w); S6=dout(u); S7=din(v).
            # S là giá trị THÔ. Với w trong P_uv, d(w)>=2 nên ln(d(w))>0.
            # [THAY-THE] degree_min/max GK đổi thành bậc source/target, không sort u,v.
            s[i] = [count, count / union if union else 0.,
                    sum(1 / math.log(float(self.total[w])) for w in common),
                    self.dout[u] * self.din[v], sum(1 / float(self.total[w]) for w in common),
                    self.dout[u], self.din[v]]
        u, v = pairs[:, 0], pairs[:, 1]
        # E(u,v)=[source[u] nhân từng phần target[v] || |source[u]-target[v]|].
        # Hai bảng khác vai trò nên đảo u,v không nhất thiết giữ nguyên E.
        # [CONG-THUC E01] E(u,v)=[s_u odot t_v || |s_u-t_v|] thuộc R^(32+32).
        # s_u=source role, t_v=target role; || là NỐI, odot là nhân từng chiều.
        # GK dùng chung z_u,z_v nên đối xứng. Nay E(v,u) dùng s_v,t_u, có thể khác.
        e = np.hstack([self.source[u] * self.target[v], np.abs(self.source[u] - self.target[v])])
        # SBERT đã L2-normalize nên tích vô hướng bằng cosine.
        # Hai cờ còn lại cố định trong cohort này, không chứa nhãn cạnh.
        # [CONG-THUC T02] cos(e_u,e_v)=(e_u dot e_v)/(||e_u||*||e_v||)=e_u dot e_v
        # vì vector đã chuẩn L2. T=[cos,both_have_text,one_has_text].
        # Cohort mọi user có text => both=1,one=0 là hằng, không mang nhãn cạnh.
        # Cosine riêng đối xứng nên không tự phân biệt u->v và v->u.
        t = np.column_stack([(self.text[u] * self.text[v]).sum(1), np.ones(len(pairs)), np.zeros(len(pairs))]).astype(np.float32)
        # [CONG-THUC F01] F=S||E||T thuộc R^74=R^(7+64+3).
        # [GIU-NGUYEN] Ablation: bỏ text S||E=71; bỏ walk S||T=10; bỏ S E||T=67.
        # Giữ số chiều74 không có nghĩa giữ nguyên ý nghĩa feature/encoder GK.
        return {'structure': s, 'embedding': e, 'text': t,
                'structure_embedding': np.hstack([s,e]), 'structure_text': np.hstack([s,t]),
                'embedding_text': np.hstack([e,t]), 'fusion': np.hstack([s,e,t])}


# Chọn ngưỡng score có F1=2PR/(P+R) cao nhất từ VALIDATION do caller truyền.
# Test và từng nhóm test phải dùng nguyên ngưỡng, không tối ưu lại riêng.
# [GK-CU BEGIN models-03]
# Nguồn GK: run_pipeline.py:346-350
# [GIU-NGUYEN] Tối đa F1 validation đã có ở GK; đổi tên biến không phải thêm chính sách ngưỡng.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# def best_threshold(labels, scores):
#     """Tìm ngưỡng có F1 cao nhất trên VALIDATION, sau đó giữ nguyên cho test."""
#     precision, recall, thresholds = precision_recall_curve(labels, scores)
#     f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
#     return float(thresholds[int(np.argmax(f1))])
# [GK-CU END models-03]
# [CAU-TRUC CT06 | NGƯỠNG GỐC] [PROPOSAL mục4; Appendix3 Evaluation]
# [CONG-THUC B01] tau*=argmax_tau F1_val(tau); F1=2*Precision*Recall/(Precision+Recall).
# PR curve có điểm cuối không có threshold tương ứng => dùng p[:-1],r[:-1].
# max(...,1e-15) bảo vệ chia0; hòa giữ phần tử argmax đầu. Test giữ nguyên tau.
# BA/FPR10 là chính sách BỔ SUNG trong summarize_results.py --stage threshold; GK chưa có.
def best_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    return float(thresholds[int(np.argmax(f))])


# AP/AUC dùng score liên tục; precision/recall/F1 và TP/FP/TN/FN dùng ngưỡng cố định.
# AP khác accuracy và phụ thuộc prevalence; so model phải dùng cùng tập cặp/nhãn.
# [GK-CU BEGIN models-04]
# Nguồn GK: run_pipeline.py:353-368
# [THAY-THE] GK xuất cả AP và PR-AUC hình thang; bảng chính hiện dùng AP, không đồng nhất hai cách tính.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# def evaluate(labels, scores, threshold):
#     """Tính chỉ số xếp hạng và phân loại tại ngưỡng đã chọn, kèm ma trận nhầm lẫn."""
#     precision, recall, _ = precision_recall_curve(labels, scores)
#     prediction = scores >= threshold
#     tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
#     return {'n_pairs': len(labels), 'n_positive': int(labels.sum()),
#             'n_negative': int(len(labels) - labels.sum()),
#             'roc_auc': float(roc_auc_score(labels, scores)),
#             'average_precision': float(average_precision_score(labels, scores)),
#             'pr_auc_trapezoid': float(auc(recall, precision)),
#             'f1': float(f1_score(labels, prediction, zero_division=0)),
#             'precision': float(precision_score(labels, prediction, zero_division=0)),
#             'recall': float(recall_score(labels, prediction, zero_division=0)),
#             'threshold_from_validation': threshold,
#             'true_positive': int(tp), 'false_positive': int(fp),
#             'true_negative': int(tn), 'false_negative': int(fn)}
# [GK-CU END models-04]
# [CAU-TRUC CT06 | BINARY METRICS] [PROPOSAL mục4,9]
# [CONG-THUC B02] yhat=1{score>=tau}; TP=sum1{y=1,yhat=1}; FP=sum1{y=0,yhat=1}.
# TN=sum1{y=0,yhat=0}; FN=sum1{y=1,yhat=0}; Prec=TP/(TP+FP); Rec=TP/(TP+FN).
# F1=2TP/(2TP+FP+FN); mẫu số0=>0. AP=sum_k(Rec_k-Rec_(k-1))*Prec_k.
# ROC-AUC=P(score_dương>score_âm)+0.5*P(hòa). AP/AUC dùng score, không dùng tau.
# AP khác accuracy và PR-AUC hình thang; thay tau đổi F1 nhưng không đổi AP/AUC.
def metric(y, scores, threshold):
    pred = scores >= threshold
    tp = int(((y == 1) & pred).sum()); fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum()); fn = int(((y == 1) & ~pred).sum())
    return {'n_pairs': len(y), 'n_positive': int(y.sum()), 'n_negative': int((y == 0).sum()),
            'roc_auc': float(roc_auc_score(y, scores)), 'average_precision': float(average_precision_score(y, scores)),
            'precision': tp / (tp+fp) if tp+fp else 0., 'recall': tp / (tp+fn) if tp+fn else 0.,
            'f1': 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            'threshold_from_validation': float(threshold), 'true_positive': tp, 'false_positive': fp,
            'true_negative': tn, 'false_negative': fn}


# Fit 7 phương pháp LR/RF theo nhóm S/E/T và các tổ hợp của chúng.
# Runner mới cũng dùng helper này; train/validation do caller cấp quyết định protocol.
# [GK-CU BEGIN models-05]
# Nguồn GK: run_pipeline.py:371-405
# [GIU-NGUYEN] Giữ họ LR/RF và grid GK; đổi feature source/group thành DirectedWalk; runner mới cấp split.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# def train_and_validate(features, labels, seed, jobs, has_text):
#     # [THAY ĐỔI 08 | tên đầu ra] Đổi các nhãn SVD còn sót thành Node2Vec cho đúng
#     # thuật toán trong ZIP gốc và bản sửa; đổi tên nhãn không phải thêm mô hình SVD.
#     """Fit các LR/RF trên train; chọn siêu tham số bằng AP của validation."""
#     learned, tuning_rows = {}, []
#     train_x, valid_x = features['train'], features['validation']
#     train_y, valid_y = labels['train'], labels['validation']
#     specs = [('Structural_LR', 'structure', 'lr'), ('Structural_RF', 'structure', 'rf'),
#              ('Node2Vec_LR', 'embedding', 'lr'), ('Structure_Node2Vec_RF', 'structure_embedding', 'rf')]
#     if has_text:
#         specs += [('Structure_Text_RF', 'structure_text', 'rf'),
#                   ('Node2Vec_Text_RF', 'embedding_text', 'rf'), ('Fusion_RF', 'fusion', 'rf')]
# 
#     for model_name, group, kind in specs:
#         log(f'Training {model_name}; select settings using validation AP only')
#         start = time.perf_counter()
#         candidates = []
#         for setting in ([0.1, 1.0, 10.0] if kind == 'lr' else [2, 8]):
#             if kind == 'lr':
#                 model = make_pipeline(StandardScaler(), LogisticRegression(C=setting, max_iter=1500, random_state=seed))
#                 parameters = {'C': setting}
#             else:
#                 model = RandomForestClassifier(n_estimators=160, max_depth=16, min_samples_leaf=setting,
#                                                max_features='sqrt', random_state=seed, n_jobs=jobs)
#                 parameters = {'min_samples_leaf': setting, 'n_estimators': 160, 'max_depth': 16}
#             model.fit(train_x[group], train_y)
#             score = model.predict_proba(valid_x[group])[:, 1]
#             ap = float(average_precision_score(valid_y, score))
#             tuning_rows.append({'model': model_name, 'parameters': json.dumps(parameters),
#                                 'validation_average_precision': ap})
#             candidates.append((ap, model, parameters))
#         _, model, parameters = max(candidates, key=lambda item: item[0])
#         learned[model_name] = {'model': model, 'group': group, 'parameters': parameters,
#                                'training_tuning_seconds': time.perf_counter() - start}
#     return learned, tuning_rows
# [GK-CU END models-05]
# [CAU-TRUC CT06 | LR/RF/FUSION/ABLATION] [PROPOSAL mục5-6; TN1]
# [CONG-THUC LR01] x'_j=(x_j-mu_j_train)/sigma_j_train; StandardScaler dùng scale1
# cho cột std0. LR: p(y=1|x')=sigmoid(w dot x'+b), sigmoid(a)=1/(1+exp(-a)).
# C là nghịch độ regularization. Scaler chỉ FIT bằng train rồi transform val/test.
# [CONG-THUC RF01] RF_score(x)=mean_{b=1..160}p_b(y=1|leaf_b(x)); p_b từ nhãn leaf.
# Không mặc định predict_proba là xác suất đã calibration cho triển khai tự nhiên.
# [CONG-THUC F02] theta*=argmax_theta AP_val(model_fit_train(theta)).
# LR C=.1/1/10; RF min_leaf=2/8. Không chọn theo test, không fit lại bằng nhãn test.
# [GIU-NGUYEN] AP-validation tuning, RF160/depth16 và ba ablation đã có ở GK.
# Runner robust mới giữ model được chọn CỐ ĐỊNH giữa random/joint test profiles.
def train_classifiers(features, labels, seed, jobs):
    specs = [('Structural_LR','structure','lr'), ('Structural_RF','structure','rf'),
             ('DirectedWalk_LR','embedding','lr'), ('Structure_DirectedWalk_RF','structure_embedding','rf'),
             ('Structure_Text_RF','structure_text','rf'), ('DirectedWalk_Text_RF','embedding_text','rf'),
             ('Fusion_RF','fusion','rf')]
    fitted = {}; tuning = []
    for name, group, kind in specs:
        best = None
        # LR thử C=0.1,1,10; C nhỏ tăng regularization; max_iter=1500.
        # RF thử min_samples_leaf=2,8; cố định 160 cây, max_depth=16, max_features=sqrt.
        # Chọn grid bằng AP validation, không chọn dựa vào test AP.
        for value in ([.1,1.,10.] if kind == 'lr' else [2,8]):
            if kind == 'lr':
                # Scaler trong Pipeline chỉ fit mean/std từ train, rồi áp dụng cho validation/test.
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=1500, random_state=seed))
            else:
                clf = RandomForestClassifier(n_estimators=160,max_depth=16,max_features='sqrt',
                         min_samples_leaf=value,random_state=seed,n_jobs=jobs)
            clf.fit(features['train'][group], labels['train'])
            score = clf.predict_proba(features['validation'][group])[:,1]
            ap = float(average_precision_score(labels['validation'], score))
            tuning.append({'model':name,'parameter':value,'validation_ap':ap})
            # Hòa AP giữ cấu hình xuất hiện trước. Lưu model đã chọn và nhóm cột/setting;
            # không fit lại với nhãn test sau khi chọn cấu hình.
            if best is None or ap > best[0]: best=(ap,clf,value)
        fitted[name]={'model':best[1], 'group':group, 'setting':best[2], 'validation_ap':best[0]}
    return fitted,tuning


# Trả score cho cùng danh sách cặp: Random, heuristic, cosine, control và LR/RF.
# Tên model thành cột predictions.csv; điểm heuristic không bắt buộc là xác suất.
# [GK-CU BEGIN models-06]
# Nguồn GK: run_pipeline.py:408-423
# [THAY-THE] Giữ random hash theo cặp/seed đã có ở GK; nay cặp giữ hướng và thêm đối chứng cạnh ngược.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# def predict_all(features, pairs, learned, has_text, seed):
#     """Trả điểm của mọi baseline cho cùng danh sách cặp để so sánh công bằng."""
#     a, b = pairs[:, 0].astype(np.uint64), pairs[:, 1].astype(np.uint64)
#     code = (a * np.uint64(0x9E3779B185EBCA87)) ^ (b * np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed)
#     code ^= code >> np.uint64(33)
#     code *= np.uint64(0xFF51AFD7ED558CCD)
#     code ^= code >> np.uint64(33)
#     predictions = {'Random': (code >> np.uint64(11)).astype(np.float64) / 2 ** 53}
#     for i, name in enumerate(
#             ['Common_Neighbors', 'Jaccard', 'Adamic_Adar', 'Preferential_Attachment', 'Resource_Allocation']):
#         predictions[name] = features['structure'][:, i]
#     if has_text:
#         predictions['Text_SBERT'] = features['text'][:, 0]
#     for name, fitted in learned.items():
#         predictions[name] = fitted['model'].predict_proba(features[fitted['group']])[:, 1]
#     return predictions
# [GK-CU END models-06]
# [CONG-THUC B03] ReverseControl(u,v)=1{(v,u) in E_context}; dyad-block đúng=>score0.
# Random=hash(u,v,seed) scale vào [0,1), không học. Heuristic dùng S1..S5, text dùng T1.
# LR/RF predict_proba trên đúng group đã fit; phải so cùng cặp và nhãn giữa model.
def predict(features, pairs, learned, seed, context_set):
    # Điểm Random xác định theo ordered pair và seed, không tùy thứ tự gọi.
    u,v = pairs[:,0].astype(np.uint64),pairs[:,1].astype(np.uint64)
    h = (u*np.uint64(0x9E3779B185EBCA87)) ^ (v*np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed)
    h ^= h >> np.uint64(33); h *= np.uint64(0xFF51AFD7ED558CCD); h ^= h >> np.uint64(33)
    result={'Random':(h>>np.uint64(11)).astype(float)/(2**53)}
    for i,name in enumerate(['Directed_TwoHop','Directed_Jaccard','Directed_AdamicAdar','PA_OutIn','Directed_RA']):
        result[name]=features['structure'][:,i]
    result['Text_SBERT']=features['text'][:,0]
    # Control xem cạnh đảo có còn lộ trong context không. Khi chặn toàn dyad,
    # điểm hằng 0 không cho đáp án tắt; AP của control hằng bằng tỷ lệ dương.
    result['Reverse_Edge_Control']=np.array([float((int(b),int(a)) in context_set) for a,b in pairs])
    for name,item in learned.items(): result[name]=item['model'].predict_proba(features[item['group']])[:,1]
    return result


# Lưu node_id của cặp và nhãn nếu có, để truy vết prediction về ground truth.
def save_pairs(path, pairs, labels=None):
    rows=({'u':int(u),'v':int(v),**({'label':int(labels[i])} if labels is not None else {})}
          for i,(u,v) in enumerate(pairs))
    write_csv(path,rows,['u','v','label'] if labels is not None else ['u','v'])


# ==================== 08. TẬP ỨNG VIÊN VÀ ĐÁNH GIÁ XẾP HẠNG ====================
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


# Đầu vào: graph đáp án, context, ba block dương, seed và tỷ lệ âm/dương.
# forbidden_pairs phải nhận TOÀN BỘ cặp train/validation đã fit/chọn model,
# kể cả âm lấy mẫu. Bỏ tham số này có nguy cơ kiểm tra lại âm mô hình đã học.
# Đầu ra: profiles[ratio]={pairs,labels,query_ids,kind} và metadata từng source.
# [GK-CU BEGIN GK-RANK-CANDIDATES]
# Nguồn nguyên văn: run_pipeline.py:426-454 (bản giữa kỳ đã nộp).
# [THAY-THE] Cũ canonical hóa cạnh vô hướng, đưa hai đầu thành query, tối đa 500 người dùng và 100 âm/query. Cũ ĐÃ chặn all_edges và forbidden_negatives; không phải mới chặn ở bản này.
# Chỉ lưu bằng chú thích; không bỏ dấu # để chạy cùng logic hiện tại.
# def ranking_candidates(n, test_pairs, test_labels, all_edges, forbidden_negatives, seed,
#                        max_users=500, negatives_per_user=100):
#     """Tạo danh sách gợi ý thử nghiệm: láng giềng test và tối đa 100 nonedges/user."""
#     targets = defaultdict(set)
#     for a, b in test_pairs[test_labels == 1]:
#         targets[int(a)].add(int(b))
#         targets[int(b)].add(int(a))
#     rng = np.random.default_rng(seed + 400)
#     users = sorted(targets)
#     if len(users) > max_users:
#         users = sorted(map(int, rng.choice(users, size=max_users, replace=False)))
#     groups, all_pairs = [], set()
#     for user in users:
#         negative_targets = set()
#         allowed_count = sum(1 for v in range(n) if user != v and canonical(user, v) not in all_edges
#                             and canonical(user, v) not in forbidden_negatives)
#         count = min(negatives_per_user, allowed_count)
#         while len(negative_targets) < count:
#             candidate = int(rng.integers(n))
#             pair = canonical(user, candidate)
#             if candidate != user and pair not in all_edges and pair not in forbidden_negatives:
#                 negative_targets.add(candidate)
#         rows = [(canonical(user, v), 1) for v in sorted(targets[user])]
#         rows += [(canonical(user, v), 0) for v in sorted(negative_targets)]
#         order = rng.permutation(len(rows))
#         rows = [rows[i] for i in order]
#         groups.append((user, rows))
#         all_pairs.update(pair for pair, _ in rows)
#     return groups, np.array(sorted(all_pairs), dtype=np.int32)
# [GK-CU END GK-RANK-CANDIDATES]

# [CAU-TRUC CT08 | RANKING CÓ HƯỚNG] [PROPOSAL mục4,9.1; Appendix3 Evaluation Protocol]
# [THAY-THE] Giữ sampled ranking nhưng giữ ordered pair u->v; query là SOURCE
# có test dương. Không thêm v làm source trừ khi v có test dương riêng.
# [CONG-THUC R01] Với query u, P_u={v:(u,v) thuộc TEST+}.
# A_u={v!=u: dyad{u,v} không thuộc observed và không thuộc dyad train/validation}.
# M_u={v:(v,u) thuộc TEST+ và(u,v) không thuộc observed}, chỉ khi u có query.
# M_u là âm reverse; A_u là âm absent-dyad. Full observed chỉ làm đáp án/mask,
# không thêm hidden edge vào context dùng trích đặc trưng hoặc message passing.
# [CONG-THUC R02] Với ratio r, L_u=r*|P_u|;
# a_u=min(max(0,L_u-|M_u|),|A_u|);
# N_u^(r)=M_u hợp prefix(a_u,shuffle(A_u)).
# Âm thực tế=|M_u|+a_u; shortfall=max(0,L_u-âm_thực_tế);
# excess=max(0,|M_u|-L_u). Không nhân bản âm để ép đủ tỷ lệ.
# [BO-SUNG] Cùng pool đã xáo cho r=10,100 nên ratio10 là tập con ratio100.
# Reverse bắt buộc vẫn giữ đủ; nguồn thiếu ứng viên được ghi metadata.
# [GIU-NGUYEN VỀ NGUYÊN TẮC] Cũ đã chặn mẫu âm train/validation; bản mới chặn
# TOÀN DYAD của các cặp đã dùng, kể cả hướng ngược, để giữ protocol có hướng.
# [CONG-THUC R03] priority_v lấy từ RNG(seed,source); đầu vào sắp theo priority.
# Stable sort theo -score giữ thứ tự đó khi hòa; priority độc lập nhãn/score,
# tránh ưu tiên dương chỉ vì được nối trước. Mọi model dùng đúng cùng ứng viên.
# Giới hạn: sampled closed-world snapshot, chưa toàn bộ đích khi triển khai.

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
    # Full graph chỉ dùng xác định đáp án và cặp không hợp lệ. Mọi cạnh trong
    # context phải là cạnh thật; các block dương phải phân bổ hết observed.
    observed_array = ranking_pairs(edges, n, "edges")
    context_array = ranking_pairs(context, n, "context")
    observed = set(map(tuple, observed_array.tolist()))
    if len(observed) != len(observed_array):
        raise ValueError("edges contains repeated ordered pairs")
    if not set(map(tuple, context_array.tolist())) <= observed:
        raise ValueError("context contains a non-observed edge")
    blocks = {name: ranking_pairs(positives[name], n, name)
              for name in ("train", "validation", "test")}
    # Kiểm tra block giúp không vô tình đánh giá một test dyad đã có trong context.
    # Ngăn hai chiều của một dyad rơi vào context/train/validation/test khác nhau.
    # Giữ hướng trong ordered edge; chỉ khóa dyad dùng để kiểm tra overlap.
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
    # Cấm cả hai chiều của mẫu đã dùng trong supervised train/validation.
    # Chỉ loại observed edges là chưa đủ: các âm train/validation cũng là dữ liệu đã học.
    forbidden = ranking_pairs([] if forbidden_pairs is None else forbidden_pairs,
                       n, "forbidden_pairs")
    forbidden_dyads = {(min(u, v), max(u, v)) for u, v in forbidden.tolist()}
    test_dyads = {(min(u, v), max(u, v)) for u, v in blocks["test"].tolist()}
    if forbidden_dyads & test_dyads:
        raise ValueError("forbidden_pairs must not include a test-positive dyad")

    # Một query = một source có ít nhất một TEST dương. Dương trong query là
    # toàn bộ target thật bị ẩn của source đó, không chỉ target được dự đoán tốt.
    test_by_source = defaultdict(set)
    for u, v in blocks["test"].tolist():
        test_by_source[u].add(v)
    if not test_by_source:
        raise ValueError("At least one test positive is required")
    # Với test dương một chiều u->v, âm đảo v->u chỉ vào ranking khi v cũng có
    # query hợp lệ. Vì vậy số reverse trong ranking có thể ít hơn bảng phân loại.
    mandatory_by_source = defaultdict(set)
    for u, v in blocks["test"].tolist():
        if (v, u) not in observed and v in test_by_source:
            mandatory_by_source[v].add(u)

    # Chặn cả hai hướng của mọi dyad đã quan sát, trừ âm đảo chiều test được
    # thêm riêng bên trên. Không xem cạnh train/val chưa lộ trong context là âm.
    blocked_by_source = defaultdict(set)
    for u, v in observed:
        blocked_by_source[u].add(v)
        blocked_by_source[v].add(u)
    for u, v in forbidden_dyads:
        blocked_by_source[u].add(v)
        blocked_by_source[v].add(u)
    # kind giải thích nguồn nhãn: positive / reverse_test / absent_dyad.
    # query_ids trùng source của từng cặp, dùng nhóm điểm theo tài khoản.
    collected = {r: {"pairs": [], "labels": [], "query_ids": [], "kind": []}
                 for r in ratios}
    query_stats = []
    # Lấy pool đích hợp lệ riêng cho từng source. Source khác nhau có RNG riêng
    # nên việc thêm một query không xáo lại các ứng viên của query đã có.
    for source in sorted(test_by_source):
        positive = np.array(sorted(test_by_source[source]), dtype=np.int64)
        mandatory = np.array(sorted(mandatory_by_source[source]), dtype=np.int64)
        allowed = np.ones(n, dtype=bool)
        allowed[source] = False
        if blocked_by_source[source]:
            allowed[np.fromiter(blocked_by_source[source], dtype=np.int64)] = False
        pool = np.flatnonzero(allowed)
        # Luồng RNG riêng cho sampling và thứ tự tie; source khác không ảnh hưởng.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(source), 7131]))
        pool = pool[rng.permutation(len(pool))]
        # Priority xáo target độc lập nhãn/điểm mô hình. Khi điểm bằng nhau,
        # stable sort sẽ dùng thứ tự này, tránh ưu tiên dương chỉ vì được nối trước.
        priority = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(source), 9817])
        ).random(n)
        # Lấy prefix của CÙNG pool đã xáo: ứng viên 1:10 nằm trong 1:100.
        # Reverse bắt buộc được tính trong quota âm; nếu nhiều hơn quota vẫn giữ đủ.
        for ratio in ratios:
            # Không nhân bản âm để ép đủ tỷ lệ. Pool thiếu thì take bị chặn,
            # metadata ghi shortfall. Điều này quan trọng với source nhiều dương.
            desired = ratio * len(positive)
            take = min(max(0, desired - len(mandatory)), len(pool))
            negative = np.concatenate([mandatory, pool[:take]])
            target = np.concatenate([positive, negative])
            labels = np.r_[np.ones(len(positive), dtype=np.int8),
                           np.zeros(len(negative), dtype=np.int8)]
            kind = np.array(["positive"] * len(positive) +
                            ["reverse_test"] * len(mandatory) +
                            ["absent_dyad"] * take, dtype="U12")
            # Các mô hình phải nhận đúng cùng pairs và thứ tự, kể cả thứ tự
            # xử lý hòa điểm. labels chỉ dùng làm đáp án để tính metric.
            order = np.argsort(priority[target], kind="stable")
            item = collected[ratio]
            item["pairs"].append(np.column_stack([
                np.full(len(target), source, dtype=np.int64), target
            ])[order])
            item["labels"].append(labels[order])
            item["query_ids"].append(np.full(len(target), source, dtype=np.int64))
            item["kind"].append(kind[order])
            # Lưu requested/actual/shortfall/excess theo source để biết tỷ lệ
            # thực tế. Không mô tả mọi query là đúng 1:100 khi số đích không đủ.
            query_stats.append({
                "ratio": ratio, "source": int(source), "n_positive": len(positive),
                "requested_negatives": desired, "actual_negatives": len(negative),
                "mandatory_reverse_negatives": len(mandatory),
                "available_absent_dyad_negatives": len(pool),
                "shortfall": max(0, desired - len(negative)),
                "excess_from_mandatory": max(0, len(mandatory) - desired),
            })
    # Nối các query thành mảng lớn; query_ids cho phép khôi phục ranh giới.
    # Metadata ghi rõ phép xếp hạng lấy mẫu, giới hạn nguồn và quy tắc ties.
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


# Đầu vào: nhãn 0/1, điểm càng cao càng tốt và query ID cùng thứ tự ứng viên.
# Đầu ra: bảng từng query + macro mean; mọi source có trọng số bằng nhau.
# Không có threshold test và không fit lại mô hình trong hàm này.
# [GK-CU BEGIN GK-RANK-METRICS]
# Nguồn nguyên văn: run_pipeline.py:457-479 (bản giữa kỳ đã nộp).
# [GIU-NGUYEN] Macro mean theo user có từ GK. [THAY-THE] Bản mới query có hướng, thêm MRR/nDCG. GK tính K=10/20/50; kết quả mới chỉ mặc định K=10/20, chưa có K=50.
# Chỉ lưu bằng chú thích; không bỏ dấu # để chạy cùng logic hiện tại.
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
#                 per_user.append({'model': name, 'user_id': user, 'k': k,
#                                  'candidate_count': len(candidates), 'positive_count': int(labels.sum()),
#                                  'precision_at_k': precision, 'recall_at_k': recall})
#         rows.append({'model': name, 'n_query_users': len(groups),
#                      **{key: float(np.mean(values)) for key, values in accum.items()}})
#     return rows, per_user
# [GK-CU END GK-RANK-METRICS]

# [CAU-TRUC CT08 | CHẤT LƯỢNG TOP-K] [PROPOSAL mục4,9.1; Appendix3]
# [CONG-THUC R04] Query q có N_q ứng viên, P_q=sum(y_q)>0;
# pi_q là phép sắp giảm score (stable ties), rel_i=y[pi_q(i)], i bắt đầu từ 1.
# w=min(K,N_q); H_q(K)=sum_{i=1..w}rel_i;
# Precision_q@K=H_q(K)/w; Recall_q@K=H_q(K)/P_q.
# Mẫu số precision là min(K,N_q), không luôn bằng K khi query ngắn.
# [CONG-THUC R05] RR_q=1/min{i:rel_i=1}; MRR=(1/|Q|)*sum_q RR_q.
# Chỉ rank dương ĐẦU TIÊN dùng cho RR; mỗi query buộc có dương.
# [CONG-THUC R06] DCG_q@K=sum_{i=1..w}rel_i/log2(i+1);
# IDCG_q@K=sum_{i=1..min(w,P_q)}1/log2(i+1);
# nDCG_q@K=DCG_q@K/IDCG_q@K; relevance là nhị phân0/1.
# [CONG-THUC R07] Metric_macro=(1/|Q|)*sum_q Metric_q.
# Mỗi source có trọng số bằng nhau; không gộp hết cặp rồi gọi làmacro.
# [GIU-NGUYEN] Không threshold/tune bằng TEST. Code hiện tính K=10,20;
# K=50 nguyên văn GK được lưu phía trên nhưng chưa tính trong kết quả mới.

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
    # Nhóm một lần để không quét lại hàng trăm nghìn ứng viên cho mỗi source.
    # Stable sort giữ nguyên tie priority ban đầu bên trong từng query.
    grouped_ids = np.argsort(query_ids, kind="stable")
    ordered_queries = query_ids[grouped_ids]
    boundaries = np.r_[0, np.flatnonzero(ordered_queries[1:] != ordered_queries[:-1]) + 1,
                       len(grouped_ids)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ids = grouped_ids[start:stop]
        query = query_ids[ids[0]]
        # Xếp giảm dần theo score. stable giữ nguyên priority độc lập nhãn
        # của các ứng viên bằng điểm, nên các model dùng cùng quy tắc ties.
        ordered = ids[np.argsort(-scores[ids], kind="stable")]
        relevance = labels[ordered].astype(np.int8)
        n_positive = int(relevance.sum())
        if n_positive < 1:
            raise ValueError("Every query must contain at least one positive")
        # Rank bắt đầu từ 1. MRR của query = 1/rank_dương_đầu_tiên,
        # ví dụ dương đầu ở hạng 4 thì reciprocal rank = 0.25.
        positive_ranks = np.flatnonzero(relevance) + 1
        row = {"query_id": int(query), "n_candidates": len(ids),
               "n_positive": n_positive, "mrr": 1. / int(positive_ranks[0])}
        for k in ks:
            # Query ít hơn K ứng viên: dùng toàn bộ query và mẫu số min(K,N).
            # Precision@K = số dương top K / số vị trí được xét.
            # Recall@K = số dương top K / toàn bộ dương của query.
            width = min(int(k), len(ids))
            top = relevance[:width]
            hits = int(top.sum())
            # DCG giảm trọng số theo hạng: relevance_i/log2(i+1), i từ 1.
            # IDCG là DCG tốt nhất khi đưa các dương lên đầu; nDCG = DCG/IDCG.
            discount = 1. / np.log2(np.arange(width, dtype=np.float64) + 2.)
            ideal = float(discount[:min(width, n_positive)].sum())
            row[f"precision_at_{k}"] = hits / width
            row[f"recall_at_{k}"] = hits / n_positive
            row[f"ndcg_at_{k}"] = float((top * discount).sum()) / ideal
        records.append(row)
    # Macro mean tính từng tài khoản như nhau, khác với cộng hết cạnh rồi tính
    # một metric duy nhất; source nhiều cạnh không được tự có trọng số lớn hơn.
    metric_names = ["mrr"] + [f"{name}_at_{k}" for k in ks
                               for name in ("precision", "recall", "ndcg")]
    summary = {"n_queries": len(records), "n_candidates": len(labels),
               "n_positive": int(labels.sum())}
    summary.update({name: float(np.mean([row[name] for row in records]))
                    for name in metric_names})
    return records, summary


# ==================== 07–11. HUẤN LUYỆN VÀ ĐÁNH GIÁ CÙNG PROTOCOL ====================
VERSION = 'directed-feedback-complete-v3'
CORE = ['Structural_RF','Structure_DirectedWalk_RF','Structure_Text_RF',
        'DirectedWalk_Text_RF','Fusion_RF','Directed_GraphSAGE']


# Dấu vân tay cho mảng đã xếp liên tiếp trong bộ nhớ; dùng lưu vết context/cặp.
# Đây là kiểm tra tính toàn vẹn, không phải đặc trưng đưa vào mô hình.
def sha_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


# Xuất mỗi dòng u,v,label và điểm của TẤT CẢ phương pháp trên cùng cặp.
# File này là bằng chứng để các bộ kiểm tra tự tính lại AP/AUC/F1 về sau.
def save_predictions(path, pairs, labels, scores):
    write_csv(path, ({'u':int(u),'v':int(v),'label':int(labels[i]),
         **{m:float(s[i]) for m,s in scores.items()}} for i,(u,v) in enumerate(pairs)))


# Tắt gradient trong inference: checkpoint đã chọn được dùng nguyên trạng.
# x có dạng (n_nodes,386): SBERT384 + log1p(out-degree) + log1p(in-degree).
@torch.no_grad()
# [CAU-TRUC CT07] [BO-SUNG] [PROPOSAL: baseline GNN, muc 5, 8.2]
# [CONG-THUC U01] score(u,v)=sigmoid(<W_s*z_u,W_t*z_v>/sqrt(h)+b).
# Tai checkpoint da chon bang validation; encode context va decode tung batch.
# Khong goi optimizer, khong fit lai cho profile test/ranking moi.
def gnn_predict(checkpoint, x, context, pairs):
    """Chỉ inference checkpoint đã chọn trên validation; không có nhãn test."""
    model=DirectedSAGE(**checkpoint['model_init'])
    model.load_state_dict(checkpoint['model_state_dict']); model.eval()
    operators=build_operators(len(x),context)
    z=model.encode(torch.from_numpy(np.ascontiguousarray(x)),**operators)
    out=[]
    for start in range(0,len(pairs),65536):
        p=torch.from_numpy(np.ascontiguousarray(pairs[start:start+65536]))
        out.append(torch.sigmoid(model.decode(z,p)).numpy())
    return np.concatenate(out) if out else np.empty(0,np.float32)


# Chấm điểm cùng tập ordered pairs cho heuristic, LR/RF và GNN.
# Hàm KHÔNG nhận nhãn test: không thể fit hay chọn ngưỡng dựa vào nhãn trong đây.
# Kết quả là dict tên_model -> mảng điểm, cùng thứ tự với pairs.
# [GK-CU BEGIN root-02]
# Nguon GK: run_pipeline.py:408-423; luu nguyen van, KHONG thuc thi.
# [THAY-THE] Chuyen heuristic sang co huong, them GNN/reverse control. GIU random hash theo cap/seed da co o GK; cap dau vao nay giu huong.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# | def predict_all(features, pairs, learned, has_text, seed):
# |     """Trả điểm của mọi baseline cho cùng danh sách cặp để so sánh công bằng."""
# |     a, b = pairs[:, 0].astype(np.uint64), pairs[:, 1].astype(np.uint64)
# |     code = (a * np.uint64(0x9E3779B185EBCA87)) ^ (b * np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed)
# |     code ^= code >> np.uint64(33)
# |     code *= np.uint64(0xFF51AFD7ED558CCD)
# |     code ^= code >> np.uint64(33)
# |     predictions = {'Random': (code >> np.uint64(11)).astype(np.float64) / 2 ** 53}
# |     for i, name in enumerate(
# |             ['Common_Neighbors', 'Jaccard', 'Adamic_Adar', 'Preferential_Attachment', 'Resource_Allocation']):
# |         predictions[name] = features['structure'][:, i]
# |     if has_text:
# |         predictions['Text_SBERT'] = features['text'][:, 0]
# |     for name, fitted in learned.items():
# |         predictions[name] = fitted['model'].predict_proba(features[fitted['group']])[:, 1]
# |     return predictions
# [GK-CU END root-02]
# [CAU-TRUC CT06/CT07] [PROPOSAL: muc 5-6; TN1]
# [CONG-THUC U02] Score_all = {score_m(u_i,v_i)}; moi model cung thu tu cap i.
# Heuristic dung S, RF/LR dung nhom S/E/T; GNN dung node386 + context rieng.
# Khong noi nham GNN nam trong Fusion74. Batch chi chia tai bo nho, khong doi cap.
def score_all(extractor,pairs,learned,seed,context_set,checkpoint,x,context):
    # Chia lô tránh tạo đồng thời hàng chục mảng đặc trưng cho 400.000 cặp.
    chunks=defaultdict(list)
    for start in range(0,len(pairs),32768):
        part=pairs[start:start+32768]
        features=extractor.transform(part)
        for m,s in predict(features,part,learned,seed,context_set).items():
            chunks[m].append(s)
    scores={m:np.concatenate(v) for m,v in chunks.items()}
    scores['Directed_GraphSAGE']=gnn_predict(checkpoint,x,context,pairs)
    return scores


# Mô tả độ khó tập đánh giá, không thay nhãn và không chọn model.
# Tách dương / âm absent-dyad / âm đảo chiều vì các loại này có phân bố khác nhau.
# So tỷ lệ có 2-hop và cosine để phát hiện benchmark phân biệt lớp quá dễ.
# [CAU-TRUC CT03/CT09] [BO-SUNG] [PROPOSAL: muc 8-10; gop y do kho ca duong/am]
# [CONG-THUC U03] rate_2hop(G)=sum_i 1[C_i>0]/|G|;
# mean_cos(G)=sum_i cosine_i/|G|; degree/path tu context, khong tu full observed.
# G gom positive, absent-dyad negative, reverse negative va all-negative.
# Khong doi label, khong loai mau du doan dung de co tinh lam diem giam.
def difficulty(extractor,pairs,y,observed):
    f=extractor.transform(pairs)
    cn=f['structure'][:,0]; cosine=f['text'][:,0]
    reverse=np.array([(int(v),int(u)) in observed for u,v in pairs]) & (y==0)
    kinds={'positive':y==1,'absent_dyad_negative':(y==0)&~reverse,
           'reverse_negative':reverse,'all_negative':y==0}
    rows=[]
    for name,mask in kinds.items():
        if not mask.any():continue
        rows.append({'kind':name,'n':int(mask.sum()),
            'two_hop_nonzero_fraction':float(np.mean(cn[mask]>0)),
            'mean_two_hop':float(cn[mask].mean()),'mean_cosine':float(cosine[mask].mean()),
            'mean_source_out_degree':float(f['structure'][mask,5].mean()),
            'mean_target_in_degree':float(f['structure'][mask,6].mean())})
    return rows


# Với dyad dương CHỈ CÓ MỘT CHIỀU, so điểm u->v với điểm v->u.
# Cạnh thuận đúng thắng được 1, hòa 0,5, thua 0. Mốc ngẫu nhiên khoảng 0,5.
# Không dùng dyad reciprocal vì khi đó cả hai chiều đều là nhãn dương.
# [CAU-TRUC CT08] [BO-SUNG] [PROPOSAL: muc 4, 9; do thi co huong]
# [CONG-THUC U04] win_rate = mean(1[s(u,v)>s(v,u)] + 0.5*1[s(u,v)=s(v,u)]).
# Chi xet dyad quan sat mot chieu: (u,v) duong, (v,u) am. Dyad reciprocal
# khong dung doi chung nay vi ca hai chieu deu co the la duong that.
# Moc 0.5 la hoa/khong phan biet huong; day khong phai ROC-AUC toan bo test.
def orientation(pairs,y,scores,observed):
    index={tuple(map(int,p)):i for i,p in enumerate(pairs)}
    candidates=[(i,index[(int(v),int(u))]) for i,(u,v) in enumerate(pairs)
        if y[i]==1 and (int(v),int(u)) not in observed]
    if not candidates:raise ValueError('No eligible one-way test dyad')
    forward=np.array([i for i,j in candidates]); reverse=np.array([j for i,j in candidates])
    assert np.all(y[reverse]==0)
    metrics=[]; rows=[]
    for m,s in scores.items():
        delta=s[forward]-s[reverse]
        metrics.append({'model':m,'n_dyads':len(forward),
            'paired_direction_win_rate_ties_half':float(np.mean((delta>0)+.5*(delta==0)))})
    for i,j in candidates:
        rows.append({'source':int(pairs[i,0]),'target':int(pairs[i,1]),
            **{m+'_forward':float(s[i]) for m,s in scores.items()},
            **{m+'_reverse':float(s[j]) for m,s in scores.items()}})
    return rows,metrics


# Đối chứng sanity: giữ graph/đặc trưng/nhãn val-test, chỉ xáo NHÃN TRAIN.
# repeat=0 là RF nhãn thật cùng cấu hình cố định; repeat=1..5 là các lần xáo.
# Không chọn lần xáo tốt nhất. ROC kỳ vọng quanh 0,5; AP quanh tỷ lệ dương.
# Đối chứng này không chứng minh timestamp văn bản đúng hoặc loại trừ mọi leakage.
# [CAU-TRUC CT10] [BO-SUNG] [PROPOSAL: kiem tra leakage/sanity]
# [CONG-THUC U05] y_train_shuffled = permutation(y_train);
# learn RF(X_train,y_train_shuffled), evaluate tren y_val/y_test NGUYEN BAN.
# Xao nhan train, KHONG xao graph/context hoac chon lan xao tot nhat.
# RF doi chung co leaf=8 co dinh; true_labels_fixed_config la doi chung cung
# cau hinh, khong dong nhat voi model Fusion da duoc grid-search o bang chinh.
# ROC-AUC ky vong quanh0.5, AP quanh prevalence pi=P/(P+N), khong bat buoc0.5.
# Nguong F1 van chon tren validation. Pass khong chung minh cutoff text hop le.
def run_shuffle(folder,features,labels,test_pairs,test_y,test_scores,seed,jobs,repeats):
    """Sanity control: chỉ xáo NHÃN TRAIN, không xáo graph/val/test.

    RF cố định leaf=8 trước khi chạy; không chọn lần xáo tốt nhất.
    AP kỳ vọng phụ thuộc tỷ lệ dương; không khẳng định AP phải đúng 0,5.
    """
    rows=[]; probs=[]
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


# MỘT THÍ NGHIỆM HOÀN CHỈNH cho một seed; trả 6 nhóm bảng để gộp ba seed.
# handles: node_id -> handle; edges: (n_edges,2); text: (n_nodes,384).
# Một lượt chọn bộ model/seed bao gồm nhiều cấu hình thử trên validation;
# không phải chỉ có đúng một lời gọi fit vật lý cho toàn bộ các phương pháp.
# [CAU-TRUC CT01 -> CT10] [PROPOSAL: muc 3-6, 8-9; TN1-TN4]
# [THAY-THE] Thay luong main() GK vo huong bang luong ordered/dyad; ma main()
# Mã GK đầy đủ vẫn ở gói lưu vết trước; bản gọn giữ các khối GK-CU trong code.
# [CONG-THUC U06] model*_m = argmax_config AP_val(model_m(config)).
# Hoc directed walk tren context; fit S/E/T classifiers va GNN bang train.
# Chon model/checkpoint/nguong bang validation joint+reverse, dong bang khi
# cham random/joint/ranking. Full observed chi la dap an/nhan/mask, KHONG la
# adjacency cap cho Features hay message passing. Chung cohort la transductive.
def run_seed(args,handles,edges,text,seed):
    folder=args.out/f'seed{seed}'; folder.mkdir()
    n=len(handles); started=time.perf_counter()
    # BƯỚC 1 — CHIA VÀ ẨN CẠNH.
    # positives chứa cạnh thật dùng làm nhãn train/validation/test.
    # Context là tập cạnh duy nhất được dùng cho tính cấu trúc/message passing.
    # Chia dyad ngoài 70/15/15; lấy 80% phần train ngoài làm context:
    # xấp xỉ 56% dyad context,14% nhãn train,15% val,15% test.
    # Số CẠNH không nhất thiết có đúng các tỷ lệ này vì dyad có 1 hoặc 2 chiều.
    context,positives=split_grouped(edges,n,seed)
    observed=set(map(tuple,edges.tolist())); context_set=set(map(tuple,context.tolist()))
    prepared=folder/'prepared'
    write_csv(prepared/'nodes.csv',({'node_id':i,'handle':h} for i,h in enumerate(handles)))
    save_pairs(prepared/'edges_directed.csv',edges)
    save_pairs(prepared/'context_edges.csv',context)
    for split,pairs in positives.items():save_pairs(prepared/(split+'_positive.csv'),pairs)
    write_json(folder/'leakage_audit.json',audit_context(context,positives,n,edges))
    log(f'Seed {seed}: {len(context)} context; sampling jointly matched + reverse negatives')
    # BƯỚC 2 — TẠO NHÃN ÂM.
    # Dương = cạnh quan sát đã bị ẩn; âm thường = dyad chưa quan sát cả hai chiều.
    # Mỗi dương có một âm absent-dyad; thêm mọi âm đảo chiều hợp lệ ngoài tỷ lệ 1:1.
    # joint_matched giữ cùng source và ghép gần đồng thời cấu trúc/nội dung.
    # Metadata lưu từng cặp ghép/fallback; không giả định matching hoàn hảo.
    profiles,sampling=build_profiles(n,edges,context,positives,text,seed)
    write_json(folder/'negative_sampling.json',sampling)
    for profile,datasets in profiles.items():
        assert_robust_protocol(context,datasets,edges)
        for split,(pairs,y) in datasets.items():
            # Lưu cả tập đối chứng train/val random để kiểm toán việc lấy mẫu,
            # nhưng tuyệt đối không fit thêm model trên các tập đối chứng này.
            save_pairs(folder/'sampling_pairs'/profile/(split+'.csv'),pairs,y)
    # BƯỚC 3 — CHỌN CỐ ĐỊNH PROTOCOL TRAIN/VALIDATION.
    # Chỉ joint_matched + reverse được dùng học/chọn mô hình.
    # Random train/val được lưu để audit việc lấy mẫu nhưng không dùng fit.
    selected=profiles['joint_matched']
    for split in ('train','validation'):
        save_pairs(folder/(split+'_pairs.csv'),*selected[split])
    log(f'Seed {seed}: learning directed walk from context only')
    # BƯỚC 4 — HỌC BIỂU DIỄN GRAPH CHỈ TỪ CONTEXT.
    # source và target là hai bảng vai trò (n_nodes,32), không dùng full edges.
    # Cặp u->v nhận product(source[u],target[v])32 và absdiff32, tổng 64 chiều.
    source,target,walk_meta,walk_state=train_directed_walk(context,n,seed,jobs=args.jobs,
        epochs=5,walks_per_node=10)
    np.save(folder/'source_vectors.npy',source);np.save(folder/'target_vectors.npy',target)
    torch.save(walk_state,folder/'directed_walk.pt')
    # BƯỚC 5 — TẠO ĐẶC TRƯNG.
    # Fusion = cấu trúc7 || graph-pair64 || text-pair3 = 74 chiều.
    # Hai cờ text là hằng 1/0 do cohort này mọi người đều có văn bản hợp lệ.
    # GNN dùng input node386 riêng, không dùng ma trận 74 chiều của RF.
    extractor=Features(n,context,source,target,text)
    x=np.hstack([text,np.log1p(extractor.dout)[:,None],np.log1p(extractor.din)[:,None]]).astype(np.float32)
    features={s:extractor.transform(selected[s][0]) for s in ('train','validation')}
    labels={s:selected[s][1] for s in ('train','validation')}
    log(f'Seed {seed}: fit classifiers ONCE on joint_matched + reverse')
    # BƯỚC 6 — HỌC BASELINE/FUSION VÀ CHỌN SIÊU THAM SỐ.
    # LR thử C=.1,1,10; RF thử min_samples_leaf=2,8 (160 cây, depth16).
    # Scaler LR fit trên TRAIN; AP VALIDATION quyết định cấu hình tốt nhất.
    learned,tuning=train_classifiers(features,labels,seed,args.jobs)
    write_csv(folder/'tuning.csv',tuning)
    log(f'Seed {seed}: select directed GNN on validation only')
    # GNN học BCE bằng nhãn train; thử hidden32/64, chọn epoch/cấu hình bằng val AP.
    # Hàm chỉ nhận CẶP test, không nhận nhãn test; dự đoán sau khi đã chọn checkpoint.
    gnn=fit_predict_gnn(x,context,*selected['train'],*selected['validation'],selected['test'][0],
        seed=seed,jobs=args.jobs,max_epochs=args.gnn_epochs,patience=15,hidden_grid=(32,64))
    torch.save(gnn['checkpoint'],folder/'gnn_checkpoint.pt')
    write_json(folder/'gnn_metadata.json',gnn['metadata'])
    val_scores=predict(features['validation'],selected['validation'][0],learned,seed,context_set)
    val_scores['Directed_GraphSAGE']=gnn['validation']
    # BƯỚC 7 — CHỐT NGƯỠNG BẰNG VALIDATION, rồi lưu models + ngưỡng.
    # AP/AUC dùng toàn bộ thứ hạng điểm, không cần ngưỡng; F1/TP/FP mới cần ngưỡng.
    # Ngưỡng tối đa F1 có thể dự đoán rất nhiều dương: phải đọc thêm FPR/specificity.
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
    binary=[]; orientation_rows=[]; diff=[]; subgroups=[]
    # BƯỚC 8 — ĐÁNH GIÁ MODEL ĐÃ ĐÓNG BĂNG trên hai tập test.
    # Giữ cùng dương/âm đảo chiều; thay bộ âm absent-dyad, cùng số lớp giữa profile.
    # Không retrain, retune hay chọn ngưỡng riêng theo test profile.
    for profile in ('random','joint_matched'):
        log(f'Seed {seed}: frozen evaluation / {profile}')
        pf=folder/profile; pf.mkdir(); pairs,y=profiles[profile]['test']
        save_pairs(pf/'test_pairs.csv',pairs,y)
        scores=score_all(extractor,pairs,learned,seed,context_set,gnn['checkpoint'],x,context)
        if profile=='joint_matched':
            np.testing.assert_allclose(scores['Directed_GraphSAGE'],gnn['test'],rtol=0,atol=1e-7)
        save_predictions(pf/'test_predictions.csv',pairs,y,scores)
        rows=[{'seed':seed,'profile':profile,'model':m,'split':'test',
               **metric(y,s,thresholds[m])} for m,s in scores.items()]
        write_csv(pf/'metrics.csv',rows);binary.extend(rows)
        dr=[{'seed':seed,'profile':profile,**r} for r in difficulty(extractor,pairs,y,observed)]
        write_csv(pf/'difficulty.csv',dr);diff.extend(dr)
        op,om=orientation(pairs,y,scores,observed)
        om=[{'seed':seed,'profile':profile,**r} for r in om]
        write_csv(pf/'orientation_predictions.csv',op)
        write_csv(pf/'orientation_metrics.csv',om);orientation_rows.extend(om)
        cn=extractor.transform(pairs)['structure'][:,0]
        # Phân tích phân nhóm này chia CẢ cặp dương lẫn âm theo CN từ context.
        # Phân tích theo riêng độ khó DƯƠNG và âm ghép đúng cặp được làm sâu hơn
        # ở summarize_results.py --stage positive, gồm balanced1:1 và augmented reverse.
        for name,mask in [('TwoHop_zero',cn==0),('TwoHop_positive',cn>0)]:
            if len(np.unique(y[mask]))!=2:continue
            for m,s in scores.items():
                subgroups.append({'seed':seed,'profile':profile,'subgroup':name,'model':m,
                                  **metric(y[mask],s[mask],thresholds[m])})
        if profile=='joint_matched':
            features['test']=extractor.transform(pairs)
            shuffles=run_shuffle(folder,features,labels,pairs,y,scores,seed,args.jobs,args.shuffle_repeats)
    write_csv(folder/'subgroups.csv',subgroups)
    # BƯỚC 9 — XẾP HẠNG THEO NGƯỜI DÙNG.
    # Chỉ source có test dương; mục tiêu 10 hoặc 100 âm trên mỗi dương/query.
    # Đặc biệt chặn cả dyad của mẫu ÂM train/val, không chỉ cạnh dương đã quan sát.
    # Nếu thiếu đích hợp lệ, dùng số có thật và lưu shortfall, không nhân bản âm.
    ranking_candidates,rank_meta=build_ranking_candidates(n,edges,context,positives,seed,
        forbidden_pairs=np.vstack([selected['train'][0],selected['validation'][0]]))
    write_json(folder/'ranking_sampling.json',rank_meta)
    rankings=[]; paired=[]
    for profile,item in ranking_candidates.items():
        log(f'Seed {seed}: frozen ranking / {profile}: {len(item["pairs"]):,} pairs')
        pf=folder/profile;pf.mkdir()
        scores=score_all(extractor,item['pairs'],learned,seed,context_set,gnn['checkpoint'],x,context)
        models=list(scores)
        np.savez_compressed(pf/'predictions.npz',**item,model_names=np.asarray(models),
                            scores=np.column_stack([scores[m] for m in models]))
        qrows=[]; metrics=[]; query_by_model={}
        for m,s in scores.items():
            per_query,aggregate=evaluate_ranking(item['labels'],s,item['query_ids'])
            query_by_model[m]=per_query
            qrows.extend({'seed':seed,'profile':profile,'model':m,**r} for r in per_query)
            metrics.append({'seed':seed,'profile':profile,'model':m,**aggregate})
        write_csv(pf/'query_metrics.csv',qrows)
        write_csv(pf/'metrics.csv',metrics);rankings.extend(metrics)
        # bootstrap theo QUERY (không coi hàng nghìn cặp cạnh là độc lập).
        # Mỗi seed có CI riêng, không gộp cùng tài khoản ở nhiều seed thành IID.
        # BƯỚC 10 — CI THĂM DÒ BẰNG BOOTSTRAP GHÉP CẶP QUERY.
        # Lấy lại tài khoản nguồn, so delta Fusion-baseline trên cùng query.
        # 1.000 lần/seed; chưa hiệu chỉnh nhiều phép thử/phụ thuộc toàn đồ thị.
        for reference in ('Structural_RF','Structure_Text_RF','Directed_GraphSAGE'):
            for key in ('mrr','recall_at_10'):
                a=np.array([r[key] for r in query_by_model['Fusion_RF']])
                b=np.array([r[key] for r in query_by_model[reference]])
                delta=a-b;rng=np.random.default_rng(np.random.SeedSequence([seed,721]))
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


# Gộp kết quả theo profile/model: mean và sample std (ddof=1) qua các seed.
# Độ lệch chuẩn ba seed không phải khoảng tin cậy95% hay độ bất định mọi nguồn.
# [GK-CU BEGIN root-03]
# Nguon GK: summarize_results.py:31-42; luu nguyen van, KHONG thuc thi.
# [GIU-NGUYEN Y NGHIA] GK da co mean/std; ban moi tong hop theo profile/model/nhom va kiem tra du seed.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# | def aggregate(table, group):
# |     """Tính mean và độ lệch chuẩn mẫu của từng mô hình/ablation qua các seed."""
# |     rows = []
# |     for name, values in table.groupby(group, sort=False):
# |         row = {group: name, 'n_seeds': int(values.seed.nunique())}
# |         for metric in METRICS:
# |             row[metric + '_mean'] = float(values[metric].mean())
# |             # ddof=1 là độ lệch chuẩn mẫu, thể hiện biến động giữa các lần chia dữ liệu.
# |             # Một seed chưa đo được biến động; giá trị 0 ở đây chỉ là quy ước xuất bảng.
# |             row[metric + '_std'] = float(values[metric].std(ddof=1)) if len(values) > 1 else 0.0
# |         rows.append(row)
# |     return pd.DataFrame(rows)
# [GK-CU END root-03]
# [CAU-TRUC CT11] [CONG-THUC U07]
# mean(x)=sum_s x_s/S; sd_sample=sqrt(sum_s(x_s-mean)^2/(S-1)).
# S la so seed thuc su co trong NHOM, verifier bat buoc khop coverage da khai bao.
# Mot seed: std0 la quy uoc luu bang, khong phai uoc luong do bat dinh.
# Khong nham std mau cua3seed voi confidence interval95%.
def summarize_rows(records,keys,metrics):
    groups=defaultdict(list)
    for r in records:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for values,rows in groups.items():
        entry=dict(zip(keys,values));entry['n_seeds']=len(rows)
        for k in metrics:
            a=np.array([r[k] for r in rows],float)
            entry[k+'_mean']=float(a.mean());entry[k+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
        out.append(entry)
    return out


# ĐIỂM BẮT ĐẦU ĐỌC: kiểm tra tham số -> đọc nguồn -> kiểm tra SBERT ->
# chạy từng seed -> gộp bảng -> đối chiếu hash nguồn -> đánh dấu completed.
def train_main(argv=None):
    global LOG_PATH
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--edges',type=Path,required=True);p.add_argument('--users-text',type=Path,required=True)
    p.add_argument('--text-assets', '--midterm-dir', dest='midterm_dir',type=Path,required=True);p.add_argument('--out','--out-dir',dest='out',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--gnn-epochs',type=int,default=100);p.add_argument('--shuffle-repeats',type=int,default=5)
    args=p.parse_args(argv)
    try:args=validate_training_args(args)
    except ValueError as error:p.error(str(error))
    # Kiểm tra cả dữ liệu và SBERT TRƯỚC khi tạo output. Nếu đầu vào sai,
    # người chạy sửa đường dẫn rồi chạy lại được, không gặp folder dở dang.
    LOG_PATH=None
    # Lưu hash/nội dung/kích thước trước chạy để phát hiện dữ liệu nguồn bị đổi.
    sources=[fingerprint(v) for v in (args.edges,args.users_text)]
    log('Reading original CSVs, preserving directed edges and cohort')
    handles,edges,texts,stats=load_graph(args.edges,args.users_text)
    # Tái dùng encoder văn bản độc lập nhãn cạnh sau kiểm tra hash/mapping/text.
    # Không huấn luyện SBERT mới trong script này; xác minh timestamp còn thiếu.
    text,provenance=load_frozen_text(args.midterm_dir,handles,texts,sources[1]['sha256'])
    args.out.mkdir(parents=True,exist_ok=True);LOG_PATH=args.out/'run.log'
    log('Preflight passed: original sources and frozen text verified')
    write_json(args.out/'graph_stats.json',stats)
    np.save(args.out/'frozen_text_vectors.npy',text)
    write_json(args.out/'text_provenance.json',provenance)
    write_json(args.out/'source_fingerprints.json',sources)
    aggregated=[[] for _ in range(6)]
    for seed in args.seeds:
        values=run_seed(args,handles,edges,text,seed)
        for dest,rows in zip(aggregated,values):dest.extend(rows)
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
    # Chỉ đánh dấu hoàn tất nếu các file nguồn còn nguyên như trước khi chạy.
    # completed là hoàn tất thực nghiệm; kiểm tra độc lập có file success riêng.
    after=[fingerprint(v) for v in (args.edges,args.users_text)]
    if sources!=after:raise RuntimeError('Original input changed during run')
    write_json(args.out/'run_status.json',{'completed':True,'seeds':args.seeds,'version':VERSION,
        'sources_unchanged':True,'evaluation_models_fixed_across_profiles':True,
        'one_selection_round_per_model_seed':True,'shuffle_repeats':args.shuffle_repeats,
        'temporal_text_audit_resolved':False,'environment':{'python':platform.python_version(),
        **{k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-learn','torch')}}})
    log(f'Completed: {args.out}')


if __name__=='__main__':
    train_main()


# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: run_pipeline.py
# SHA256 nguồn: c6b556540b12088a3bd5389d2a4bd86b23274fe765075292294ae8a58ce4dc58
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# #!/usr/bin/env python3
# """Thực nghiệm dự đoán liên kết Bluesky cho MỘT seed.
# 
# Bước 1: Dựng đồ thị và chia tập trên đúng 4.506 tài khoản.
# Bước 2: Tạo đặc trưng cấu trúc, văn bản Sentence-BERT và biểu diễn đồ thị Node2Vec.
# Bước 3: Huấn luyện, đánh giá, ablation và phân tích lỗi.
# """
# from __future__ import annotations
# 
# import argparse
# import os
# import csv
# import hashlib
# import importlib.metadata
# import json
# import platform
# import time
# from collections import Counter, defaultdict
# from datetime import datetime, timezone
# from pathlib import Path
# 
# import joblib
# import numpy as np
# import pandas as pd
# from scipy import sparse
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
#                              f1_score, precision_recall_curve, precision_score,
#                              recall_score, roc_auc_score)
# from sklearn.pipeline import make_pipeline
# from sklearn.preprocessing import StandardScaler, normalize
# import torch
# from threadpoolctl import threadpool_limits
# # [THAY ĐỔI 01] Gọi module embedding đã sửa; chi tiết p/q, seed và SBERT chia đoạn
# # được đánh dấu trong embedding_models.py. Kết quả báo cáo dùng phiên bản này.
# from embedding_models import (PIPELINE_VERSION, NODE2VEC_CONFIG, SBERT_MODEL, SBERT_REVISION,
#                               CHUNK_TOKENS, train_node2vec, build_sbert_embeddings)
# 
# # Tên cột giữ bằng tiếng Anh để khớp CSV, schema và mô hình đã lưu.
# STRUCTURE_NAMES = ['common_neighbors', 'jaccard', 'adamic_adar',
#                    'preferential_attachment', 'resource_allocation',
#                    'degree_min', 'degree_max']
# TEXT_NAMES = ['sbert_cosine', 'both_have_text', 'one_has_text']
# HERE = Path(__file__).resolve().parent
# 
# EXPECTED_NODES = 4506
# GRAPH_DIM = 32
# MAX_USER_CHARS = 10000
# RANKING_USERS = 500
# RANKING_NEGATIVES = 100
# 
# 
# def log(message):
#     """In tiến độ kèm giờ; flush giúp nhìn thấy ngay khi chương trình đang chạy."""
#     print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)
# 
# 
# def canonical(a, b):
#     """Đưa cạnh vô hướng về thứ tự nhỏ-trước để (A,B) và (B,A) chỉ tính một lần."""
#     return (a, b) if a < b else (b, a)
# 
# 
# def normalize_handle(value):
#     """Chuẩn hóa tên tài khoản trước khi nối hai bảng dữ liệu."""
#     return str(value).strip().lower()
# 
# 
# def write_json(path, value):
#     """Lưu cấu hình/thống kê; không cho ghi NaN để tránh một JSON kết quả không hợp lệ."""
#     path.parent.mkdir(parents=True, exist_ok=True)
#     path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
# 
# 
# def write_csv(path, rows, fields=None):
#     """Lưu bảng có tiêu đề; UTF-8 BOM giúp Excel nhận đúng dấu tiếng Việt."""
#     rows = list(rows)
#     path.parent.mkdir(parents=True, exist_ok=True)
#     if fields is None:
#         fields = list(rows[0]) if rows else []
#     with path.open('w', encoding='utf-8-sig', newline='') as stream:
#         writer = csv.DictWriter(stream, fieldnames=fields)
#         writer.writeheader()
#         writer.writerows(rows)
# 
# 
# def fingerprint(path):
#     """Đọc từng khối để lấy SHA-256, dung lượng và mốc sửa của file nguồn."""
#     digest = hashlib.sha256()
#     with path.open('rb') as stream:
#         for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
#             digest.update(block)
#     stat = path.stat()
#     return {'path': str(path.resolve()), 'bytes': stat.st_size,
#             'modified_ns': stat.st_mtime_ns, 'sha256': digest.hexdigest()}
# 
# 
# # BƯỚC 1 — DỰNG ĐỒ THỊ VÀ CHIA TẬP
# def read_user_scope(path):
#     """Lấy tập tài khoản cố định từ bảng nhóm, từ chối handle trùng hoặc văn bản rỗng."""
#     table = pd.read_csv(path, dtype=str, keep_default_na=False)
#     if not {'handle', 'combined_text'} <= set(table.columns):
#         raise ValueError('User scope needs handle and combined_text columns')
#     handles = table['handle'].str.strip().str.lower()
#     if handles.eq('').any() or handles.duplicated().any():
#         raise ValueError('User scope has empty or duplicated handles')
#     if table['combined_text'].str.strip().eq('').any():
#         raise ValueError('The fixed text cohort contains empty documents')
#     return set(handles)
# 
# 
# def prepare_graph(path, folder, selected_handles):
#     """Tạo đồ thị trên đúng tập tài khoản đã chọn, trả về node, cạnh và thống kê."""
#     authors, all_nodes = set(), set()
#     capture_min = capture_max = None
#     counts = Counter()
#     handles = sorted(selected_handles)
#     ids = {handle: i for i, handle in enumerate(handles)}
#     edges = set()
#     columns = ['FechaHora', 'handle', 'handleSeguidor']
# 
#     for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, chunksize=200000):
#         chunk['handle'] = chunk['handle'].str.strip().str.lower()
#         chunk['handleSeguidor'] = chunk['handleSeguidor'].str.strip().str.lower()
#         authors.update(chunk.loc[chunk['handle'].ne(''), 'handle'])
#         all_nodes.update(chunk.loc[chunk['handle'].ne(''), 'handle'])
#         all_nodes.update(chunk.loc[chunk['handleSeguidor'].ne(''), 'handleSeguidor'])
#         counts['source_rows'] += len(chunk)
#         valid_times = chunk.loc[chunk['FechaHora'].ne(''), 'FechaHora']
#         if len(valid_times):
#             lo, hi = valid_times.min(), valid_times.max()
#             capture_min = min(capture_min, lo) if capture_min else lo
#             capture_max = max(capture_max, hi) if capture_max else hi
# 
#         for a, b in chunk[['handle', 'handleSeguidor']].itertuples(index=False, name=None):
#             if not a or not b:
#                 counts['missing_endpoint_rows'] += 1
#             elif a == b:
#                 counts['self_loop_rows'] += 1
#                 if a in ids:
#                     counts['selected_self_loop_rows'] += 1
#             elif a not in ids or b not in ids:
#                 counts['outside_scope_rows'] += 1
#             else:
#                 counts['in_scope_rows_before_dedup'] += 1
#                 edges.add(canonical(ids[a], ids[b]))
# 
#     counts['source_unique_nodes'] = len(all_nodes)
#     counts['source_unique_authors'] = len(authors)
#     del all_nodes
#     unknown = selected_handles - authors
#     if unknown:
#         raise ValueError(f'{len(unknown)} cohort handles are not source authors: {sorted(unknown)[:5]}')
#     n = len(handles)
#     if n < 4 or len(edges) < 30:
#         raise ValueError('Too few observed accounts/edges for a 70/15/15 experiment')
#     counts['nodes'] = n
#     counts['undirected_edges'] = len(edges)
#     counts['duplicate_or_reverse_rows_removed'] = counts['in_scope_rows_before_dedup'] - len(edges)
# 
#     endpoint_counts = Counter(node for pair in edges for node in pair)
#     counts['isolated_nodes_in_full_graph'] = sum(i not in endpoint_counts for i in range(n))
#     pairs_array = np.asarray(sorted(edges), dtype=np.int32)
#     r = np.concatenate([pairs_array[:, 0], pairs_array[:, 1]])
#     c = np.concatenate([pairs_array[:, 1], pairs_array[:, 0]])
#     full_adj = sparse.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n, n))
#     component_count, component_ids = sparse.csgraph.connected_components(full_adj, directed=False)
#     stats = dict(counts)
#     stats.update(scope='fixed accounts from the supplied user-text table', connected_components=int(component_count),
#                  largest_component_nodes=int(np.bincount(component_ids).max()),
#                  graph_type='undirected OR projection (either follow direction is enough)',
#                  density=2 * len(edges) / (n * (n - 1)), capture_min=capture_min,
#                  capture_max=capture_max, capture_is_edge_creation_time=False)
#     write_csv(folder / 'nodes.csv', [{'node_id': i, 'handle': h} for i, h in enumerate(handles)])
#     write_csv(folder / 'edges_clean.csv', [{'u': a, 'v': b} for a, b in sorted(edges)])
#     return handles, edges, stats
# 
# 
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
# 
# 
# def split_edges(edges, n, seed, message_fraction=0.8):
#     """Chia cạnh dương 70/15/15; tách train thành ngữ cảnh và nhãn classifier."""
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
#     negative_count = sum(len(positives[key]) for key in ('train', 'validation', 'test'))
#     negatives = sample_negatives(n, negative_count, edges, rng)
#     negatives = np.array(negatives, dtype=np.int32)[rng.permutation(negative_count)]
#     datasets, start = {}, 0
#     for key in ('train', 'validation', 'test'):
#         pos = positives[key]
#         neg = negatives[start:start + len(pos)]
#         start += len(pos)
#         pairs = np.concatenate([pos, neg])
#         labels = np.concatenate([np.ones(len(pos), dtype=np.int8), np.zeros(len(neg), dtype=np.int8)])
#         permutation = rng.permutation(len(pairs))
#         datasets[key] = (pairs[permutation], labels[permutation])
#     return positives['message'], datasets
# 
# 
# def assert_protocol(message, datasets, edges):
#     """Dừng ngay nếu các tập bị trùng, mẫu âm sai hoặc cạnh mục tiêu lọt vào ngữ cảnh."""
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
#         positive_seen |= pos
#         negative_seen |= neg
#     if message_set | positive_seen != edges:
#         raise AssertionError('Some observed edges were lost during splitting')
#     return {'all_splits_disjoint': True, 'negatives_exclude_all_observed_edges': True,
#             'all_scored_positive_edges_absent_from_message_graph': True,
#             'message_and_supervision_partition_all_observed_edges': True}
# 
# 
# # BƯỚC 2 — TẠO VÀ GHÉP BA NHÓM ĐẶC TRƯNG
# def prepare_text(handles, users_path, folder, max_chars=MAX_USER_CHARS):
#     """Căn combined_text đã sạch theo node; giữ nguyên chữ và xuống dòng của nhóm."""
#     selected = set(handles)
#     docs = {h: '' for h in handles}
#     csv.field_size_limit(10_000_000)
#     with users_path.open(encoding='utf-8-sig', newline='') as stream:
#         reader = csv.DictReader(stream)
#         if not {'handle', 'combined_text'} <= set(reader.fieldnames or []):
#             raise ValueError('users-text must contain handle and combined_text')
#         seen = set()
#         for row in reader:
#             handle = normalize_handle(row['handle'])
#             if handle in selected:
#                 if handle in seen:
#                     raise ValueError(f'Duplicate user-text handle: {handle}')
#                 seen.add(handle)
#                 docs[handle] = row['combined_text'][:max_chars]
#     texts = [docs[h] for h in handles]
#     present = np.array([bool(text.strip()) for text in texts], dtype=bool)
#     lengths = np.array([len(text.strip()) for text in texts])
#     stats = {'date_window_verified': False,
#              'users_with_text': int(present.sum()), 'users_without_text': int((~present).sum()),
#              'text_length_min': int(lengths.min()), 'text_length_median': float(np.median(lengths)),
#              'text_length_max': int(lengths.max()), 'users_below_50_characters': int((lengths < 50).sum()),
#              'mode': 'existing user documents; original post dates cannot be checked',
#              'max_posts_per_user': None, 'max_characters_per_user': max_chars,
#              'images_and_alt_text_used': False}
#     write_csv(folder / 'users_text.csv', [{'node_id': i, 'handle': h, 'has_text': int(present[i]),
#                                            'combined_text': texts[i]} for i, h in enumerate(handles)])
#     return texts, present, stats
# 
# 
# class Features:
#     """Tạo ba nhóm đặc trưng: Structural + Node2Vec (PyTorch) + Sentence-BERT."""
# 
#     def __init__(self, n, message_edges, texts, present, seed, dimensions=32):
#         self.n = n
#         self.present = present
#         self.neighbors = [set() for _ in range(n)]
#         for a, b in message_edges:
#             self.neighbors[int(a)].add(int(b))
#             self.neighbors[int(b)].add(int(a))
#         self.degree = np.array([len(items) for items in self.neighbors], dtype=np.float32)
# 
#         self.inverse_log = np.zeros(n, dtype=np.float64)
#         mask = self.degree > 1
#         self.inverse_log[mask] = 1 / np.log(self.degree[mask])
#         self.inverse_degree = np.zeros(n, dtype=np.float64)
#         mask = self.degree > 0
#         self.inverse_degree[mask] = 1 / self.degree[mask]
# 
#         row = np.concatenate([message_edges[:, 0], message_edges[:, 1]])
#         col = np.concatenate([message_edges[:, 1], message_edges[:, 0]])
#         self.adjacency = sparse.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(n, n))
# 
#         # [THAY ĐỔI 01] Thay lớp học embedding cũ bằng hàm trong module mới.
#         # Node2Vec chỉ thấy message_edges; SBERT chỉ thấy văn bản, không thấy nhãn cạnh.
#         self.embedding, self.graph_metadata, self.graph_state = train_node2vec(
#             self.neighbors, dimensions, seed, log)
#         cache_dir = os.environ.get('BLUESKY_CACHE_DIR', str(HERE.parent / 'models_cache'))
#         self.sbert_embedding, self.text_metadata = build_sbert_embeddings(texts, cache_dir, log)
# 
#     def transform(self, pairs):
#         """Đổi danh sách cặp node thành các ma trận đặc trưng cùng thứ tự hàng."""
#         structure = np.zeros((len(pairs), len(STRUCTURE_NAMES)), dtype=np.float32)
#         for i, (a, b) in enumerate(pairs):
#             a, b = int(a), int(b)
#             common = self.neighbors[a] & self.neighbors[b]
#             cn = len(common)
#             da, db = float(self.degree[a]), float(self.degree[b])
#             denominator = da + db - cn
#             structure[i] = [cn, cn / denominator if denominator else 0,
#                             sum(self.inverse_log[c] for c in common), da * db,
#                             sum(self.inverse_degree[c] for c in common), min(da, db), max(da, db)]
# 
#         a, b = pairs[:, 0], pairs[:, 1]
#         # Node2Vec latent: Tích Hadamard + Trị tuyệt đối hiệu (64 chiều)
#         product = self.embedding[a] * self.embedding[b]
#         difference = np.abs(self.embedding[a] - self.embedding[b])
#         latent = np.concatenate([product, difference], axis=1)
# 
#         # Sentence-BERT Cosine Similarity
#         cosine = (self.sbert_embedding[a] * self.sbert_embedding[b]).sum(axis=1).astype(np.float32)
#         both = self.present[a] & self.present[b]
#         one = self.present[a] ^ self.present[b]
#         text = np.column_stack([cosine, both, one]).astype(np.float32)
# 
#         return {'structure': structure, 'embedding': latent, 'text': text,
#                 'structure_text': np.concatenate([structure, text], axis=1),
#                 'structure_embedding': np.concatenate([structure, latent], axis=1),
#                 'embedding_text': np.concatenate([latent, text], axis=1),
#                 'fusion': np.concatenate([structure, latent, text], axis=1)}
# 
# 
# # BƯỚC 3 — HUẤN LUYỆN, ĐÁNH GIÁ, ABLATION VÀ PHÂN TÍCH LỖI
# def best_threshold(labels, scores):
#     """Tìm ngưỡng có F1 cao nhất trên VALIDATION, sau đó giữ nguyên cho test."""
#     precision, recall, thresholds = precision_recall_curve(labels, scores)
#     f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
#     return float(thresholds[int(np.argmax(f1))])
# 
# 
# def evaluate(labels, scores, threshold):
#     """Tính chỉ số xếp hạng và phân loại tại ngưỡng đã chọn, kèm ma trận nhầm lẫn."""
#     precision, recall, _ = precision_recall_curve(labels, scores)
#     prediction = scores >= threshold
#     tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
#     return {'n_pairs': len(labels), 'n_positive': int(labels.sum()),
#             'n_negative': int(len(labels) - labels.sum()),
#             'roc_auc': float(roc_auc_score(labels, scores)),
#             'average_precision': float(average_precision_score(labels, scores)),
#             'pr_auc_trapezoid': float(auc(recall, precision)),
#             'f1': float(f1_score(labels, prediction, zero_division=0)),
#             'precision': float(precision_score(labels, prediction, zero_division=0)),
#             'recall': float(recall_score(labels, prediction, zero_division=0)),
#             'threshold_from_validation': threshold,
#             'true_positive': int(tp), 'false_positive': int(fp),
#             'true_negative': int(tn), 'false_negative': int(fn)}
# 
# 
# def train_and_validate(features, labels, seed, jobs, has_text):
#     # [THAY ĐỔI 08 | tên đầu ra] Đổi các nhãn SVD còn sót thành Node2Vec cho đúng
#     # thuật toán trong ZIP gốc và bản sửa; đổi tên nhãn không phải thêm mô hình SVD.
#     """Fit các LR/RF trên train; chọn siêu tham số bằng AP của validation."""
#     learned, tuning_rows = {}, []
#     train_x, valid_x = features['train'], features['validation']
#     train_y, valid_y = labels['train'], labels['validation']
#     specs = [('Structural_LR', 'structure', 'lr'), ('Structural_RF', 'structure', 'rf'),
#              ('Node2Vec_LR', 'embedding', 'lr'), ('Structure_Node2Vec_RF', 'structure_embedding', 'rf')]
#     if has_text:
#         specs += [('Structure_Text_RF', 'structure_text', 'rf'),
#                   ('Node2Vec_Text_RF', 'embedding_text', 'rf'), ('Fusion_RF', 'fusion', 'rf')]
# 
#     for model_name, group, kind in specs:
#         log(f'Training {model_name}; select settings using validation AP only')
#         start = time.perf_counter()
#         candidates = []
#         for setting in ([0.1, 1.0, 10.0] if kind == 'lr' else [2, 8]):
#             if kind == 'lr':
#                 model = make_pipeline(StandardScaler(), LogisticRegression(C=setting, max_iter=1500, random_state=seed))
#                 parameters = {'C': setting}
#             else:
#                 model = RandomForestClassifier(n_estimators=160, max_depth=16, min_samples_leaf=setting,
#                                                max_features='sqrt', random_state=seed, n_jobs=jobs)
#                 parameters = {'min_samples_leaf': setting, 'n_estimators': 160, 'max_depth': 16}
#             model.fit(train_x[group], train_y)
#             score = model.predict_proba(valid_x[group])[:, 1]
#             ap = float(average_precision_score(valid_y, score))
#             tuning_rows.append({'model': model_name, 'parameters': json.dumps(parameters),
#                                 'validation_average_precision': ap})
#             candidates.append((ap, model, parameters))
#         _, model, parameters = max(candidates, key=lambda item: item[0])
#         learned[model_name] = {'model': model, 'group': group, 'parameters': parameters,
#                                'training_tuning_seconds': time.perf_counter() - start}
#     return learned, tuning_rows
# 
# 
# def predict_all(features, pairs, learned, has_text, seed):
#     """Trả điểm của mọi baseline cho cùng danh sách cặp để so sánh công bằng."""
#     a, b = pairs[:, 0].astype(np.uint64), pairs[:, 1].astype(np.uint64)
#     code = (a * np.uint64(0x9E3779B185EBCA87)) ^ (b * np.uint64(0xC2B2AE3D27D4EB4F)) ^ np.uint64(seed)
#     code ^= code >> np.uint64(33)
#     code *= np.uint64(0xFF51AFD7ED558CCD)
#     code ^= code >> np.uint64(33)
#     predictions = {'Random': (code >> np.uint64(11)).astype(np.float64) / 2 ** 53}
#     for i, name in enumerate(
#             ['Common_Neighbors', 'Jaccard', 'Adamic_Adar', 'Preferential_Attachment', 'Resource_Allocation']):
#         predictions[name] = features['structure'][:, i]
#     if has_text:
#         predictions['Text_SBERT'] = features['text'][:, 0]
#     for name, fitted in learned.items():
#         predictions[name] = fitted['model'].predict_proba(features[fitted['group']])[:, 1]
#     return predictions
# 
# 
# def ranking_candidates(n, test_pairs, test_labels, all_edges, forbidden_negatives, seed,
#                        max_users=500, negatives_per_user=100):
#     """Tạo danh sách gợi ý thử nghiệm: láng giềng test và tối đa 100 nonedges/user."""
#     targets = defaultdict(set)
#     for a, b in test_pairs[test_labels == 1]:
#         targets[int(a)].add(int(b))
#         targets[int(b)].add(int(a))
#     rng = np.random.default_rng(seed + 400)
#     users = sorted(targets)
#     if len(users) > max_users:
#         users = sorted(map(int, rng.choice(users, size=max_users, replace=False)))
#     groups, all_pairs = [], set()
#     for user in users:
#         negative_targets = set()
#         allowed_count = sum(1 for v in range(n) if user != v and canonical(user, v) not in all_edges
#                             and canonical(user, v) not in forbidden_negatives)
#         count = min(negatives_per_user, allowed_count)
#         while len(negative_targets) < count:
#             candidate = int(rng.integers(n))
#             pair = canonical(user, candidate)
#             if candidate != user and pair not in all_edges and pair not in forbidden_negatives:
#                 negative_targets.add(candidate)
#         rows = [(canonical(user, v), 1) for v in sorted(targets[user])]
#         rows += [(canonical(user, v), 0) for v in sorted(negative_targets)]
#         order = rng.permutation(len(rows))
#         rows = [rows[i] for i in order]
#         groups.append((user, rows))
#         all_pairs.update(pair for pair, _ in rows)
#     return groups, np.array(sorted(all_pairs), dtype=np.int32)
# 
# 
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
#                 per_user.append({'model': name, 'user_id': user, 'k': k,
#                                  'candidate_count': len(candidates), 'positive_count': int(labels.sum()),
#                                  'precision_at_k': precision, 'recall_at_k': recall})
#         rows.append({'model': name, 'n_query_users': len(groups),
#                      **{key: float(np.mean(values)) for key, values in accum.items()}})
#     return rows, per_user
# 
# 
# def main(argv=None):
#     """Điều phối một seed từ đầu vào đến các file kết quả."""
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('--edges', required=True, type=Path, help='Original CSV: FechaHora,handle,handleSeguidor')
#     parser.add_argument('--users-text', required=True, type=Path,
#                         help='CSV with handle,combined_text; exactly 4506 accounts')
#     parser.add_argument('--out-dir', type=Path, default=HERE / 'results')
#     parser.add_argument('--seed', type=int, default=42)
#     parser.add_argument('--jobs', type=int, default=4)
#     args = parser.parse_args(argv)
# 
#     for path in (args.edges, args.users_text):
#         if not path.is_file():
#             parser.error(f'Input file does not exist: {path}')
#     if args.jobs < 1 or args.seed < 0:
#         parser.error('Jobs and seed must be valid positive/nonnegative values')
# 
#     # [THAY ĐỔI 04] Cố định seed PyTorch và chế độ CPU xác định cho lần chạy này.
#     torch.set_num_threads(args.jobs)
#     torch.manual_seed(args.seed)
#     torch.use_deterministic_algorithms(True)
#     folder = args.out_dir.resolve()
#     inputs = [args.edges.resolve(), args.users_text.resolve()]
#     if any(path == folder or path.is_relative_to(folder) for path in inputs):
#         parser.error('Output directory must be separate from source data')
#     folder.mkdir(parents=True, exist_ok=True)
#     if (folder / 'split_manifest.json').exists():
#         parser.error('This output already has a completed run. Choose a new --out-dir.')
# 
#     prepared, models_folder = folder / 'prepared', folder / 'models'
#     prepared.mkdir(exist_ok=True)
#     models_folder.mkdir(exist_ok=True)
# 
#     # BƯỚC 1: DỰNG ĐỒ THỊ VÀ CHIA TẬP
#     start = time.perf_counter()
#     source_fingerprints = [fingerprint(path) for path in inputs]
#     log('BƯỚC 1/3: Dựng đồ thị trên đúng 4.506 tài khoản')
#     selected_handles = read_user_scope(args.users_text)
#     handles, edges, stats = prepare_graph(args.edges, prepared, selected_handles)
#     if len(handles) != EXPECTED_NODES:
#         raise ValueError(f'Expected {EXPECTED_NODES} nodes but got {len(handles)}')
#     log(f'{len(handles):,} nodes; {len(edges):,} undirected edges in scope')
#     graph_done = time.perf_counter()
# 
#     message, datasets = split_edges(edges, len(handles), args.seed)
#     checks = assert_protocol(message, datasets, edges)
#     write_csv(prepared / 'message_edges.csv', [{'u': int(a), 'v': int(b)} for a, b in message])
#     for name, (pairs, labels) in datasets.items():
#         write_csv(prepared / f'{name}_pairs.csv', [{'u': int(a), 'v': int(b), 'label': int(label)}
#                                                    for (a, b), label in zip(pairs, labels)])
#         stats[f'{name}_positive'] = int(labels.sum())
#     stats['message_edges'] = len(message)
#     split_done = time.perf_counter()
# 
#     # BƯỚC 2: TẠO VÀ GHÉP ĐẶC TRƯNG
#     log('BƯỚC 2/3: Đặc trưng Cấu trúc + Node2Vec (PyTorch) + Sentence-BERT')
#     texts, present, text_stats = prepare_text(handles, args.users_text, prepared)
#     if not present.all():
#         raise ValueError('A fixed-cohort account lost its text during preparation')
#     text_done = time.perf_counter()
# 
#     with threadpool_limits(limits=args.jobs):
#         extractor = Features(len(handles), message, texts, present, args.seed, GRAPH_DIM)
#         features = {name: extractor.transform(pairs) for name, (pairs, _) in datasets.items()}
#         labels = {name: labels for name, (_, labels) in datasets.items()}
# 
#         feature_folder = folder / 'features'
#         feature_folder.mkdir(exist_ok=True)
#         for name, values in features.items():
#             np.savez_compressed(feature_folder / f'{name}_features.npz',
#                                 pairs=datasets[name][0], labels=labels[name], **values)
#         has_text = True
#         feature_done = time.perf_counter()
# 
#         # BƯỚC 3: HUẤN LUYỆN, ĐÁNH GIÁ VÀ XUẤT KẾT QUẢ
#         log('BƯỚC 3/3: Huấn luyện baseline/Fusion; chọn cấu hình bằng validation')
#         learned, tuning = train_and_validate(features, labels, args.seed, args.jobs, has_text)
#         valid_predictions = predict_all(features['validation'], datasets['validation'][0], learned, has_text, args.seed)
#         thresholds = {name: best_threshold(labels['validation'], score) for name, score in valid_predictions.items()}
#         validation = [{'model': name, 'split': 'validation', **evaluate(labels['validation'], score, thresholds[name])}
#                       for name, score in valid_predictions.items()]
#         selected = max(validation, key=lambda row: row['average_precision'])['model']
#         train_done = time.perf_counter()
# 
#         log(f'  3.2 Đánh giá test; mô hình chọn bằng validation: {selected}')
#         test_predictions = predict_all(features['test'], datasets['test'][0], learned, has_text, args.seed)
#         metrics = validation + [{'model': name, 'split': 'test', **evaluate(labels['test'], score, thresholds[name])}
#                                 for name, score in test_predictions.items()]
#         pairs, test_y = datasets['test']
#         write_csv(folder / 'predictions_test.csv', [{'u': int(a), 'v': int(b), 'handle_u': handles[a],
#                                                      'handle_v': handles[b], 'label': int(test_y[i]),
#                                                      **{name: float(score[i]) for name, score in
#                                                         test_predictions.items()}}
#                                                     for i, (a, b) in enumerate(pairs)])
# 
#         reserved_negatives = set()
#         for key in ('train', 'validation'):
#             p, y = datasets[key]
#             reserved_negatives.update(tuple(map(int, pair)) for pair in p[y == 0])
#         groups, rank_pairs = ranking_candidates(len(handles), pairs, test_y, edges, reserved_negatives,
#                                                 args.seed, RANKING_USERS, RANKING_NEGATIVES)
#         rank_features = extractor.transform(rank_pairs)
#         rank_predictions = predict_all(rank_features, rank_pairs, learned, has_text, args.seed)
#         ranking, user_ranks = evaluate_ranking(groups, rank_pairs, rank_predictions)
#         write_csv(prepared / 'ranking_candidates.csv', [{'query_user': user, 'u': a, 'v': b, 'label': label}
#                                                         for user, rows in groups for (a, b), label in rows])
# 
#         error_rows = []
#         if 'Fusion_RF' in test_predictions:
#             score = test_predictions['Fusion_RF']
#             predicted = score >= thresholds['Fusion_RF']
#             for error_type, mask in [('false_positive', (test_y == 0) & predicted),
#                                      ('false_negative', (test_y == 1) & ~predicted)]:
#                 indices = np.flatnonzero(mask)
#                 indices = indices[np.argsort(-score[indices] if error_type == 'false_positive' else score[indices])][
#                     :20]
#                 for i in indices:
#                     a, b = map(int, pairs[i])
#                     error_rows.append({'error_type': error_type, 'u': a, 'v': b,
#                                        'handle_u': handles[a], 'handle_v': handles[b], 'label': int(test_y[i]),
#                                        'fusion_score': float(score[i]), 'fusion_threshold': thresholds['Fusion_RF'],
#                                        'structural_rf_score': float(test_predictions['Structural_RF'][i]),
#                                        'common_neighbors': float(features['test']['structure'][i, 0]),
#                                        'sbert_cosine': float(features['test']['text'][i, 0]),
#                                        'text_chars_u': len(texts[a].strip()), 'text_chars_v': len(texts[b].strip())})
#         write_csv(folder / 'error_examples.csv', error_rows,
#                   fields=['error_type', 'u', 'v', 'handle_u', 'handle_v', 'label', 'fusion_score',
#                           'fusion_threshold', 'structural_rf_score', 'common_neighbors',
#                           'sbert_cosine', 'text_chars_u', 'text_chars_v'])
# 
#         subgroups = {'CN_zero': features['test']['structure'][:, 0] == 0,
#                      'CN_at_least_3': features['test']['structure'][:, 0] >= 3,
#                      'both_have_text': features['test']['text'][:, 1] == 1}
#         subgroup_rows = []
#         for group, mask in subgroups.items():
#             if len(np.unique(test_y[mask])) < 2:
#                 continue
#             for name, scores in test_predictions.items():
#                 subgroup_rows.append({'subgroup': group, 'model': name,
#                                       **evaluate(test_y[mask], scores[mask], thresholds[name])})
# 
#         latent_names = [f'node2vec_product_{i}' for i in range(extractor.embedding.shape[1])]
#         latent_names += [f'node2vec_absdiff_{i}' for i in range(extractor.embedding.shape[1])]
#         group_names = {'structure': STRUCTURE_NAMES, 'embedding': latent_names,
#                        'structure_embedding': STRUCTURE_NAMES + latent_names,
#                        'embedding_text': latent_names + TEXT_NAMES,
#                        'structure_text': STRUCTURE_NAMES + TEXT_NAMES,
#                        'fusion': STRUCTURE_NAMES + latent_names + TEXT_NAMES}
# 
#         write_json(feature_folder / 'feature_schema.json', {
#             **group_names, 'text': TEXT_NAMES,
#             'arrays': {'pairs': 'integer node IDs in nodes.csv', 'labels': '1 observed edge, 0 sampled nonedge'},
#             'scope': 'Node2Vec and SBERT upgraded features'})
# 
#         importance = []
#         for name, fitted in learned.items():
#             if hasattr(fitted['model'], 'feature_importances_'):
#                 importance += [{'model': name, 'feature': feature, 'impurity_importance': float(value)}
#                                for feature, value in
#                                zip(group_names[fitted['group']], fitted['model'].feature_importances_)]
# 
#         for name, fitted in learned.items():
#             joblib.dump(fitted, models_folder / f'{name}.joblib')
# 
#         # [THAY ĐỔI 09 | lưu thêm đầu ra] Lưu cấu hình encoder, vector SBERT,
#         # trọng số Node2Vec và metadata để đối chiếu đặc trưng đã dùng đánh giá.
#         # Bản gốc đã lưu node_embeddings.npy; các file bổ sung không đổi dự đoán.
#         joblib.dump({'sbert_model': SBERT_MODEL, 'sbert_revision': SBERT_REVISION,
#                      'chunk_tokens': CHUNK_TOKENS, 'node2vec_config': NODE2VEC_CONFIG, 'handles': handles,
#                      'thresholds': thresholds, 'selected_model': selected},
#                     models_folder / 'feature_models.joblib')
#         np.save(models_folder / 'node_embeddings.npy', extractor.embedding)
#         np.save(models_folder / 'text_embeddings.npy', extractor.sbert_embedding)
#         torch.save(extractor.graph_state, models_folder / 'node2vec_state.pt')
#         write_json(models_folder / 'embedding_metadata.json', {'graph': extractor.graph_metadata, 'text': extractor.text_metadata})
#         sparse.save_npz(models_folder / 'message_adjacency.npz', extractor.adjacency)
# 
#     write_csv(folder / 'metrics.csv', metrics)
#     write_csv(folder / 'ranking_metrics.csv', ranking)
#     write_csv(folder / 'ranking_per_user.csv', user_ranks)
#     write_csv(folder / 'subgroup_metrics.csv', subgroup_rows)
#     write_csv(folder / 'tuning.csv', tuning)
#     write_csv(folder / 'feature_importance.csv', importance)
# 
#     ablation_rows = []
#     configurations = {'Fusion_RF': ('Full', 'structure+Node2Vec+SBERT'),
#                       'Structure_Node2Vec_RF': ('No_text', 'structure+Node2Vec'),
#                       'Structure_Text_RF': ('No_graph_embedding', 'structure+SBERT'),
#                       'Node2Vec_Text_RF': ('No_structure', 'Node2Vec+SBERT')}
#     for name, (variant, groups_used) in configurations.items():
#         matches = [row for row in metrics if row['model'] == name and row['split'] == 'test']
#         if matches:
#             rank = next(row for row in ranking if row['model'] == name)
#             ablation_rows.append({'variant': variant, 'feature_groups': groups_used,
#                                   **matches[0], **{k: v for k, v in rank.items() if k != 'model'}})
#     write_csv(folder / 'ablation_metrics.csv', ablation_rows)
# 
#     stats['isolated_nodes_in_message_graph'] = int((extractor.degree == 0).sum())
#     timings = {'graph_seconds': graph_done - start,
#                'split_seconds': split_done - graph_done,
#                'text_seconds': text_done - split_done,
#                'feature_seconds': feature_done - text_done,
#                'model_selection_seconds': train_done - feature_done,
#                'evaluation_and_export_seconds': time.perf_counter() - train_done,
#                'total_seconds': time.perf_counter() - start}
# 
#     for before, path in zip(source_fingerprints, inputs):
#         after = fingerprint(path)
#         if before['sha256'] != after['sha256'] or before['modified_ns'] != after['modified_ns']:
#             raise RuntimeError('Source file changed during execution')
#     checks['source_hashes_and_modification_times_unchanged'] = True
#     # [THAY ĐỔI 10 | ghi nhận phiên bản] Lưu pipeline_version và metadata của
#     # embedding cùng manifest để đối chiếu và tránh dùng nhầm cấu hình khi resume.
#     # Lần chạy seed 42 từng thiếu khóa embedding_metadata trong manifest;
#     # đã chép đúng metadata từ models/embedding_metadata.json, không fit lại.
#     # Chi tiết sửa manifest và hash được lưu trong logs/manifest_correction.json.
#     manifest = {'pipeline_version': PIPELINE_VERSION, 'seed': args.seed,
#                 'created_at_utc': datetime.now(timezone.utc).isoformat(),
#                 'task': 'static undirected link reconstruction, Node2Vec + Sentence-BERT',
#                 'split': {'outer_train': 0.7, 'validation': 0.15, 'test': 0.15,
#                           'message_fraction_of_outer_train': 0.8,
#                           'negative_to_positive_ratio': 1, 'temporal_split': False},
#                 'graph_stats': stats,
#                 'text_stats': text_stats,
#                 'checks': checks,
#                  'feature_groups': group_names,
#                  'embedding_metadata': {'graph': extractor.graph_metadata, 'text': extractor.text_metadata},
#                 'sources': source_fingerprints,
#                 'timings': timings,
#                 'selected_model_by_validation_ap': selected,
#                 'configuration': {
#                     **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
#                     'node_scope': 'users-text', 'expected_nodes': EXPECTED_NODES,
#                     'graph_dim': GRAPH_DIM, 'max_user_chars': MAX_USER_CHARS,
#                     'ranking_users': RANKING_USERS, 'ranking_negatives': RANKING_NEGATIVES},
#                 'environment': {'python': platform.python_version(), 'platform': platform.platform(),
#                     **{name: importlib.metadata.version(name) for name in ['numpy','scipy','pandas','scikit-learn','torch','sentence-transformers','transformers']}}}
#     write_json(folder / 'split_manifest.json', manifest)
#     best_test = next(row for row in metrics if row['model'] == selected and row['split'] == 'test')
#     log(f'Done. Selected model test ROC-AUC={best_test["roc_auc"]:.4f}; AP={best_test["average_precision"]:.4f}; F1={best_test["f1"]:.4f}')
#     log(f'Results: {folder}')
#     return 0
# 
# 
# if __name__ == '__main__':
#     raise SystemExit(main())
