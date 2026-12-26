#!/usr/bin/env python3
"""Mô hình biểu diễn: walk có hướng và baseline GraphSAGE có hướng.

Phát triển từ embedding_models.py giữa kỳ; mã gốc nằm cuối tệp dưới dạng
chú thích để lưu vết. Mọi hàm đang chạy ở phía trên là mã Python trực tiếp.
Chỉ context graph được dùng để học biểu diễn; không thêm cạnh validation/test.
"""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import math
import random
from typing import Any, Iterable
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import functional as F

# [SAU GÓP Ý / CẤU TRÚC SÁU FILE]
# File này mở rộng vai trò embedding_models.py gốc giữa kỳ.
# Các tên nguồn cũ trong chú thích được đọc như sau:
#   directed_walk.py + directed_gnn.py -> hai phần trực tiếp trong file này.
#   run_robust.py / run_directed.py / robust_sampling.py -> run_pipeline.py.
# Không cần các module nguồn cũ khi chạy bản sáu file.
# SBERT 384 chiều dùng vector đã đóng băng trong text_assets; run_pipeline.py
# kiểm tra thứ tự node và nạp vector. Không tải lại hoặc fine-tune mô hình ở đây.
# Walk: SGNS học source[u] và target[v] bằng các cửa sổ đi về phía trước.
# GNN: tổng hợp láng giềng vào/ra riêng; chọn checkpoint bằng AP validation.
# Chi tiết công thức, kích thước và tham số nằm ngay trước từng hàm bên dưới.



# ==================== 1. WALK CÓ HƯỚNG: HAI VAI TRÒ SOURCE/TARGET ====================
# [PROPOSAL: mục6 Proposed Method,8.2; Appendix3 Proposed Method]
# train_directed_walk đi theo outgoing CONTEXT và học hai bảngsource/target32
# chiều. Đây là adaptation randomwalk, không y hệt Node2Vec gốc. Mẫu âm SGNS
# là ngữ cảnh âm họcvector, khác cặp âm nhãn follow ở robust_sampling.py.
# HƯỚNG DẪN ĐỌC: EMBEDDING ĐỒ THỊ CÓ HƯỚNG, được gọi từ run_robust.py.
# Đầu vào: context_edges (m,2), số node n và seed; không nhận nhãn test/văn bản.
# Đầu ra: source_vectors, target_vectors (n,32), metadata và checkpoint inference.
# Thứ tự đọc: chuẩn hóa cạnh -> sinh walk -> cặp phía trước -> SGNS -> chuẩn hóa L2.
# Đây là biến thể walk thiên lệch p/q cho đồ thị có hướng, không phải Node2Vec nguyên bản.
# Mỗi node có hai vai trò 32 chiều. Features ở run_directed.py tạo cặp u->v bằng
# [source[u]*target[v] || abs(source[u]-target[v])], tổng cộng 32+32=64 chiều.
# Chú thích bổ sung không thay seed, tham số, thuật toán hay kết quả đã lưu.
# """Directed biased-walk SGNS, with distinct source and target node roles.
# 
# This is an adaptation of the second-order p/q walk idea to a directed graph;
# it is not an unchanged implementation of the undirected node2vec objective.
# Only context_edges are used. The caller must remove held-out edges AND their
# reverse direction from context_edges when its evaluation blocks whole dyads.
# """





# Kiểm tra tham số đếm là số nguyên và đủ lớn; tránh ép thập phân thành nguyên âm thầm.
def _integer(value: Any, name: str, minimum: int) -> int:
    """Reject fractional configuration values rather than silently truncate."""
    try:
        result = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result != value or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


# Đưa cạnh context về ma trận ID nguyên (m,2), kiểm tra miền [0,n).
# Loại cạnh có thứ tự lặp; u->v và v->u độc lập, không tự thêm cạnh ngược.
def _prepare_edges(context_edges: Any, n: int) -> tuple[np.ndarray, int]:
    if isinstance(context_edges, np.ndarray):
        edges = context_edges
    else:
        edges = np.asarray(list(context_edges))
    if edges.size == 0:
        return np.empty((0, 2), dtype=np.int64), 0
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("context_edges must have shape (number_of_edges, 2)")
    if not np.issubdtype(edges.dtype, np.integer):
        try:
            numeric = edges.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("context_edges must contain integer node IDs") from exc
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError("context_edges must contain integer node IDs")
        edges = numeric
    if np.any(edges < 0) or np.any(edges >= n):
        raise ValueError("context_edges node IDs must be in [0, n)")
    original_count = int(len(edges))
    # Đồ thị không trọng số: bỏ cạnh trùng; KHÔNG tự thêm cạnh ngược.
    return np.unique(edges.astype(np.int64), axis=0), original_count


# Kiểm tra nhiều previous->candidate bằng mã u*n+v và binary search.
# Mảng codes được sắp vì _prepare_edges dùng np.unique theo hàng.
def _has_outgoing_edge(codes: np.ndarray, sources: np.ndarray,
                       targets: np.ndarray, n: int) -> np.ndarray:
    queries = sources * np.int64(n) + targets
    positions = np.searchsorted(codes, queries)
    safe_positions = np.minimum(positions, len(codes) - 1)
    return (positions < len(codes)) & (codes[safe_positions] == queries)


# Sinh n*walks_per_node đường đi; mỗi hàng tối đa walk_length vị trí.
# Chỉ đi theo cạnh outgoing thật trong context; phần không đi tiếp được giữ -1.
# p điều chỉnh quay lại node trước; q điều chỉnh ứng viên chưa kề node trước theo chiều ra.
# [GK-CU BEGIN models-07]
# Nguồn GK: embedding_models.py:31-40
# [THAY-THE] Giữ ý tưởng p/q nhưng adjacency mới chỉ outgoing, không đối xứng hóa graph.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# def transition_probabilities(previous, candidates, neighbors, p, q):
#     """Trọng số Node2Vec: quay lại 1/p, gần nút trước 1, đi xa 1/q."""
#     # [THAY ĐỔI 03 | có thể làm thay đổi kết quả]
#     # Bản gốc chọn đều trong các hàng xóm. Từ bước thứ hai, bản này xét nút
#     # trước đó: quay lại/gần/xa có trọng số 1, 1, 2 khi p=1 và q=0.5.
#     # Chuẩn hóa tổng trọng số thành xác suất rồi mới lấy mẫu nút tiếp theo.
#     weights = np.array([1 / p if node == previous else
#                         1.0 if node in neighbors[previous] else 1 / q
#                         for node in candidates], dtype=np.float64)
#     return weights / weights.sum()
# [GK-CU END models-07]
# [CAU-TRUC CT04 | DIRECTED WALK] [PROPOSAL mục6,8.2; Appendix3 Proposed]
# [CONG-THUC W01] previous=t,current=v,candidate=x thuộc N+(v):
# alpha(t,x)=1/p nếu x=t; =1 nếu (t,x) in E_c; còn lại=1/q.
# P(next=x|t,v)=alpha(t,x)/sum_{z in N+(v)}alpha(t,z). Bước đầu đều trên N+(v).
# Rejection: propose đều, accept alpha/max_alpha; fallback categorical giữ cùng P.
# GK xét neighbor vô hướng; nay adjacency là previous->candidate, không thêm cạnh đảo.
# Khi không có cạnh ra, walk dừng. Offsets/degrees chỉ tăng tốc tra cứu.
def _draw_walks(edges: np.ndarray, n: int, rng: np.random.Generator,
                walks_per_node: int, walk_length: int, p: float,
                q: float) -> tuple[np.ndarray, np.ndarray]:
    # Bậc ra và offsets chia danh sách cạnh thành đoạn liên tiếp theo source;
    # nhờ đó lấy láng giềng nhanh, không quét lại toàn bộ graph mỗi bước.
    degrees = np.bincount(edges[:, 0], minlength=n)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(degrees, out=offsets[1:])
    walks = np.full((n * walks_per_node, walk_length), -1, dtype=np.int32)
    if n == 0 or walks_per_node == 0:
        return walks, degrees
    # Mỗi lượt xáo thứ tự các node khởi đầu; seed quyết định thứ tự để tái lập.
    walks[:, 0] = np.concatenate([rng.permutation(n) for _ in range(walks_per_node)])
    if not len(edges):
        return walks, degrees
    codes = edges[:, 0] * np.int64(n) + edges[:, 1]
    return_weight, outward_weight = 1.0 / p, 1.0 / q
    maximum_weight = max(return_weight, 1.0, outward_weight)

    # Chỉ xử lý walk còn sống và node hiện tại có ít nhất một cạnh ra.
    for step in range(1, walk_length):
        current = walks[:, step - 1]
        active = np.flatnonzero(current >= 0)
        active = active[degrees[current[active]] > 0]
        if not len(active):
            break
        if step == 1:
            # Bước đầu chọn đều trong các cạnh ĐI RA của nút hiện tại.
            slots = offsets[current[active]] + rng.integers(degrees[current[active]])
            walks[active, step] = edges[slots, 1]
            continue

        pending = active
        # Rejection sampling vector hóa; phân phối chính xác theo trọng số p/q.
        # Sau 64 vòng, dùng categorical chính xác để tránh chậm khi p/q cực trị.
        # Đề xuất đều cạnh outgoing rồi chấp nhận với xác suất weight/max_weight:
        # 1/p nếu candidate=previous; 1 nếu previous->candidate tồn tại; còn lại 1/q.
        # Quy tắc kề này có hướng; không thêm cạnh ngược để tạo đường đi dễ hơn.
        for _ in range(64):
            slots = offsets[current[pending]] + rng.integers(degrees[current[pending]])
            candidates = edges[slots, 1]
            previous = walks[pending, step - 2]
            adjacent = _has_outgoing_edge(codes, previous, candidates, n)
            weights = np.where(adjacent, 1.0, outward_weight)
            # "Adjacent" nghĩa là previous -> candidate tồn tại; không đối xứng hóa.
            weights[candidates == previous] = return_weight
            accepted = rng.random(len(pending)) < weights / maximum_weight
            walks[pending[accepted], step] = candidates[accepted]
            pending = pending[~accepted]
            if not len(pending):
                break

        # Rejection sampling chưa xong: nhóm cùng trạng thái (previous,current)
        # và lấy categorical chính xác. Nhánh dự phòng giữ nguyên phân phối mục tiêu.
        if len(pending):
            states = walks[pending, step - 2].astype(np.int64) * n + current[pending]
            order = np.argsort(states, kind="stable")
            ordered_states = states[order]
            cuts = np.flatnonzero(np.diff(ordered_states)) + 1
            for group in np.split(order, cuts):
                rows = pending[group]
                previous = int(walks[rows[0], step - 2])
                node = int(current[rows[0]])
                candidates = edges[offsets[node]:offsets[node + 1], 1]
                adjacent = _has_outgoing_edge(
                    codes, np.full(len(candidates), previous, dtype=np.int64), candidates, n
                )
                weights = np.where(adjacent, 1.0, outward_weight)
                weights[candidates == previous] = return_weight
                # Chia trước khi cộng để không tràn khi p/q rất nhỏ.
                weights = weights / np.max(weights)
                walks[rows, step] = rng.choice(
                    candidates, size=len(rows), p=weights / weights.sum()
                )
    return walks, degrees


# Tạo cặp ngữ cảnh SGNS từ các vị trí cách 1..window theo phía trước.
# Walk A->B->C cho (A,B),(B,C),(A,C), không tự sinh (B,A),(C,B).
# Đây là ngữ cảnh học embedding, khác nhãn dương classifier train/val/test.
# [GK-CU BEGIN models-08]
# Nguồn GK: embedding_models.py:88-97
# [THAY-THE] GK sinh cả hai hướng center/context; mới chỉ giữ cặp cửa sổ phía trước.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
#     centers, contexts = [], []
#     for offset in range(1, config['window_size'] + 1):
#         a, b = walks[:, :-offset].ravel(), walks[:, offset:].ravel()
#         mask = (a >= 0) & (b >= 0)
#         a, b = a[mask], b[mask]
#         centers.extend([a, b])
#         contexts.extend([b, a])
#     u, v = np.concatenate(centers), np.concatenate(contexts)
#     if not len(u):
#         raise ValueError('No walk context pairs are available')
# [GK-CU END models-08]
# [CONG-THUC W02] D_walk={(walk_i,walk_(i+d)):1<=d<=window, hai vị trí hợp lệ}.
# A->B->C cho (A,B),(B,C),(A,C), không tự sinh (B,A),(C,B).
# Cặp walk là ngữ cảnh SGNS, không đồng nghĩa observed edge hoặc nhãn supervised.
def _forward_pairs(walks: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    center_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for distance in range(1, min(window, walks.shape[1] - 1) + 1):
        centers = walks[:, :-distance]
        targets = walks[:, distance:]
        valid = (centers >= 0) & (targets >= 0)
        center_parts.append(centers[valid].astype(np.int64))
        target_parts.append(targets[valid].astype(np.int64))
    if not center_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(center_parts), np.concatenate(target_parts)


# Chia từng vector cho chuẩn L2; bảo vệ mẫu số rất nhỏ để tránh NaN/Inf.
# [CONG-THUC W03] normalize(z)=z/max(||z||_2,tiny_float32), theo từng hàng.
# tiny bảo vệ chia0. Vector dùng tạo E01, không phải xác suất follow.
def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(lengths, np.finfo(np.float32).tiny)).astype(np.float32)


# Hàm học embedding công khai trên CPU. Mặc định: 32 chiều/vai trò,
# 10 walk/node, dài 20, window 5, p=1, q=0.5, 5 epoch.
# Caller phải ẩn target dyad trước khi truyền context; hàm không tự biết tập test.
# [GK-CU BEGIN models-09]
# Nguồn GK: embedding_models.py:43-55
# [THAY-THE] GK một bảng embedding dùng chung; mới có hai bảng source/target độc lập.
# Nguyên văn mã GK bên dưới được lưu bằng #, KHÔNG thực thi.
# class SkipGram(torch.nn.Module):
#     """Một bảng embedding dùng chung cho nút trung tâm và ngữ cảnh."""
#     def __init__(self, n, dimensions):
#         super().__init__()
#         self.emb = torch.nn.Embedding(n, dimensions)
#         torch.nn.init.uniform_(self.emb.weight, -0.5 / dimensions, 0.5 / dimensions)
# 
#     def forward(self, center, positive, negative):
#         z = self.emb(center)
#         pos = (z * self.emb(positive)).sum(dim=-1)
#         neg = (z * self.emb(negative)).sum(dim=-1)
#         return (-torch.nn.functional.logsigmoid(pos) -
#                 torch.nn.functional.logsigmoid(-neg)).mean()
# [GK-CU END models-09]
# [CAU-TRUC CT04 | HỌC HAI VAI TRÒ] [THAY-THE] Tied embedding GK -> source/target.
# [CONG-THUC W04] Với cặp walk (i,j), noise k~Uniform({0,...,n-1}):
# L_SGNS=-mean[log sigmoid(s_i dot t_j)+log sigmoid(-s_i dot t_k)].
# Một noise/cặp, rút mới theo batch/epoch; noise có thể trùng target dương.
# Âm SGNS KHÁC âm follow absent-dyad/reverse dùng train/evaluation classifier.
# Cấu hình hiện tại batch32768/lr.025 KHÁC GK batch4096/lr.02; đọc metadata thực chạy.
# Role không có positive walk evidence dùng lại khởi tạo cố định rồi L2-normalize:
# đó là vector dự phòng, KHÔNG phải bằng chứng cấu trúc đã học.
# Chỉ đọc context, không text/nhãn val/test hay graph embedding GK.
def train_directed_walk(
    context_edges: Any,
    n: int,
    seed: int,
    dimensions: int = 32,
    jobs: int = 4,
    epochs: int = 5,
    walks_per_node: int = 10,
    walk_length: int = 20,
    window: int = 5,
    p: float = 1.0,
    q: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Train outgoing-only biased walks with two-table directional SGNS.

    Returns L2-normalized source and target arrays, JSON-compatible metadata,
    and an inference checkpoint containing the same normalized role tables.
    The default dimensions=32 supplies 32 dimensions per role, not 64 per role.

    A positive pair is (walk[i], walk[i + distance]) for distance=1..window.
    Reciprocal pairs are never inserted automatically; a walk may naturally
    return to a node if an outgoing return edge exists. One uniform target
    negative is sampled independently per positive pair, again each epoch.
    Noise samples may coincide with a positive target, as in ordinary SGNS.
    This explicit sampling/objective differs from an unchanged legacy model.

    Nodes without positive evidence for a role use a deterministic random unit
    vector for that role. These fallback vectors contain no learned structural
    evidence. No validation/test labels or text are consumed by this function.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    # BƯỚC 1: kiểm tra cấu hình và dùng generator riêng, độc lập RNG mô hình khác.
    started = time.perf_counter()
    n = _integer(n, "n", 0)
    dimensions = _integer(dimensions, "dimensions", 1)
    jobs = _integer(jobs, "jobs", 1)
    epochs = _integer(epochs, "epochs", 0)
    walks_per_node = _integer(walks_per_node, "walks_per_node", 0)
    walk_length = _integer(walk_length, "walk_length", 1)
    window = _integer(window, "window", 1)
    seed = _integer(seed, "seed", 0)
    p, q = float(p), float(q)
    if not np.isfinite(p) or not np.isfinite(q) or p <= 0 or q <= 0:
        raise ValueError("p and q must be finite and strictly positive")
    if not np.isfinite(1.0 / p) or not np.isfinite(1.0 / q):
        raise ValueError("p and q are too small for finite transition weights")
    edges, original_edge_count = _prepare_edges(context_edges, n)
    # Không đọc graph cũ/toàn bộ graph: chỉ context_edges của split hiện tại.
    rng = np.random.default_rng(seed)
    torch.set_num_threads(jobs)
    torch_generator = torch.Generator(device="cpu")
    torch_generator.manual_seed(seed % (2**64))
    # BƯỚC 2: graph context -> walk -> center/target.
    # center_counts/target_counts ghi vai trò nào có bằng chứng ngữ cảnh dương để học.
    walks, out_degrees = _draw_walks(edges, n, rng, walks_per_node, walk_length, p, q)
    centers, targets = _forward_pairs(walks, window)
    center_counts = np.bincount(centers, minlength=n)
    target_counts = np.bincount(targets, minlength=n)
    pair_count = int(len(centers))
    # Hai bảng độc lập: source là tâm; target là ngữ cảnh đi về phía trước.
    # Khởi tạo bằng generator riêng, tránh phụ thuộc RNG của các mô hình khác.
    source = nn.Embedding(n, dimensions, device="cpu")
    target = nn.Embedding(n, dimensions, device="cpu")
    with torch.no_grad():
        source.weight.uniform_(-0.5 / dimensions, 0.5 / dimensions, generator=torch_generator)
        target.weight.uniform_(-0.5 / dimensions, 0.5 / dimensions, generator=torch_generator)
    initial_source = source.weight.detach().clone()
    initial_target = target.weight.detach().clone()
    # BƯỚC 3: Adam, batch 32.768, learning rate 0.025.
    # Hai bảng source/target độc lập nên cùng node ở hai vai trò có thể khác nhau.
    batch_size = 32768
    learning_rate = 0.025
    losses: list[float] = []
    if pair_count and epochs:
        optimizer = torch.optim.Adam([source.weight, target.weight], lr=learning_rate)
        center_tensor = torch.from_numpy(centers)
        target_tensor = torch.from_numpy(targets)
        # Mỗi epoch xáo cặp ngữ cảnh và học đủ một lượt; không nhìn AP test để chọn epoch.
        for _ in range(epochs):
            permutation = torch.randperm(pair_count, generator=torch_generator)
            epoch_loss = 0.0
            for start in range(0, pair_count, batch_size):
                indices = permutation[start:start + batch_size]
                center_ids = center_tensor[indices]
                target_ids = target_tensor[indices]
                # Noise SGNS lấy đều từ mọi ID target, mới mỗi batch/epoch; một âm/cặp dương.
                # Có thể trùng target dương theo objective SGNS. Đây KHÁC âm absent-dyad/đảo chiều
                # để đánh giá link prediction trong robust_sampling.py.
                negative_ids = torch.randint(n, (len(indices),), generator=torch_generator)
                source_batch = source(center_ids)
                positive_scores = (source_batch * target(target_ids)).sum(dim=1)
                negative_scores = (source_batch * target(negative_ids)).sum(dim=1)
                # Loss = -mean[log sigmoid(s_center·t_positive) + log sigmoid(-s_center·t_noise)].
                # Gradient kéo gần ngữ cảnh thật và đẩy xa noise; không dùng nhãn val/test.
                # [CONG-THUC W05] pos=s_center dot t_target; neg=s_center dot t_noise.
                # mean trên batch. epoch_loss=sum(loss_batch*batch_n)/pair_count.
                # logsigmoid là cách tính log(sigmoid(.)) ổn định số, không metric test.
                loss = -(F.logsigmoid(positive_scores) + F.logsigmoid(-negative_scores)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(indices)
            losses.append(epoch_loss / pair_count)
    with torch.no_grad():
        # Vai trò không có cặp dương không được diễn giải là cấu trúc đã học.
        # Bỏ tác động chỉ đến từ mẫu âm, dùng lại khởi tạo cố định cho vai trò đó.
        source.weight[torch.from_numpy(center_counts == 0)] = initial_source[center_counts == 0]
        target.weight[torch.from_numpy(target_counts == 0)] = initial_target[target_counts == 0]
    # BƯỚC 4: xuất vector đơn vị để tính đặc trưng cặp.
    # Vai trò thiếu cặp dương đã được trả về khởi tạo cố định phía trên;
    # vector dự phòng này không chứa bằng chứng cấu trúc đã học.
    source_vectors = _normalize_rows(source.weight.detach().numpy())
    target_vectors = _normalize_rows(target.weight.detach().numpy())
    in_degrees = np.bincount(edges[:, 1], minlength=n)
    config = {
        "n": n, "seed": seed, "dimensions": dimensions, "jobs": jobs,
        "epochs": epochs, "walks_per_node": walks_per_node,
        "walk_length": walk_length, "window": window, "p": p, "q": q,
        "batch_size": batch_size, "learning_rate": learning_rate,
    }
    # Lưu objective, chiều walk, vai trò thiếu thông tin và loss từng epoch.
    # Dùng metadata thực chạy để báo cáo giới hạn, không chỉ ghi chung tên Node2Vec.
    metadata: dict[str, Any] = {
        "method": "directed_biased_walk_sgns_adaptation",
        "implementation": "NumPy outgoing-only walks; CPU PyTorch two-table SGNS",
        "config": config,
        "context_edges_input": original_edge_count,
        "context_edges_unique": int(len(edges)),
        "duplicate_edges_removed": original_edge_count - int(len(edges)),
        "walks": int(len(walks)),
        "walk_valid_positions": int(np.count_nonzero(walks >= 0)),
        "positive_context_pairs": pair_count,
        "negative_samples_per_positive": 1,
        "negative_distribution": "uniform over all n target IDs; collisions allowed",
        "negative_resampling": "fresh independent negatives each batch and epoch",
        "window_direction": "future positions only; no automatic reciprocal pairs",
        "walk_direction": "existing outgoing edges only; reverse edges never added",
        "second_order_bias": "1/p if candidate == previous; else 1 if previous -> candidate; else 1/q",
        "walk_sampler": "vectorized rejection sampling with exact categorical fallback",
        "embedding_roles": {"source": "walk center", "target": "future context / negative target"},
        "outputs_l2_normalized": True,
        "isolated_nodes": int(np.count_nonzero((out_degrees + in_degrees) == 0)),
        "roles_without_positive_source_evidence": int(np.count_nonzero(center_counts == 0)),
        "roles_without_positive_target_evidence": int(np.count_nonzero(target_counts == 0)),
        "unobserved_role_policy": "deterministic normalized random initialization; no learned evidence",
        "optimizer": "Adam",
        "epoch_mean_sgns_loss": losses,
        "checkpoint_purpose": "normalized inference role tables; not an optimizer/resume checkpoint",
        "comparison_caveat": "Directed biased-walk adaptation with a changed objective/sampling; not an unchanged legacy undirected node2vec run or directly comparable old midterm result.",
        "leakage_boundary": "Only supplied context edges are read. Caller must exclude all supervised/held-out dyads including their reverse direction before calling.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    # Checkpoint có bảng đã chuẩn hóa để inference; không có optimizer để resume giữa epoch.
    state: dict[str, Any] = {
        "source_embedding.weight": torch.from_numpy(source_vectors.copy()),
        "target_embedding.weight": torch.from_numpy(target_vectors.copy()),
        "config": config.copy(),
        "format": "directed_biased_walk_sgns_normalized_inference_v1",
    }
    return source_vectors, target_vectors, metadata, state


# ==================== 2. BASELINE GNN: GRAPHSAGE INCOMING/OUTGOING ====================
# [PROPOSAL: mục5 Baselines,8.2; Appendix3 + feedback thêmGNN]
# build_operators/DirectedSAGELayer tổng hợp incoming,outgoing,self riêng từ
# CONTEXT. Decoder source/target giữ hướng. fit_predict_gnn học train, chọn
# checkpoint APvalidation rồi chấm test. GraphSAGE-style adaptation không
# phải GAE/VGAE gốc; thiết lập transductive chưa đánh giá tài khoản mới.
# HƯỚNG DẪN ĐỌC: BASELINE GNN CÓ HƯỚNG, gọi bởi run_robust.py.
# Đầu vào thực nghiệm: x (n,386) = SBERT384 + log(1+outdegree) + log(1+indegree).
# Hàm nhận context, cặp/nhãn train, cặp/nhãn validation và CHỈ cặp test, không có nhãn test.
# Đầu ra: điểm validation/test, lịch sử học và checkpoint chọn bằng AP validation.
# Kiến trúc là GraphSAGE-style điều chỉnh incoming/outgoing, không phải tái tạo nguyên bản bài báo.
# Graph truyền thông điệp chỉ dùng context. Cùng cohort node được đánh giá transductive trong snapshot.
# Thứ tự đọc: kiểm tra mảng -> toán tử láng giềng -> encoder/decoder -> fit/chọn/checkpoint.
# """Directed GraphSAGE cho dự đoán liên kết có hướng trên một graph snapshot.
# 
# Chỉ ``context_edges`` được dùng để truyền thông điệp. Các cặp validation/test
# chỉ được đưa qua bộ giải mã, không bao giờ được thêm vào đồ thị. Snapshot tĩnh
# không cung cấp bằng chứng về khả năng dự đoán cạnh tương lai theo thời gian.
# """





# Đưa cặp ID về int64 liên tục để chuyển sang tensor; kiểm tra miền chỉ số.
# Nhận (m,2) hoặc chuyển (2,m); ma trận (2,2) được hiểu là hai cặp theo hàng.
def _pairs_array(pairs: Any, n_nodes: int, name: str) -> np.ndarray:
    """Chuẩn hóa cặp đỉnh thành (số cặp, 2), kiểm tra chỉ số trước khi dùng."""
    array = np.asarray(pairs)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (n_pairs, 2).")
    if array.shape[1] != 2 and array.shape[0] == 2:
        array = array.T
    if array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n_pairs, 2).")
    if not np.issubdtype(array.dtype, np.integer):
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"{name} must contain integer node indices.")
        if not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
            raise ValueError(f"{name} must contain integer node indices.")
    if np.any(array < 0) or np.any(array >= n_nodes):
        raise ValueError(f"{name} contains a node index outside [0, {n_nodes}).")
    return np.ascontiguousarray(array, dtype=np.int64)


# Nhãn phải dài bằng số cặp, chỉ có 0/1; chặn NaN và nhãn mềm ngoài protocol.
def _labels_array(labels: Any, n_pairs: int, name: str) -> np.ndarray:
    array = np.asarray(labels, dtype=np.float32)
    if array.ndim != 1 or array.shape[0] != n_pairs:
        raise ValueError(f"{name} must be one-dimensional with {n_pairs} entries.")
    if not np.isfinite(array).all() or not np.isin(array, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only binary labels 0 and 1.")
    return np.ascontiguousarray(array)


# Bỏ self-loop và cạnh context lặp; nhánh self đã xử lý thông tin node riêng.
# Hàm chỉ chuẩn hóa graph được cấp, không thêm cạnh target/đảo chiều.
def _context_pairs(context_edges: Any, n_nodes: int) -> np.ndarray:
    edges = _pairs_array(context_edges, n_nodes, "context_edges")
    # Nhánh self đã học riêng; chỉ giữ các láng giềng khác đỉnh và bỏ cạnh lặp.
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)


# Tạo hai toán tử sparse (n,n) chuẩn hóa theo từng hàng thành mean láng giềng.
# Incoming gom người theo dõi, outgoing gom người được theo dõi; hai chiều giữ riêng.
# [CAU-TRUC CT07 | BASELINE GNN] [PROPOSAL mục5,8.2; góp ý GNN cùng split]
# [BO-SUNG] GK chưa có baseline GNN, nên KHÔNG có đoạn GNN GK giả để lưu/thay thế.
# Đây là GraphSAGE-style có hướng, không gọi là GAE/VGAE đã chạy.
# [CONG-THUC G01] A_in[v,u]=1/din(v) nếu (u,v) in E_c, còn lại0;
# A_out[u,v]=1/dout(u) nếu (u,v) in E_c, còn lại0. E_c chỉ là CONTEXT.
# Node bậc0 có hàng sparse rỗng => mean0. Self-loop bỏ vì có nhánh W_self riêng.
def build_operators(
    n_nodes: int, context_edges: Any
) -> dict[str, torch.Tensor]:
    """Trả về hai ma trận sparse CPU chuẩn hóa theo số láng giềng.

    Với cạnh u -> v: incoming[v, u] = 1 / in_degree(v),
    outgoing[u, v] = 1 / out_degree(u). Đỉnh không có láng giềng nhận vector 0.
    ``context_edges`` dùng dạng (n_edges, 2); dạng (2, n_edges) cũng được nhận,
    riêng ma trận (2, 2) được hiểu là hai cặp theo hàng.
    """
    if int(n_nodes) != n_nodes or n_nodes < 1:
        raise ValueError("n_nodes must be a positive integer.")
    n_nodes = int(n_nodes)
    edges = _context_pairs(context_edges, n_nodes)
    operators: dict[str, torch.Tensor] = {}
    for name, row_col in (
        ("incoming", edges[:, [1, 0]]),
        ("outgoing", edges[:, [0, 1]]),
    ):
        rows = row_col[:, 0]
        degrees = np.bincount(rows, minlength=n_nodes)
        # Trọng số 1/degree làm sparse.mm trả trung bình. Hàng node bậc 0 không có
        # phần tử sparse, nên vector láng giềng bằng 0 thay vì chia cho 0.
        values = (1.0 / degrees[rows]).astype(np.float32)
        indices = torch.from_numpy(np.ascontiguousarray(row_col.T))
        operators[name] = torch.sparse_coo_tensor(
            indices,
            torch.from_numpy(values),
            (n_nodes, n_nodes),
            dtype=torch.float32,
            check_invariants=True,
        ).coalesce()
    return operators


# Một lớp: h_new=W_self*h + W_in*mean(in-neighbors) + W_out*mean(out-neighbors).
# Ba ma trận trọng số riêng phân biệt bản thân, quan hệ đi vào và quan hệ đi ra.
# [CONG-THUC G02] a_v=W_self*h_v+b_self
#     +W_in*mean_{u:(u,v) in E_c}h_u+W_out*mean_{w:(v,w) in E_c}h_w.
# Linear incoming/outgoing không bias; self_linear có bias. Layer này chưa ReLU.
# Hai toán tử mean riêng giữ khác biệt follower và followed.
class DirectedSAGELayer(nn.Module):
    """Ba phép biến đổi độc lập: đỉnh hiện tại, cạnh đi vào, cạnh đi ra."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(input_dim, output_dim)
        self.incoming_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.outgoing_linear = nn.Linear(input_dim, output_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        incoming: torch.Tensor,
        outgoing: torch.Tensor,
    ) -> torch.Tensor:
        # x có n hàng node; hai phép nhân trả ma trận cùng số hàng, mean theo từng chiều.
        incoming_mean = torch.sparse.mm(incoming, x)
        outgoing_mean = torch.sparse.mm(outgoing, x)
        return (
            self.self_linear(x)
            + self.incoming_linear(incoming_mean)
            + self.outgoing_linear(outgoing_mean)
        )


# Encoder hai lớp sinh z_v; decoder chiếu nguồn/đích bằng hai ma trận độc lập.
# score(u,v) có thể khác score(v,u), nhưng phải xem orientation_metrics.csv
# để biết mô hình thực sự phân biệt chiều tốt đến đâu.
# [CONG-THUC G03] h^(0)=[e_text384 || log(1+dout) || log(1+din)] thuộc R^386.
# Hai lớp: h^(l+1)=Dropout_p(ReLU(a^(l+1))), l=0,1; p=.2 khi train.
# Dropout_p(h)=mask*h/(1-p), mask~Bernoulli(1-p); eval là identity.
# [CONG-THUC G04] logit(u,v)=((W_s*z_u) dot (W_t*z_v))/sqrt(hidden_dim)+b;
# score=sigmoid(logit). Hai projection độc lập nên score(u,v) có thể khác score(v,u).
# Cùng cohort4506 (transductive), chưa đánh giá node mới hoặc dự đoán tương lai.
class DirectedSAGE(nn.Module):
    """Encoder hai tầng và decoder có thứ tự nguồn/đích.

    ``encode(x, **operators)`` trả về biểu diễn đỉnh. ``decode(z, pairs)`` trả
    về logits, với cặp (u, v) luôn mang nghĩa u -> v. Hai projection độc lập
    giúp điểm (u, v) có thể khác điểm (v, u).
    """

    def __init__(
        self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.2
    ) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.layer1 = DirectedSAGELayer(int(input_dim), self.hidden_dim)
        self.layer2 = DirectedSAGELayer(self.hidden_dim, self.hidden_dim)
        # Cùng kích thước hidden nhưng khác trọng số để giữ vai trò source/target.
        self.source_projection = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.target_projection = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(()))

    # Mỗi lớp gom một bước context; hai lớp nhận được thông tin tới hai bước.
    # ReLU tạo phi tuyến; dropout bật ở train và tắt khi model.eval().
    def encode(
        self,
        x: torch.Tensor,
        incoming: torch.Tensor,
        outgoing: torch.Tensor,
    ) -> torch.Tensor:
        hidden = F.relu(self.layer1(x, incoming, outgoing))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = F.relu(self.layer2(hidden, incoming, outgoing))
        return F.dropout(hidden, p=self.dropout, training=self.training)

    # Logit(u->v)=<W_source*z_u,W_target*z_v>/sqrt(hidden_dim)+bias.
    # Đây chưa là xác suất; sigmoid được áp dụng khi lấy điểm dự đoán.
    # [CONG-THUC G05] Source=W_s*z_u; target=W_t*z_v; dot chia sqrt(hidden_dim).
    # Hàm trả LOGIT. Sigmoid ở inference; train dùng BCEWithLogits trực tiếp.
    def decode(self, embeddings: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        sources = self.source_projection(embeddings[pairs[:, 0]])
        targets = self.target_projection(embeddings[pairs[:, 1]])
        return (sources * targets).sum(dim=-1) / math.sqrt(self.hidden_dim) + self.decoder_bias

    def forward(
        self,
        x: torch.Tensor,
        incoming: torch.Tensor,
        outgoing: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        return self.decode(self.encode(x, incoming, outgoing), pairs)


# Cố định RNG Python/NumPy/Torch và chế độ thuật toán xác định.
# Sai số số thực nhỏ giữa môi trường vẫn khác với thay đổi thuật toán.
def _set_seed(seed: int, jobs: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(jobs)
    torch.use_deterministic_algorithms(True)


# Inference không dựng gradient: encode node một lần, decode cặp theo batch.
# Không có nhãn test ở đây để cập nhật trọng số theo lỗi test.
@torch.no_grad()
def _predict_scores(
    model: DirectedSAGE,
    features: torch.Tensor,
    operators: dict[str, torch.Tensor],
    pairs: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    if len(pairs) == 0:
        return np.empty(0, dtype=np.float32)
    embeddings = model.encode(features, **operators)
    outputs = [
        torch.sigmoid(model.decode(embeddings, pairs[start : start + batch_size])).numpy()
        for start in range(0, len(pairs), batch_size)
    ]
    return np.concatenate(outputs).astype(np.float32, copy=False)


# Một epoch cập nhật từ nhãn TRAIN. BCE lấy trung bình toàn bộ cặp train.
# Chia batch decoder để giảm RAM, nhưng encoder chỉ backprop một lần mỗi epoch.
# [CONG-THUC G06] L_BCE=-(1/m)sum_i[y_i log(sigmoid(l_i))
#                           +(1-y_i)log(1-sigmoid(l_i))], chỉ nhãn TRAIN.
# Mỗi decoder batch reduction=sum/m => cộng các batch đúng mean toàn train.
# detach/requires_grad tích lũy gradient decoder; embeddings.backward(grad) sau đó
# đưa gradient qua encoder một lần, không mất gradient encoder và không đọc y_test.
# [CONG-THUC G07] Clip gradient g <- g*min(1,5/(||g||_2+epsilon)).
# Adam weight_decay=.0001 là cấu hình tối ưu, không phải một metric hay feature.
def _train_epoch(
    model: DirectedSAGE,
    features: torch.Tensor,
    operators: dict[str, torch.Tensor],
    pairs: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    embeddings = model.encode(features, **operators)
    # Tích lũy gradient tại embedding để chỉ backprop encoder một lần/epoch.
    # Loss vẫn là BCE trung bình trên toàn bộ train; không đọc nhãn val/test.
    decoder_input = embeddings.detach().requires_grad_(True)
    total_loss = 0.0
    for start in range(0, len(pairs), batch_size):
        stop = start + batch_size
        logits = model.decode(decoder_input, pairs[start:stop])
        # BCE nhận logit trực tiếp cho ổn định số. Chia tổng loss batch cho tổng cặp
        # train giúp tích lũy gradient tương đương loss trung bình toàn tập.
        loss = F.binary_cross_entropy_with_logits(
            logits, labels[start:stop], reduction="sum"
        ) / len(pairs)
        loss.backward()
        total_loss += float(loss.detach())
    if decoder_input.grad is None:
        raise RuntimeError("Training produced no embedding gradient.")
    # Đẩy gradient decoder tích lũy qua encoder một lần; clip norm=5 để hạn chế
    # bùng nổ gradient, không phải sửa loss theo kết quả mong muốn.
    embeddings.backward(decoder_input.grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return total_loss


# Hàm điều phối công khai: mặc định hidden_dim=32/64, tối đa 100 epoch,
# patience=15; chọn epoch/cấu hình có AP validation cao nhất.
# Caller có thể truyền cấu hình khác; metadata ghi các giá trị thực tế.
# [CAU-TRUC CT07 | CHỌN CHECKPOINT] [BO-SUNG] Cùng split/pairs/labels với Fusion,
# nhưng GNN dùng node386 + context, KHÔNG phải vector cặp74 của RF.
# [CONG-THUC G08] (hidden*,epoch*)=argmax AP_validation trên hidden{32,64}, epoch<=100.
# Patience15 đếm epoch AP không tăng; hòa giữ trial đầu/epoch sớm theo code.
# Loss TRAIN cập nhật trọng số; AP VAL chọn checkpoint; TEST chỉ chấm sau chọn.
# BCE thấp không tự chứng minh test tốt; baseline GNN không mặc định hơn Fusion.
def fit_predict_gnn(
    x: Any,
    context_edges: Any,
    train_pairs: Any,
    train_labels: Any,
    validation_pairs: Any,
    validation_labels: Any,
    test_pairs: Any,
    seed: int,
    jobs: int = 4,
    max_epochs: int = 100,
    patience: int = 15,
    hidden_grid: Iterable[int] = (32, 64),
) -> dict[str, Any]:
    """Huấn luyện trên CPU, chọn checkpoint/cấu hình bằng validation AP.

    ``x`` là ma trận số thực (n_nodes, n_features), đã chuẩn bị từ văn bản và
    bậc của context graph. Hàm không đọc embedding đã huấn luyện từ nơi khác.
    Các tập cặp dùng dạng (n_pairs, 2), cùng hệ chỉ số với ``x``.

    Kết quả ``validation`` và ``test`` là xác suất sigmoid một chiều, giữ
    nguyên thứ tự cặp. ``metadata`` có thể ghi JSON; ``checkpoint`` chứa tensor
    CPU và có thể lưu bằng ``torch.save``. Khởi tạo lại bằng
    ``DirectedSAGE(**checkpoint['model_init'])`` rồi load ``model_state_dict``.
    Graph operators không nằm trong checkpoint và phải dựng lại từ context.
    """
    # BƯỚC 1: kiểm tra kích thước/hữu hạn trước khi học. x đã chuẩn bị bên ngoài;
    # không tự tính degree từ graph đầy đủ vì có thể làm lộ cạnh bị ẩn.
    features_np = np.asarray(x, dtype=np.float32)
    if features_np.ndim != 2 or min(features_np.shape) < 1:
        raise ValueError("x must have shape (n_nodes, n_features), both positive.")
    if not np.isfinite(features_np).all():
        raise ValueError("x must contain only finite values.")
    for name, value in (("jobs", jobs), ("max_epochs", max_epochs), ("patience", patience)):
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if int(seed) != seed or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    grid = list(hidden_grid)
    if not grid or any(int(value) != value or value < 1 for value in grid):
        raise ValueError("hidden_grid must contain positive integers.")
    grid = list(dict.fromkeys(int(value) for value in grid))
    jobs, max_epochs, patience, seed = map(int, (jobs, max_epochs, patience, seed))
    n_nodes, input_dim = features_np.shape
    context_raw = _pairs_array(context_edges, n_nodes, "context_edges")
    context = _context_pairs(context_raw, n_nodes)
    train = _pairs_array(train_pairs, n_nodes, "train_pairs")
    validation = _pairs_array(validation_pairs, n_nodes, "validation_pairs")
    test = _pairs_array(test_pairs, n_nodes, "test_pairs")
    labels_train = _labels_array(train_labels, len(train), "train_labels")
    labels_validation = _labels_array(validation_labels, len(validation), "validation_labels")
    if len(train) == 0 or len(validation) == 0:
        raise ValueError("train_pairs and validation_pairs must be nonempty.")
    if len(np.unique(labels_train)) != 2 or len(np.unique(labels_validation)) != 2:
        raise ValueError("Train and validation must each contain both binary classes.")

    _set_seed(seed, jobs)
    features = torch.from_numpy(np.ascontiguousarray(features_np))
    # BƯỚC 2: chỉ context thành graph truyền thông điệp.
    # Cặp train/val/test đi qua decoder, không được thêm vào toán tử láng giềng.
    operators = build_operators(n_nodes, context)
    train_tensor = torch.from_numpy(train)
    validation_tensor = torch.from_numpy(validation)
    test_tensor = torch.from_numpy(test)
    labels_tensor = torch.from_numpy(labels_train)
    # Adam lr=0.001, weight decay=0.0001, dropout=0.2 được cố định.
    # Train BCE cập nhật gradient; AP validation chọn checkpoint. Hai mục đích khác nhau.
    dropout, learning_rate, weight_decay = 0.2, 1e-3, 1e-4
    batch_size = 65_536
    trials: list[dict[str, Any]] = []
    selected_state: dict[str, torch.Tensor] | None = None
    selected_validation: np.ndarray | None = None
    selected_trial: dict[str, Any] | None = None
    selected_ap = -math.inf

    # BƯỚC 3: khởi tạo lại cùng seed cho mỗi cấu hình và giữ bản sao epoch tốt nhất.
    # Không mặc định lấy epoch cuối hay chọn theo điểm test.
    for hidden_dim in grid:
        _set_seed(seed, jobs)
        model = DirectedSAGE(input_dim, hidden_dim, dropout)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        best_ap = -math.inf
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        best_validation: np.ndarray | None = None
        epochs_without_improvement = 0
        history: list[dict[str, Any]] = []
        for epoch in range(1, max_epochs + 1):
            train_loss = _train_epoch(
                model, features, operators, train_tensor, labels_tensor, optimizer, batch_size
            )
            if not math.isfinite(train_loss):
                raise RuntimeError("GNN training produced a non-finite loss.")
            validation_scores = _predict_scores(
                model, features, operators, validation_tensor, batch_size
            )
            if not np.isfinite(validation_scores).all():
                raise RuntimeError("GNN validation produced non-finite scores.")
            # Validation chỉ inference, không backprop. AP tóm tắt đường precision-recall,
            # khác accuracy và phụ thuộc tỷ lệ mẫu dương trong tập đánh giá.
            validation_ap = float(average_precision_score(labels_validation, validation_scores))
            history.append(
                {"epoch": epoch, "train_bce": train_loss, "validation_ap": validation_ap}
            )
            if validation_ap > best_ap:
                best_ap, best_epoch = validation_ap, epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                best_validation = validation_scores.copy()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            # Dừng khi AP validation không tăng trong patience epoch liên tiếp; không nhìn test loss/AP.
            if epochs_without_improvement >= patience:
                break

        trial = {
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "best_validation_ap": best_ap,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "early_stopped": len(history) < max_epochs,
            "history": history,
        }
        trials.append(trial)
        # Hòa AP: giữ cấu hình xuất hiện trước và epoch tốt nhất xuất hiện trước.
        if best_ap > selected_ap:
            selected_ap = best_ap
            selected_trial = trial
            selected_state = best_state
            selected_validation = best_validation

    # BƯỚC 4: chốt cấu hình/epoch bằng validation rồi mới dự đoán các cặp test.
    if selected_state is None or selected_validation is None or selected_trial is None:
        raise RuntimeError("No valid GNN checkpoint was selected.")
    model_init = {
        "input_dim": int(input_dim),
        "hidden_dim": int(selected_trial["hidden_dim"]),
        "dropout": dropout,
    }
    selected_model = DirectedSAGE(**model_init)
    selected_model.load_state_dict(selected_state)
    # Test chỉ được dự đoán một lần, sau khi đã chốt toàn bộ lựa chọn bằng val.
    test_scores = _predict_scores(
        selected_model, features, operators, test_tensor, batch_size
    )
    if not np.isfinite(test_scores).all():
        raise RuntimeError("GNN test prediction produced non-finite scores.")
    # Metadata lưu cấu hình chọn, lịch sử từng trial, số cạnh message passing và giới hạn.
    # Dùng thông tin thực chạy này khi trình bày, không suy ra dự đoán tương lai từ snapshot.
    metadata: dict[str, Any] = {
        "model": "DirectedGraphSAGE",
        "device": "cpu",
        "seed": seed,
        "jobs": jobs,
        "torch_version": str(torch.__version__),
        "deterministic_algorithms": True,
        "num_nodes": int(n_nodes),
        "input_dim": int(input_dim),
        "message_edge_count": int(len(context)),
        "context_input_edge_count": int(len(context_raw)),
        "context_self_loops_removed": int(np.sum(context_raw[:, 0] == context_raw[:, 1])),
        "context_duplicate_edges_removed": int(
            len(context_raw[context_raw[:, 0] != context_raw[:, 1]]) - len(context)
        ),
        "train_pair_count": int(len(train)),
        "validation_pair_count": int(len(validation)),
        "test_pair_count": int(len(test)),
        "direction_message_labels": {
            "self": "W_self * h_v",
            "incoming": "mean of h_u for context edges u -> v",
            "outgoing": "mean of h_w for context edges v -> w",
        },
        "message_graph_source": "context_edges only; validation/test pairs never added",
        "decoder": "dot(source_projection(h_u), target_projection(h_v))/sqrt(hidden_dim)+bias",
        "decoder_is_ordered": True,
        "num_encoder_layers": 2,
        "loss": "BCEWithLogits on train labels only",
        "selection_metric": "validation average precision",
        "selection_tie_break": "first hidden_grid entry, then earliest epoch",
        "test_prediction_passes": 1,
        "max_epochs": max_epochs,
        "patience": patience,
        "gradient_clip_norm": 5.0,
        "decoder_batch_size": batch_size,
        "selected_config": {
            **model_init,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
        },
        "best_validation_ap": selected_ap,
        "best_epoch": int(selected_trial["best_epoch"]),
        "trials": trials,
        "limitations": [
            "Static graph snapshot; results do not establish future-edge forecasting.",
            "Transductive node features and context graph must be constructed without held-out labels.",
            "No validation/test edge is added by this function; caller supplies the permitted context graph.",
        ],
    }
    # Checkpoint chứa trọng số/model_init; khi replay dựng lại operators từ đúng context.
    # Chưa có thí nghiệm node mới ngoài cohort nên không suy rộng sang unseen-node prediction.
    checkpoint = {
        "format_version": 1,
        "model_class": "DirectedSAGE",
        "model_init": model_init,
        "model_state_dict": selected_state,
        "best_epoch": int(selected_trial["best_epoch"]),
        "best_validation_ap": selected_ap,
        "seed": seed,
        "num_nodes": int(n_nodes),
        "context_edge_count": int(len(context)),
    }
    return {
        "validation": selected_validation,
        "test": test_scores,
        "metadata": metadata,
        "checkpoint": checkpoint,
    }



# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: embedding_models.py
# SHA256 nguồn: 87dd27f1054bda7da5e6cbbe49e0f41282801f17a008307d82e79b09877294a5
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# """Học Node2Vec và tổng hợp SBERT cho văn bản dài, dùng trong lần chạy giữa kỳ.
# 
# Node2Vec dùng bước đi bậc hai với p/q, tối ưu Skip-Gram negative sampling.
# SBERT chia theo token rồi lấy trung bình có trọng số theo số token mỗi đoạn.
# """
# import hashlib
# import json
# import time
# from pathlib import Path
# 
# import numpy as np
# import torch
# from sklearn.preprocessing import normalize
# from sentence_transformers import SentenceTransformer
# 
# # [THAY ĐỔI 01 | so với ZIP gốc | có thể làm thay đổi kết quả]
# # Tách phần tạo embedding sang module này. Bản gốc đã có Node2Vec và SBERT;
# # bản sửa thêm bước đi bậc hai p/q và tổng hợp văn bản dài theo từng đoạn.
# # Các ghi chú THAY ĐỔI được bổ sung sau lần chạy; bản thân chú thích không đổi phép tính.
# PIPELINE_VERSION = 'node2vec-p1-q05-sbert-chunk240-v1'
# SBERT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# # [THAY ĐỔI 02] Cố định revision để tải đúng một phiên bản trọng số/tokenizer.
# SBERT_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
# CHUNK_TOKENS = 240
# # p=1, q=0.5 là cấu hình thêm mới; các tham số walk/SGNS bên dưới giữ như bản gốc.
# NODE2VEC_CONFIG = dict(p=1.0, q=0.5, walks_per_node=10, walk_length=20,
#                       window_size=5, epochs=5, batch_size=4096, learning_rate=0.02,
#                       negative_samples_per_positive=1)
# 
# 
# def transition_probabilities(previous, candidates, neighbors, p, q):
#     """Trọng số Node2Vec: quay lại 1/p, gần nút trước 1, đi xa 1/q."""
#     # [THAY ĐỔI 03 | có thể làm thay đổi kết quả]
#     # Bản gốc chọn đều trong các hàng xóm. Từ bước thứ hai, bản này xét nút
#     # trước đó: quay lại/gần/xa có trọng số 1, 1, 2 khi p=1 và q=0.5.
#     # Chuẩn hóa tổng trọng số thành xác suất rồi mới lấy mẫu nút tiếp theo.
#     weights = np.array([1 / p if node == previous else
#                         1.0 if node in neighbors[previous] else 1 / q
#                         for node in candidates], dtype=np.float64)
#     return weights / weights.sum()
# 
# 
# class SkipGram(torch.nn.Module):
#     """Một bảng embedding dùng chung cho nút trung tâm và ngữ cảnh."""
#     def __init__(self, n, dimensions):
#         super().__init__()
#         self.emb = torch.nn.Embedding(n, dimensions)
#         torch.nn.init.uniform_(self.emb.weight, -0.5 / dimensions, 0.5 / dimensions)
# 
#     def forward(self, center, positive, negative):
#         z = self.emb(center)
#         pos = (z * self.emb(positive)).sum(dim=-1)
#         neg = (z * self.emb(negative)).sum(dim=-1)
#         return (-torch.nn.functional.logsigmoid(pos) -
#                 torch.nn.functional.logsigmoid(-neg)).mean()
# 
# 
# def train_node2vec(neighbors, dimensions, seed, log):
#     """Tạo walk trên đồ thị ngữ cảnh, sinh cặp cửa sổ và fit embedding trên CPU."""
#     config = NODE2VEC_CONFIG.copy()
#     n = len(neighbors)
#     rng = np.random.default_rng(seed)
#     # [THAY ĐỔI 04 | tính tái lập]
#     # Bản gốc chưa cố định RNG của PyTorch. Đặt seed và chế độ xác định trên CPU;
#     # sắp xếp hàng xóm để cùng seed dùng cùng thứ tự ứng viên trong môi trường này.
#     # Cố định seed không có nghĩa điểm số sẽ giống lần chạy bản gốc chưa cố định seed.
#     torch.manual_seed(seed)
#     torch.use_deterministic_algorithms(True)
#     lists = [np.array(sorted(items), dtype=np.int32) for items in neighbors]
#     walks = np.full((config['walks_per_node'] * n, config['walk_length']), -1, np.int32)
#     start = time.perf_counter()
#     row = 0
#     for _ in range(config['walks_per_node']):
#         for node in range(n):
#             walks[row, 0] = node
#             previous, current = None, node
#             for step in range(1, config['walk_length']):
#                 candidates = lists[current]
#                 if not len(candidates):
#                     break
#                 probability = None if previous is None else transition_probabilities(
#                     previous, candidates, neighbors, config['p'], config['q'])
#                 next_node = int(rng.choice(candidates, p=probability))
#                 walks[row, step] = next_node
#                 previous, current = current, next_node
#             row += 1
#     # Sinh hai hướng của từng cặp ngữ cảnh; không tạo nhãn classifier ở đây.
#     centers, contexts = [], []
#     for offset in range(1, config['window_size'] + 1):
#         a, b = walks[:, :-offset].ravel(), walks[:, offset:].ravel()
#         mask = (a >= 0) & (b >= 0)
#         a, b = a[mask], b[mask]
#         centers.extend([a, b])
#         contexts.extend([b, a])
#     u, v = np.concatenate(centers), np.concatenate(contexts)
#     if not len(u):
#         raise ValueError('No walk context pairs are available')
#     negatives = rng.integers(0, n, size=len(u), dtype=np.int32)
#     center_tensor = torch.from_numpy(u).long()
#     context_tensor = torch.from_numpy(v).long()
#     negative_tensor = torch.from_numpy(negatives).long()
#     # Cố định cả RNG dùng để xáo trộn thứ tự các mẫu huấn luyện mỗi epoch.
#     generator = torch.Generator().manual_seed(seed)
#     model = SkipGram(n, dimensions)
#     optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
#     log(f'  Node2Vec p={config["p"]}, q={config["q"]}: {len(u):,} context pairs')
#     losses = []
#     model.train()
#     for epoch in range(config['epochs']):
#         total = 0.0
#         # [THAY ĐỔI 05 | tối ưu tốc độ, giữ thứ tự mẫu]
#         # Seed 42 đã chạy bằng DataLoader; seed 43/44 dùng cách lấy lô bên dưới.
#         # Kiểm tra tương đương thứ tự mẫu đã có trong test_pipeline.py;
#         # không dùng thời gian giữa các seed để kết luận phương pháp nào nhanh hơn.
#         # Tương đương thứ tự DataLoader shuffle=True nhưng lấy lô bằng chỉ số
#         # tensor, tránh tạo hàng triệu tensor vô hướng và collate bằng Python.
#         for index in shuffled_batch_indices(len(u), config['batch_size'], generator):
#             center, positive, negative = center_tensor[index], context_tensor[index], negative_tensor[index]
#             optimizer.zero_grad(set_to_none=True)
#             loss = model(center, positive, negative)
#             loss.backward()
#             optimizer.step()
#             total += float(loss.detach()) * len(center)
#         losses.append(total / len(u))
#         log(f'  Node2Vec epoch {epoch + 1}/{config["epochs"]}: loss={losses[-1]:.6f}')
#     embedding = normalize(model.emb.weight.detach().numpy()).astype(np.float32)
#     metadata = {**config, 'dimensions': dimensions, 'context_pairs': len(u),
#                 'epoch_losses': losses, 'training_seconds': time.perf_counter() - start,
#                 'seed': seed, 'implementation': 'second-order walks and tied-embedding SGNS in PyTorch',
#                 'negative_sampling_distribution': 'uniform over fixed node cohort', 'device': 'cpu'}
#     return embedding, metadata, model.state_dict()
# 
# 
# def shuffled_batch_indices(n, batch_size, generator):
#     """Giữ đúng thứ tự RNG của DataLoader num_workers=0 và RandomSampler."""
#     # [THAY ĐỔI 05] Giữ cả lần rút base_seed và hoán vị dư để RNG không lệch
#     # giữa các epoch so với DataLoader đã dùng ở seed 42.
#     torch.empty((), dtype=torch.int64).random_(generator=generator)  # base_seed
#     order = torch.randperm(n, generator=generator)
#     for start in range(0, n, batch_size):
#         yield order[start:start + batch_size]
#     torch.randperm(n, generator=generator)  # RandomSampler lấy thêm hoán vị cho phần dư 0
# 
# 
# def build_sbert_embeddings(texts, cache_dir, log):
#     """Cache không phụ thuộc seed vì chỉ dùng văn bản cố định, không dùng nhãn cạnh."""
#     cache_dir = Path(cache_dir)
#     cache_dir.mkdir(parents=True, exist_ok=True)
#     # [THAY ĐỔI 06 | cache]
#     # Khóa cache gồm mô hình, revision, độ dài đoạn và toàn bộ văn bản đúng thứ tự.
#     # Có thể dùng lại SBERT giữa các seed vì encoder không học từ nhãn cạnh.
#     digest = hashlib.sha256((SBERT_MODEL + SBERT_REVISION + str(CHUNK_TOKENS)).encode())
#     for text in texts:
#         encoded = text.encode('utf-8')
#         digest.update(len(encoded).to_bytes(8, 'little'))
#         digest.update(encoded)
#     cache_file = cache_dir / f'sbert_users_{digest.hexdigest()}.npz'
#     if cache_file.is_file():
#         with np.load(cache_file) as saved:
#             values = saved['embedding']
#             metadata = json.loads(str(saved['metadata']))
#         metadata['cache_hit'] = True
#         log('  SBERT: dùng lại vector đã tính trên cùng văn bản và revision')
#         return values, metadata
#     start = time.perf_counter()
#     log('  SBERT: tải mô hình đã cố định revision và chia văn bản thành đoạn')
#     model = SentenceTransformer(SBERT_MODEL, revision=SBERT_REVISION,
#                                cache_folder=str(cache_dir / 'huggingface'), device='cpu')
#     chunks, owners, weights = [], [], []
#     max_tokens = 0
#     # [THAY ĐỔI 07 | có thể làm thay đổi kết quả]
#     # Bản gốc đưa cả combined_text vào encode(), phần vượt giới hạn bị cắt.
#     # Bản sửa chia văn bản đã chuẩn bị thành đoạn 240 token rồi encode từng đoạn;
#     # giới hạn 10.000 ký tự/user vẫn được áp dụng ở bước chuẩn bị văn bản.
#     for node, text in enumerate(texts):
#         token_ids = model.tokenizer.encode(text, add_special_tokens=False, truncation=False)
#         max_tokens = max(max_tokens, len(token_ids))
#         if not token_ids:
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
