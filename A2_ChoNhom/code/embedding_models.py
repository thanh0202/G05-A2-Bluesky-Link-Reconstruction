#!/usr/bin/env python3
"""Hai cách học thông tin từ đồ thị: DirectedWalk và GraphSAGE.
Đọc file này sau khi đã hiểu run_seed; hai mô hình chỉ nhìn đồ thị context."""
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

def _integer(value: Any, name: str, minimum: int) -> int:
    """Reject fractional configuration values rather than silently truncate."""
    try:
        result = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result != value or result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result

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

    return np.unique(edges.astype(np.int64), axis=0), original_count

def _has_outgoing_edge(codes: np.ndarray, sources: np.ndarray,
                       targets: np.ndarray, n: int) -> np.ndarray:
    queries = sources * np.int64(n) + targets
    positions = np.searchsorted(codes, queries)
    safe_positions = np.minimum(positions, len(codes) - 1)
    return (positions < len(codes)) & (codes[safe_positions] == queries)

# [LOGIC: TẠO CÁC ĐƯỜNG ĐI TRONG MẠNG]
# Vào: cạnh context, số node và tham số walk; không có cạnh/nhãn test.
# Làm: từ mỗi node, chọn liên tiếp một cạnh đi RA thật sự đang nhìn thấy.
# Vì sao: các node thường xuất hiện gần nhau trên đường đi tạo tín hiệu cấu trúc.
# Ra: bảng walk (n * walks_per_node, walk_length) và bậc ra của từng node.
# [GIỮA KỲ - CODE CŨ] Tính xác suất bước đi từ danh sách hàng xóm vô hướng.
# Nguồn: Midterm1 (1), code/embedding_models.py dòng 37–40.
#     weights = np.array([1 / p if node == previous else
#                         1.0 if node in neighbors[previous] else 1 / q
#                         for node in candidates], dtype=np.float64)
#     return weights / weights.sum()
# [SAU GÓP Ý] _draw_walks chỉ lấy ứng viên từ cạnh ra của context.
# Trường hợp kề với node trước được xác định bằng cạnh có hướng từ node trước tới ứng viên.
def _draw_walks(edges: np.ndarray, n: int, rng: np.random.Generator,
                walks_per_node: int, walk_length: int, p: float,
                q: float) -> tuple[np.ndarray, np.ndarray]:

    degrees = np.bincount(edges[:, 0], minlength=n)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(degrees, out=offsets[1:])
    # -1 là vị trí chưa đi tới; khi hết cạnh ra thì dừng, không coi -1 là node thật.
    walks = np.full((n * walks_per_node, walk_length), -1, dtype=np.int32)
    if n == 0 or walks_per_node == 0:
        return walks, degrees

    walks[:, 0] = np.concatenate([rng.permutation(n) for _ in range(walks_per_node)])
    if not len(edges):
        return walks, degrees
    codes = edges[:, 0] * np.int64(n) + edges[:, 1]
    return_weight, outward_weight = 1.0 / p, 1.0 / q
    maximum_weight = max(return_weight, 1.0, outward_weight)

    for step in range(1, walk_length):
        current = walks[:, step - 1]
        active = np.flatnonzero(current >= 0)
        active = active[degrees[current[active]] > 0]
        if not len(active):
            break
        if step == 1:

            slots = offsets[current[active]] + rng.integers(degrees[current[active]])
            walks[active, step] = edges[slots, 1]
            continue

        pending = active

        for _ in range(64):
            slots = offsets[current[pending]] + rng.integers(degrees[current[pending]])
            candidates = edges[slots, 1]
            previous = walks[pending, step - 2]
            adjacent = _has_outgoing_edge(codes, previous, candidates, n)
            weights = np.where(adjacent, 1.0, outward_weight)

            weights[candidates == previous] = return_weight
            accepted = rng.random(len(pending)) < weights / maximum_weight
            walks[pending[accepted], step] = candidates[accepted]
            pending = pending[~accepted]
            if not len(pending):
                break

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

                weights = weights / np.max(weights)
                walks[rows, step] = rng.choice(
                    candidates, size=len(rows), p=weights / weights.sum()
                )
    return walks, degrees

# [LOGIC: ĐỔI ĐƯỜNG ĐI THÀNH CÁC VÍ DỤ HỌC VECTOR]
# Vào: bảng walk; làm: ghép center với node xuất hiện SAU nó trên cùng walk.
# Ví dụ walk A→B→C có thể tạo cặp A,B và A,C trong cửa sổ cho phép.
# Giữ thứ tự để không tự thêm cặp ngược B,A; bỏ mọi vị trí -1.
# Ra: hai mảng ID cùng chiều dài: centers[i] đi cùng targets[i].
# [GIỮA KỲ - CODE CŨ] Sinh cặp từ cửa sổ trên walk.
# Nguồn: Midterm1 (1), code/embedding_models.py dòng 88–95.
#     centers, contexts = [], []
#     for offset in range(1, config['window_size'] + 1):
#         a, b = walks[:, :-offset].ravel(), walks[:, offset:].ravel()
#         mask = (a >= 0) & (b >= 0)
#         a, b = a[mask], b[mask]
#         centers.extend([a, b])
#         contexts.extend([b, a])
#     u, v = np.concatenate(centers), np.concatenate(contexts)
# [SAU GÓP Ý] _forward_pairs chỉ ghép vị trí hiện tại với vị trí ở sau trên walk. Cặp đảo không được thêm tự động.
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

def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(lengths, np.finfo(np.float32).tiny)).astype(np.float32)

# [LOGIC: HỌC HAI BẢNG VECTOR CỦA ĐỒ THỊ]
# Vào: context_edges (m,2), n và seed; không dùng văn bản/nhãn validation/test.
# Làm: sinh walk → tạo cặp đi tiếp → học SGNS trên hai vai trò source/target.
# Vì sao: u→v cần vai trò nguồn của u và vai trò đích của v để giữ thông tin hướng.
# Ra: source_vectors, target_vectors đều (n,32) mặc định; kèm metadata/checkpoint.
# Noise SGNS là ngữ cảnh nhiễu học vector, KHÁC mẫu âm follow dùng chấm mô hình.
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

    rng = np.random.default_rng(seed)
    torch.set_num_threads(jobs)
    torch_generator = torch.Generator(device="cpu")
    torch_generator.manual_seed(seed % (2**64))

    walks, out_degrees = _draw_walks(edges, n, rng, walks_per_node, walk_length, p, q)
    centers, targets = _forward_pairs(walks, window)
    center_counts = np.bincount(centers, minlength=n)
    target_counts = np.bincount(targets, minlength=n)
    pair_count = int(len(centers))

    # Mỗi bảng có n hàng: cùng một tài khoản có vector nguồn và vector đích riêng.
    # [GIỮA KỲ - CODE CŨ] Skip-Gram dùng một bảng embedding cho cả hai vai trò.
    # Nguồn: Midterm1 (1), code/embedding_models.py dòng 43–55.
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
    # [SAU GÓP Ý] DirectedWalk dùng hai bảng source/target. Vai trò nguồn và đích của cùng một node có vector riêng.
    source = nn.Embedding(n, dimensions, device="cpu")
    target = nn.Embedding(n, dimensions, device="cpu")
    with torch.no_grad():
        source.weight.uniform_(-0.5 / dimensions, 0.5 / dimensions, generator=torch_generator)
        target.weight.uniform_(-0.5 / dimensions, 0.5 / dimensions, generator=torch_generator)
    initial_source = source.weight.detach().clone()
    initial_target = target.weight.detach().clone()

    batch_size = 32768
    learning_rate = 0.025
    losses: list[float] = []
    if pair_count and epochs:
        optimizer = torch.optim.Adam([source.weight, target.weight], lr=learning_rate)
        center_tensor = torch.from_numpy(centers)
        target_tensor = torch.from_numpy(targets)

        for _ in range(epochs):
            permutation = torch.randperm(pair_count, generator=torch_generator)
            epoch_loss = 0.0
            for start in range(0, pair_count, batch_size):
                indices = permutation[start:start + batch_size]
                center_ids = center_tensor[indices]
                target_ids = target_tensor[indices]

                # Lấy một target nhiễu cho mỗi cặp walk; có thể trùng target thật.
                # Không kiểm tra nhãn follow ở đây vì đây là mục tiêu SGNS, không phải sampler đánh giá.
                # [GIỮA KỲ - CODE CŨ] Lấy toàn bộ mẫu nhiễu SGNS trước vòng epoch.
                # Nguồn: Midterm1 (1), code/embedding_models.py dòng 98–101.
                #     negatives = rng.integers(0, n, size=len(u), dtype=np.int32)
                #     center_tensor = torch.from_numpy(u).long()
                #     context_tensor = torch.from_numpy(v).long()
                #     negative_tensor = torch.from_numpy(negatives).long()
                # [SAU GÓP Ý] DirectedWalk rút lại một target nhiễu cho mỗi cặp trong từng batch của từng epoch.
                negative_ids = torch.randint(n, (len(indices),), generator=torch_generator)
                source_batch = source(center_ids)
                positive_scores = (source_batch * target(target_ids)).sum(dim=1)
                negative_scores = (source_batch * target(negative_ids)).sum(dim=1)

                # Loss khuyến khích điểm cặp walk thật cao hơn và điểm cặp nhiễu thấp hơn.
                loss = -(F.logsigmoid(positive_scores) + F.logsigmoid(-negative_scores)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(indices)
            losses.append(epoch_loss / pair_count)
    with torch.no_grad():

        # Vai trò không có ví dụ walk dương giữ vector khởi tạo; chưa có bằng chứng cấu trúc đã học.
        source.weight[torch.from_numpy(center_counts == 0)] = initial_source[center_counts == 0]
        target.weight[torch.from_numpy(target_counts == 0)] = initial_target[target_counts == 0]

    # [GIỮA KỲ - CODE CŨ] Chuẩn hóa và trả một bảng vector chung.
    # Nguồn: Midterm1 (1), code/embedding_models.py dòng 126–131.
    #     embedding = normalize(model.emb.weight.detach().numpy()).astype(np.float32)
    #     metadata = {**config, 'dimensions': dimensions, 'context_pairs': len(u),
    #                 'epoch_losses': losses, 'training_seconds': time.perf_counter() - start,
    #                 'seed': seed, 'implementation': 'second-order walks and tied-embedding SGNS in PyTorch',
    #                 'negative_sampling_distribution': 'uniform over fixed node cohort', 'device': 'cpu'}
    #     return embedding, metadata, model.state_dict()
    # [SAU GÓP Ý] Chuẩn hóa hai bảng riêng và trả source_vectors, target_vectors cùng metadata và checkpoint.
    source_vectors = _normalize_rows(source.weight.detach().numpy())
    target_vectors = _normalize_rows(target.weight.detach().numpy())
    in_degrees = np.bincount(edges[:, 1], minlength=n)
    config = {
        "n": n, "seed": seed, "dimensions": dimensions, "jobs": jobs,
        "epochs": epochs, "walks_per_node": walks_per_node,
        "walk_length": walk_length, "window": window, "p": p, "q": q,
        "batch_size": batch_size, "learning_rate": learning_rate,
    }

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

    state: dict[str, Any] = {
        "source_embedding.weight": torch.from_numpy(source_vectors.copy()),
        "target_embedding.weight": torch.from_numpy(target_vectors.copy()),
        "config": config.copy(),
        "format": "directed_biased_walk_sgns_normalized_inference_v1",
    }
    return source_vectors, target_vectors, metadata, state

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

def _labels_array(labels: Any, n_pairs: int, name: str) -> np.ndarray:
    array = np.asarray(labels, dtype=np.float32)
    if array.ndim != 1 or array.shape[0] != n_pairs:
        raise ValueError(f"{name} must be one-dimensional with {n_pairs} entries.")
    if not np.isfinite(array).all() or not np.isin(array, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only binary labels 0 and 1.")
    return np.ascontiguousarray(array)

def _context_pairs(context_edges: Any, n_nodes: int) -> np.ndarray:
    edges = _pairs_array(context_edges, n_nodes, "context_edges")

    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)

# [LOGIC: CHUẨN BỊ PHÉP LẤY TRUNG BÌNH HÀNG XÓM CHO GNN]
# Vào: context_edges; làm: tạo hai ma trận sparse (n,n), tách chiều vào và ra.
# Với u→v, incoming giúp v nhận thông tin u; outgoing giúp u nhận thông tin v.
# Chia theo số hàng xóm để phép nhân ma trận cho ra TRUNG BÌNH, không chỉ tổng.
# Ra: operators dùng cho mọi lớp GNN; không thêm cạnh validation/test vào đây.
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

# [LOGIC: MỘT LỚP GNN]
# Vào: x (n,input_dim) và hai ma trận hàng xóm từ context.
# Làm: cộng ba phần có trọng số riêng: chính mình + trung bình vào + trung bình ra.
# Vì sao: người follow mình và người mình follow có vai trò khác nhau.
# Ra: một vector mới cho mỗi node, kích thước (n,output_dim).
# [BỔ SUNG SAU GÓP Ý] Baseline Directed GraphSAGE trên cùng đồ thị context.
# Tầng này gộp riêng thông tin của node, hàng xóm theo cạnh vào và theo cạnh ra.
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

        # Mỗi hàng kết quả là thông tin trung bình của hàng xóm, vẫn giữ đúng thứ tự node.
        incoming_mean = torch.sparse.mm(incoming, x)
        outgoing_mean = torch.sparse.mm(outgoing, x)
        return (
            self.self_linear(x)
            + self.incoming_linear(incoming_mean)
            + self.outgoing_linear(outgoing_mean)
        )

# [LOGIC: TỪ VECTOR NODE ĐẾN ĐIỂM CỦA MỘT CẶP CÓ HƯỚNG]
# Vào: vector node và context; encoder qua hai lớp để gộp thông tin lân cận.
# Ở bài này x có 386 chiều/node: SBERT 384 + hai chỉ số bậc; KHÔNG phải Fusion 74.
# Decoder lấy cặp (u,v), chiếu nguồn và đích riêng để điểm u→v có thể khác v→u.
# Ra: logits; bước dự đoán áp sigmoid để nhận điểm trong khoảng 0–1.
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

        self.source_projection = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.target_projection = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(()))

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

def _set_seed(seed: int, jobs: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(jobs)
    torch.use_deterministic_algorithms(True)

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

# [LOGIC: MỘT VÒNG CẬP NHẬT TRỌNG SỐ GNN]
# Vào: graph context, đặc trưng node, các cặp train và nhãn train.
# Làm: encode toàn context một lần, tính BCE trên các batch cặp rồi cập nhật Adam.
# Vì sao: chia batch decoder để giảm bộ nhớ; không phải lấy mẫu hàng xóm theo batch.
# Ra: loss train của epoch; validation được chấm riêng, không cập nhật trọng số ở đây.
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

    # Tích lũy gradient qua các batch decoder rồi truyền ngược về encoder một lần.
    decoder_input = embeddings.detach().requires_grad_(True)
    total_loss = 0.0
    for start in range(0, len(pairs), batch_size):
        stop = start + batch_size
        logits = model.decode(decoder_input, pairs[start:stop])

        loss = F.binary_cross_entropy_with_logits(
            logits, labels[start:stop], reduction="sum"
        ) / len(pairs)
        loss.backward()
        total_loss += float(loss.detach())
    if decoder_input.grad is None:
        raise RuntimeError("Training produced no embedding gradient.")

    embeddings.backward(decoder_input.grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return total_loss

# [LOGIC: HỌC, CHỌN VÀ CHẤM GNN ĐÚNG THỨ TỰ]
# Vào: x, context; cặp/nhãn train và validation; CHỈ cặp test, không có nhãn test.
# Làm: thử hidden 32/64, học theo BCE train, giữ epoch có AP validation tốt nhất.
# Vì sao: validation chọn checkpoint; test chỉ được chấm sau khi lựa chọn đã cố định.
# Ra: điểm validation/test theo đúng thứ tự cặp, metadata và checkpoint đã chọn.
# Batch 65.536 là batch CẶP ở decoder; đồ thị truyền thông tin vẫn là toàn context.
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

    operators = build_operators(n_nodes, context)
    train_tensor = torch.from_numpy(train)
    validation_tensor = torch.from_numpy(validation)
    test_tensor = torch.from_numpy(test)
    labels_tensor = torch.from_numpy(labels_train)

    dropout, learning_rate, weight_decay = 0.2, 1e-3, 1e-4
    batch_size = 65_536
    trials: list[dict[str, Any]] = []
    selected_state: dict[str, torch.Tensor] | None = None
    selected_validation: np.ndarray | None = None
    selected_trial: dict[str, Any] | None = None
    selected_ap = -math.inf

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

            # AP này chỉ chọn checkpoint; nhãn validation không tham gia bước optimizer.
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

        if best_ap > selected_ap:
            selected_ap = best_ap
            selected_trial = trial
            selected_state = best_state
            selected_validation = best_validation

    if selected_state is None or selected_validation is None or selected_trial is None:
        raise RuntimeError("No valid GNN checkpoint was selected.")
    model_init = {
        "input_dim": int(input_dim),
        "hidden_dim": int(selected_trial["hidden_dim"]),
        "dropout": dropout,
    }
    selected_model = DirectedSAGE(**model_init)
    selected_model.load_state_dict(selected_state)

    # Chỉ đến đây mới chấm test bằng checkpoint đã chọn; không đổi model theo kết quả test.
    test_scores = _predict_scores(
        selected_model, features, operators, test_tensor, batch_size
    )
    if not np.isfinite(test_scores).all():
        raise RuntimeError("GNN test prediction produced non-finite scores.")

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
