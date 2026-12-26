"""Rebuild the frozen encoders of CK4. Run before run_hard_ranking.py."""
import os
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch


ROOT = Path(os.environ.get("A2_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import run_pipeline as pipe
import run_directed_svd as ref
import run_xgb_gae as gae
from ranking_xgb_gae import prepare_ranking

REFS = ROOT / "results_reference" / "results"
TOP = ROOT / "results_final" / "top_k"
ASSETS = ROOT / "text_assets" / "results" / "seed42"


def read_inputs(seed):
    folder = REFS / f"seed{seed}"
    text_path = ASSETS / "models" / "text_embeddings.npy"
    manifest = json.loads((ROOT / "INPUT_MANIFEST.json").read_text(encoding="utf-8-sig"))
    checks = {r["path"]: r["sha256"] for r in manifest["files"]}
    if ref.sha256(text_path) != checks[text_path.relative_to(ROOT).as_posix()]:
        raise ValueError("Changed text vectors")
    text = np.load(text_path, allow_pickle=False).astype(np.float32)
    if list(ref.read_csv(folder / "prepared/nodes.csv")) != list(ref.read_csv(ASSETS / "prepared/nodes.csv")):
        raise ValueError("Wrong node order")
    ctx = ref.read_pairs(folder / "prepared/context_edges.csv")
    train = ref.read_pairs(folder / "train_pairs.csv", True)
    val = ref.read_pairs(folder / "validation_pairs.csv", True)
    observed = ref.read_pairs(folder / "prepared/edges_directed.csv")
    tests = {k: ref.read_pairs(folder / k / "test_pairs.csv", True) for k in ref.PROFILES}
    ref.validate_split(ref.pair_set(observed), ctx, train, val, tests)
    reserved = set()
    for split in (train, val, *tests.values()):
        reserved.update(ref.dyads(ref.pair_set(split)))
    # Giữ nguyên danh sách gốc và tập âm dùng để huấn luyện GAE của CK4.
    candidates = prepare_ranking(ref, pipe, folder, len(text), seed, ctx, train, val, reserved)
    expected = json.loads((TOP / "run_status.json").read_text(encoding="utf-8"))["verified_splits"]
    saved = next(r for r in expected if r["seed"] == seed)
    for profile, item in candidates.items():
        digest = hashlib.sha256(item["pairs"].tobytes() + item["labels"].tobytes()).hexdigest()
        if digest != saved["ranking_candidates_sha256"][profile]:
            raise ValueError("Candidate set changed")
    return folder, text, ctx, train, val, observed, candidates, reserved


def rebuild(seed, work):
    folder, text, ctx, train, val, observed, candidates, reserved = read_inputs(seed)
    n = len(text)
    print(f"Seed {seed}: reconstruct DirectedWalk", flush=True)
    source, target, _, _ = pipe.train_directed_walk(ctx, n, seed, jobs=4, epochs=5, walks_per_node=10)
    features = pipe.Features(n, ctx, source, target, text)
    x = np.column_stack((text, np.log1p(features.dout), np.log1p(features.din))).astype(np.float32)
    print(f"Seed {seed}: reconstruct GraphSAGE", flush=True)
    sage = pipe.fit_predict_gnn(x, ctx, train[:, :2], train[:, 2], val[:, :2], val[:, 2],
                                candidates["ratio10"]["pairs"], seed=seed, jobs=4,
                                max_epochs=100, patience=15, hidden_grid=(32, 64))
    # Lưu hai biểu diễn và bộ chiếu theo vai trò để chấm điểm theo từng lô.
    cp = sage["checkpoint"]
    model = pipe.DirectedSAGE(**cp["model_init"])
    model.load_state_dict(cp["model_state_dict"])
    model.eval()
    with torch.no_grad():
        z = model.encode(torch.from_numpy(x), **pipe.build_operators(n, ctx))
    torch.save({**cp["model_state_dict"], "_encoded": z}, work / f"sage{seed}.pt")
    print(f"Seed {seed}: reconstruct Directed GAE", flush=True)
    roles, _, check = gae.train_gae(ctx, reserved, val, n, seed, 180)
    old = next(r for r in ref.read_csv(TOP / "gae_checkpoints.csv") if int(r["seed"]) == seed)
    if int(old["best_epoch"]) != check["best_epoch"]:
        raise ValueError("Unexpected GAE checkpoint")
    # Đảo chiều context đã bị chặn vì có một hướng quan sát. Lưu thêm âm lấy mẫu của GAE.
    _, _, absent = gae.reconstruction_pairs(n, ctx, reserved, seed)
    np.savez(work / f"encoder{seed}.npz", source=source, target=target, left=roles[0],
             right=roles[1], gae_negatives=absent.T.numpy(), sage_hidden=cp["model_init"]["hidden_dim"])
    print(f"Seed {seed}: checkpoint GAE {check['best_epoch']}, GraphSAGE {sage['metadata']['best_epoch']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.sparse.check_sparse_tensor_invariants.enable()
    for seed in ref.SEEDS:
        if not (args.work / f"encoder{seed}.npz").exists():
            rebuild(seed, args.work)
