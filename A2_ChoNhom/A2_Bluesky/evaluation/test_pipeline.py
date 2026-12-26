#!/usr/bin/env python3
"""Kiểm thử chia dữ liệu, huấn luyện và đánh giá.

Chạy: python -m unittest discover -s evaluation -p test_pipeline.py -v
Đồ thị giả nhỏ có đáp án biết trước kiểm quy tắc và bắt lỗi rò rỉ.
Các kiểm thử này không thay thế lần chạy ba seed trên dữ liệu thật.
"""
from __future__ import annotations

import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import unittest
import numpy as np
import json
import tempfile
from types import SimpleNamespace
import joblib
import csv
import subprocess
import sys
# Các tiến trình kiểm thử con cũng phải dùng cùng thư mục đánh giá.
EVALUATION_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(EVALUATION_DIR), str(EVALUATION_DIR.parent / "models")]

from run_pipeline import build_profiles, assert_robust_protocol, build_ranking_candidates, evaluate_ranking, validate_seeds, ensure_separate_output, validate_training_args
from summarize_results import run_positive_audit as positive_run, run_threshold_audit as threshold_run, compute_positive_features, define_difficulty, build_group_blocks, proposal_csv_bytes, proposal_derive_errors, export_proposal, select_thresholds, measure
from verify_results import verify_positive as positive_verify, verify_proposal, verify_core, verify_seed_coverage, verify_aggregate_tables, resolve_source_path

# [SAU GÓP Ý / KIỂM THỬ TRONG CẤU TRÚC SÁU FILE]
# Giữ 56 trường hợp kiểm thử đã có; chỉ chuyển import sang sáu file hiện tại.
# Ba fixture riêng được đặt tên rõ để không ghi đè nhau khi ở chung một file.
# Các chuỗi subprocess -O kiểm bảo vệ assertion của verify_results.py hiện tại.
# Mã test_pipeline.py gốc giữa kỳ được lưu đầy đủ bằng chú thích ở cuối tệp.



# ==================== 1. HỒI QUY BƯỚC PHÂN TÍCH VÀ GUARD -O ====================
# """Hồi quy lỗi coverage và bảo vệ output của hai bước phân tích sau train."""


# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
class PostprocessChecks(unittest.TestCase):
    def test_positive_audit_must_cover_all_source_seeds(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';audit=root/'audit';source.mkdir();audit.mkdir()
            (source/'run_status.json').write_text(json.dumps({'completed':True,'seeds':[42,43]}))
            (audit/'run_status.json').write_text(json.dumps({'completed':True,'seeds':[42]}))
            with self.assertRaisesRegex(ValueError,'all seeds'):positive_verify(source,audit)

    def test_missing_positive_seed_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';audit=root/'audit';source.mkdir();audit.mkdir()
            for p in (source,audit):(p/'run_status.json').write_text(json.dumps({'completed':True,'seeds':[42]}))
            with self.assertRaisesRegex(ValueError,'seed directories'):positive_verify(source,audit)

    def test_nested_source_outputs_rejected_before_reading_missing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'results';source.mkdir()
            for runner in (positive_run,threshold_run):
                target=source/'new'
                with self.assertRaisesRegex(ValueError,'separate from source'):runner(source,target)
                self.assertFalse(target.exists())

    def test_postprocessing_verifiers_refuse_optimized_python(self):
        code_dir=EVALUATION_DIR
        for function in ('verify_positive','verify_threshold'):
            command=f"import verify_results; verify_results.{function}('does_not_exist','also_missing')"
            p=subprocess.run([sys.executable,'-O','-c',command],cwd=code_dir,capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('Verification requires assertions',p.stderr)
            self.assertNotIn('FileNotFoundError',p.stderr)


# ==================== 2. DƯƠNG KHÓ, ÂM ĐẢO CHIỀU VÀ PHÂN NHÓM ====================
# KIỂM THỬ NHỎ CHO PHÂN TÍCH DƯƠNG-ÂM; KHÔNG CHẠY LẠI THỰC NGHIỆM.
# Lệnh: python -m unittest discover -s evaluation -p "test_positive_stress.py" -v
# Các đồ thị/văn bản giả nhỏ giúp biết quy tắc nhóm và nhãn có đúng hay không.
# Các kiểm thử tập trung vào ngưỡng TRAIN, chiều cạnh, partition, âm đảo chiều
# và việc từ chối đặc trưng điểm dự đoán làm tiêu chí chọn nhóm.


# Tạo bốn đặc trưng giả có kích thước khớp để kiểm quy tắc, không dùng dữ liệu người thật.
# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
def positive_test_fixture(cosine):
    n=len(cosine)
    return {'two_hop':np.arange(n)%2,'source_out_degree':np.ones(n,int),
            'target_in_degree':np.ones(n,int),'cosine':np.array(cosine,float)}


class PositiveStressTests(unittest.TestCase):
    # Đổi phân bố test mà ngưỡng vẫn giữ nguyên: bắt lỗi vô tình dùng test để chọn Q25/Q75.
    def test_train_thresholds_do_not_depend_on_test_distribution(self):
        train=positive_test_fixture([.1,.3,.5,.7,.9])
        _,a=define_difficulty(train,positive_test_fixture([.01,.99]))
        _,b=define_difficulty(train,positive_test_fixture([-.5,-.1,.2]))
        self.assertEqual(a,b)
        self.assertAlmostEqual(a['semantic_q25_from_train_positive'],.3)
        self.assertAlmostEqual(a['semantic_q75_from_train_positive'],.7)

    # Kiểm low/mid/high phủ đủ, không giao nhau, kể cả trường hợp Q25 bằng Q75.
    def test_partitions_and_tied_train_quantiles(self):
        masks,_=define_difficulty(positive_test_fixture([.5,.5,.5]),positive_test_fixture([.1,.5,.6]))
        np.testing.assert_array_equal(sum(masks[k].astype(int) for k in
          ('semantic_low_q25','semantic_mid_q25_q75','semantic_high_q75')),np.ones(3))
        np.testing.assert_array_equal(masks['semantic_low_q25'],[True,True,False])
        np.testing.assert_array_equal(masks['all'],[True,True,True])

    # Đưa model_score vào đặc trưng phải bị từ chối; ngăn chọn nhóm theo đáp án model test.
    def test_group_definition_rejects_scores_or_bad_features(self):
        train=positive_test_fixture([.1,.3]); test=positive_test_fixture([.1,.9]);test['model_score']=np.array([0.,1.])
        with self.assertRaises(ValueError):define_difficulty(train,test)
        with self.assertRaises(ValueError):define_difficulty(positive_test_fixture([]),positive_test_fixture([.5]))

    # Kiểm hai nhóm weak-warm/weak-cold không chồng và hợp lại đúng nhóm both_weak.
    def test_weak_warm_and_cold_form_disjoint_partition(self):
        train=positive_test_fixture([.1,.3,.5,.7])
        test=positive_test_fixture([.1,.9,.1,.1])
        test['source_out_degree'][0]=0
        masks,_=define_difficulty(train,test)
        np.testing.assert_array_equal(masks['both_weak_warm'] | masks['both_weak_cold'],masks['both_weak'])
        self.assertFalse(np.any(masks['both_weak_warm'] & masks['both_weak_cold']))
        self.assertTrue(masks['both_weak_cold'][0])

    # Một đường 0->1->2 tạo hai bước cho 0->2 nhưng không cho 2->0.
    def test_context_features_are_directional(self):
        context=np.array([[0,1],[1,2],[3,1]])
        text=np.eye(4,dtype=np.float32)
        result=compute_positive_features(context,np.array([[0,2],[2,0]]),text)
        np.testing.assert_array_equal(result['two_hop'],[1,0])
        np.testing.assert_array_equal(result['source_out_degree'],[1,0])
        np.testing.assert_array_equal(result['target_in_degree'],[1,0])

    # Kiểm 1:1, giữ hai chiều thật đều dương; chỉ thêm chiều đảo không tồn tại làm âm.
    def test_balanced_blocks_and_reverse_negatives_keep_truth(self):
        positives=np.array([[0,1],[1,0],[2,3]])
        observed=set(map(tuple,positives.tolist()))
        matching={(0,1):(0,4),(1,0):(1,5),(2,3):(2,4)}
        mask=np.array([True,True,True])
        pairs,y=build_group_blocks(positives,mask,matching,observed,'balanced_matched')
        self.assertEqual(len(pairs),6);self.assertEqual(int(y.sum()),3)
        pairs,y=build_group_blocks(positives,mask,matching,observed,'matched_plus_reverse')
        self.assertEqual(len(pairs),7);self.assertEqual(int(y.sum()),3)
        self.assertIn((3,2),set(map(tuple,pairs[y==0].tolist())))
        self.assertNotIn((1,0),set(map(tuple,pairs[y==0].tolist())))

    # Bắt matching sai nguồn/đã có cạnh và tên protocol không được hỗ trợ.
    def test_invalid_negative_matching_and_unknown_scheme_rejected(self):
        p=np.array([[0,1]]);mask=np.array([True]);observed={(0,1)}
        with self.assertRaises(ValueError):build_group_blocks(p,mask,{(0,1):(1,0)},observed,'balanced_matched')
        with self.assertRaises(ValueError):build_group_blocks(p,mask,{(0,1):(0,2)},observed,'bad')


# ==================== 3. BẢNG RQ, FEATURE IMPORTANCE VÀ PROVENANCE ====================
# """Kiểm tra bằng chứng proposal: sai bảng/hash/coverage phải được phát hiện."""




# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
def proposal_test_fixture(root):
    results, positive = root / "results", root / "positive"
    results.mkdir(); positive.mkdir()
    status = {"completed": True, "seeds": [42, 43]}
    for path in (results, positive):
        (path / "run_status.json").write_text(json.dumps(status), encoding="utf-8")
    models = ("Fusion_RF", "Structural_RF", "Structure_DirectedWalk_RF", "Structure_Text_RF")
    main = [{"profile": profile, "model": model, "n_seeds": 2,
        "average_precision_mean": .6, "roc_auc_mean": .61, "f1_mean": .62}
        for profile in ("random", "joint_matched") for model in models]
    (results / "metrics_summary.csv").write_bytes(proposal_csv_bytes(main))
    sparse = [{"group": group, "scheme": scheme, "model": model, "n_seeds": 2,
        "average_precision_mean": .6, "roc_auc_mean": .61, "f1_mean": .62}
        for group in ("structure_no_twohop", "both_weak")
        for scheme in ("balanced_matched", "matched_plus_reverse") for model in models]
    (positive / "metrics_summary.csv").write_bytes(proposal_csv_bytes(sparse))
    for seed in (42, 43):
        folder = results / f"seed{seed}"; (folder / "joint_matched").mkdir(parents=True)
        saved = {"learned": {"Fusion_RF": {"model": SimpleNamespace(feature_importances_=np.ones(74) / 74)}},
                 "thresholds": {"Fusion_RF": .5}}
        joblib.dump(saved, folder / "classifiers.joblib")
        pred = [{"u": 0, "v": 1, "label": 1, "Fusion_RF": .2, "Directed_TwoHop": 0, "Text_SBERT": .1},
                {"u": 1, "v": 2, "label": 0, "Fusion_RF": .8, "Directed_TwoHop": 3, "Text_SBERT": .9}]
        (folder / "joint_matched/test_predictions.csv").write_bytes(proposal_csv_bytes(pred))
        metrics = [{"model": "Fusion_RF", "split": "test", "threshold_from_validation": .5,
                    "true_positive": 0, "false_positive": 1, "true_negative": 0, "false_negative": 1}]
        (folder / "joint_matched/metrics.csv").write_bytes(proposal_csv_bytes(metrics))
    return results, positive, root / "export"


class ProposalExportsChecks(unittest.TestCase):
    def test_round_trip_preserves_sources_and_recomputes_ten_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            results, positive, output = proposal_test_fixture(Path(temp))
            provenance = export_proposal(results, positive, output)
            checked = verify_proposal(results, positive, output)
            self.assertTrue(provenance["all_source_hashes_unchanged"])
            self.assertEqual(checked["derived_files_recomputed"], 10)
            self.assertEqual(len((output / "error_examples_selected.csv").read_text(encoding="utf-8-sig").splitlines()), 5)

    def test_modified_derived_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            results, positive, output = proposal_test_fixture(Path(temp)); export_proposal(results, positive, output)
            (output / "importance_top8.csv").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Derived output differs"):
                verify_proposal(results, positive, output)

    def test_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            results, positive, output = proposal_test_fixture(Path(temp)); export_proposal(results, positive, output)
            with (results / "metrics_summary.csv").open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "Source hashes differ"):
                verify_proposal(results, positive, output)

    def test_missing_seed_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            results, positive, output = proposal_test_fixture(Path(temp))
            (results / "seed43").rename(results / "missing43")
            with self.assertRaisesRegex(ValueError, "seed directories"):
                export_proposal(results, positive, output)
            self.assertFalse(output.exists())

    def test_confusion_mismatch_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temp:
            results, positive, output = proposal_test_fixture(Path(temp))
            path = results / "seed42/joint_matched/metrics.csv"
            path.write_text(path.read_text(encoding="utf-8-sig").replace("0,1,0,1", "0,0,0,1"), encoding="utf-8-sig")
            with self.assertRaisesRegex(ValueError, "confusion matrix"):
                export_proposal(results, positive, output)
            self.assertFalse(output.exists())

    def test_nested_output_is_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"; source.mkdir()
            with self.assertRaisesRegex(ValueError, "separate from source"):
                export_proposal(source, Path(temp) / "positive", source / "output")
            self.assertFalse((source / "output").exists())

    def test_empty_errors_still_have_schema_and_threshold_tie_is_positive(self):
        rows = [{"u": "0", "v": "1", "label": "1", "Fusion_RF": ".5",
                 "Directed_TwoHop": "0", "Text_SBERT": ".2"}]
        errors, selected, matrix = proposal_derive_errors(rows, .5, 42)
        self.assertEqual(errors, []); self.assertEqual(selected, [])
        self.assertEqual(matrix["true_positive"], 1)

    def test_duplicate_ordered_prediction_pairs_are_rejected(self):
        row = {"u": 0, "v": 1, "label": 1, "Fusion_RF": .5,
               "Directed_TwoHop": 0, "Text_SBERT": .2}
        with self.assertRaisesRegex(ValueError, "distinct"):
            proposal_derive_errors([row, row], .5, 42)


# ==================== 4. RANKING: CÔNG THỨC VÀ TẬP ỨNG VIÊN ====================
# KIỂM THỬ CÔNG THỨC RANKING VÀ TẬP ỨNG VIÊN.
# Lệnh: python -m unittest discover -s evaluation -p "test_robust_ranking.py" -v
# Dùng các query nhỏ có kết quả tính tay để kiểm MRR/P@K/Recall@K/nDCG.
# Kiểm tập ứng viên lồng nhau, hòa điểm, thiếu đích hợp lệ và cấm dùng lại
# mẫu âm đã học ở train/validation làm ứng viên test.
# """Ví dụ nhỏ có đáp án trước để kiểm tra xếp hạng và tập ứng viên."""




# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
class RankingChecks(unittest.TestCase):
    # Hai query có thứ hạng biết trước để so trực tiếp với MRR/P@K/Recall@K/nDCG tính tay.
    def test_metrics_manual_two_queries(self):
        labels = np.array([1, 0, 1, 0, 0, 1])
        scores = np.array([.9, .8, .7, .1, .8, .5])
        rows, mean = evaluate_ranking(labels, scores, [0, 0, 0, 0, 1, 1], ks=(1, 2))
        self.assertAlmostEqual(mean["mrr"], .75)
        self.assertAlmostEqual(mean["precision_at_1"], .5)
        self.assertAlmostEqual(mean["recall_at_1"], .25)
        self.assertAlmostEqual(mean["precision_at_2"], .5)
        self.assertAlmostEqual(mean["recall_at_2"], .75)
        self.assertAlmostEqual(rows[0]["ndcg_at_2"], 1 / (1 + 1 / np.log2(3)))
        self.assertAlmostEqual(rows[1]["ndcg_at_2"], 1 / np.log2(3))

    # Điểm xếp đúng hoàn toàn và đảo ngược giúp bắt lỗi chiều sắp xếp điểm.
    def test_perfect_and_reversed_scores(self):
        _, perfect = evaluate_ranking([0, 1, 0], [.1, .9, .2], [3, 3, 3], ks=(1, 3))
        _, reverse = evaluate_ranking([0, 1, 0], [.9, .1, .2], [3, 3, 3], ks=(1, 3))
        self.assertEqual(perfect["mrr"], 1.)
        self.assertEqual(perfect["recall_at_1"], 1.)
        self.assertAlmostEqual(reverse["mrr"], 1 / 3)
        self.assertEqual(reverse["recall_at_1"], 0.)
        self.assertEqual(reverse["recall_at_3"], 1.)

    # Điểm hòa giữ thứ tự đầu vào; khi query nhỏ hơn K, mẫu số Precision là min(K,n).
    def test_ties_use_fixed_input_order_and_small_query_denominator(self):
        _, first = evaluate_ranking([0, 1], [.5, .5], [7, 7], ks=(10,))
        _, second = evaluate_ranking([1, 0], [.5, .5], [7, 7], ks=(10,))
        self.assertEqual(first["mrr"], .5)
        self.assertEqual(second["mrr"], 1.)
        self.assertEqual(first["precision_at_10"], .5)
        self.assertEqual(first["recall_at_10"], 1.)

    # Tạo đồ thị giả có cạnh context/train/val/test và dyad đảo chiều để kiểm loại trừ.
    def graph(self):
        # Hai test dyad cùng block: chiều ngược 1->0 cũng là một âm bắt buộc.
        context = np.array([[0, 2], [3, 4]], np.int64)
        positives = {"train": np.array([[1, 3]], np.int64),
                     "validation": np.array([[2, 4]], np.int64),
                     "test": np.array([[0, 1], [1, 4]], np.int64)}
        edges = np.vstack([context, *positives.values()])
        return context, positives, edges

    # Kiểm bộ ít âm nằm trong bộ nhiều âm; chỉ âm đảo chiều test hợp lệ được giữ.
    def test_nested_candidates_reverse_and_exclusions(self):
        context, positives, edges = self.graph()
        profiles, meta = build_ranking_candidates(20, edges, context, positives, 42, ratios=(1, 3))
        small, large = profiles["ratio1"], profiles["ratio3"]
        small_set = set(map(tuple, small["pairs"].tolist()))
        large_set = set(map(tuple, large["pairs"].tolist()))
        self.assertTrue(small_set <= large_set)
        self.assertIn((1, 0), small_set)
        self.assertNotIn((0, 2), large_set)
        self.assertNotIn((2, 0), large_set)
        self.assertNotIn((1, 3), large_set)
        self.assertNotIn((3, 1), large_set)
        self.assertTrue(all(u != v for u, v in large_set))
        self.assertEqual(len(large_set), len(large["pairs"]))
        observed = set(map(tuple, edges.tolist()))
        self.assertTrue(all(tuple(p) not in observed for p in large["pairs"][large["labels"] == 0]))
        self.assertEqual(set(map(tuple, large["pairs"][large["labels"] == 1].tolist())),
                         set(map(tuple, positives["test"].tolist())))
        self.assertEqual(meta["n_queries"], 2)

    # Cùng seed giữ nguyên tập ứng viên dù bổ sung tỷ lệ đánh giá khác.
    def test_repeatable_and_prefix_invariant_under_extra_ratio(self):
        context, positives, edges = self.graph()
        first, _ = build_ranking_candidates(20, edges, context, positives, 42, ratios=(1, 3))
        again, _ = build_ranking_candidates(20, edges, context, positives, 42, ratios=(3, 1, 5))
        for name in first:
            for key in first[name]:
                np.testing.assert_array_equal(first[name][key], again[name][key])

    # Thiếu đích hợp lệ phải ghi thiếu mẫu, không lặp ứng viên để đạt tỷ lệ yêu cầu.
    def test_shortfall_is_logged_without_repeating_candidates(self):
        context, positives, edges = self.graph()
        profiles, meta = build_ranking_candidates(5, edges, context, positives, 42, ratios=(100,))
        records = profiles["ratio100"]
        self.assertTrue(any(row["shortfall"] > 0 for row in meta["query_stats"]))
        self.assertEqual(len(set(map(tuple, records["pairs"].tolist()))), len(records["pairs"]))

    # Bắt lỗi dùng lại mẫu âm từng học/chọn cấu hình trong ứng viên test, kể cả chiều ngược.
    def test_forbidden_sampled_training_negative_dyads_are_excluded(self):
        context, positives, edges = self.graph()
        forbidden = np.array([[7, 0], [1, 6], [1, 3]], np.int64)
        profiles, meta = build_ranking_candidates(
            20, edges, context, positives, 42, ratios=(10, 100),
            forbidden_pairs=forbidden)
        for profile in profiles.values():
            pairs = set(map(tuple, profile["pairs"].tolist()))
            self.assertNotIn((0, 7), pairs)
            self.assertNotIn((7, 0), pairs)
            self.assertNotIn((1, 6), pairs)
            self.assertNotIn((6, 1), pairs)
        self.assertEqual(meta["n_forbidden_dyads"], 3)
        self.assertTrue(meta["sampled_train_validation_negative_dyads_excluded"])
        with self.assertRaises(ValueError):
            build_ranking_candidates(20, edges, context, positives, 42,
                                     forbidden_pairs=[[1, 0]])

    # Từ chối nhãn sai, điểm không hữu hạn và dyad rò rỉ giữa các block.
    def test_invalid_labels_scores_and_leaking_blocks_rejected(self):
        for labels, scores, queries in [([0], [.1], [0]), ([1], [np.nan], [0]),
                                        ([2], [.1], [0]), ([1, 0], [.1], [0])]:
            with self.assertRaises(ValueError):
                evaluate_ranking(labels, scores, queries)
        context, positives, edges = self.graph()
        positives["test"] = np.vstack([positives["test"], [2, 0]])
        with self.assertRaises(ValueError):
            build_ranking_candidates(20, np.vstack([edges, [2, 0]]), context, positives, 42)


# ==================== 5. DYAD SPLIT VÀ MATCHED/REVERSE NEGATIVES ====================
# KIỂM THỬ MẪU ÂM VÀ CHIA CẠNH, DÙNG ĐỒ THỊ GIẢ NHỎ.
# Lệnh: python -m unittest discover -s evaluation -p "test_robust_sampling.py" -v
# Kiểm các ranh giới dễ gây rò rỉ: cạnh đích/đảo chiều trong context,
# thiếu âm đảo chiều, dùng lại dyad giữa split/profile và ảnh hưởng ngược
# của test đến cách lấy mẫu train/validation. Không đánh giá AP thực tế ở đây.
# """Các kiểm tra có đáp án nhỏ cho protocol âm khó + âm đảo chiều."""




# Đồ thị giả có reciprocal và cạnh một chiều, đủ để phát hiện các lỗi nhãn/split điển hình.
# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
def sampling_test_fixture():
    n = 40
    context = np.array([[0, 1], [1, 2], [1, 3], [1, 4], [1, 15], [1, 16],
                        [1, 17], [1, 18], [1, 19], [1, 20], [1, 21]], np.int64)
    positives = {"train": np.array([[0, 2], [5, 6], [6, 5]], np.int64),
                 "validation": np.array([[7, 8], [9, 10]], np.int64),
                 "test": np.array([[11, 12], [13, 14]], np.int64)}
    edges = np.vstack([context, *positives.values()])
    text = np.random.default_rng(2).normal(size=(n, 8)).astype(np.float32)
    return n, edges, context, positives, text


class RobustSamplingTests(unittest.TestCase):
    # Mỗi dương một chiều phải có đúng âm đảo chiều trong cùng split; reciprocal vẫn là dương.
    def test_reverse_negatives_are_exhaustive_and_same_split(self):
        n, edges, context, positive, text = sampling_test_fixture()
        profiles, metadata = build_profiles(n, edges, context, positive, text, 42)
        for datasets in profiles.values():
            self.assertTrue(assert_robust_protocol(context, datasets, edges))
            for split, (pairs, y) in datasets.items():
                negatives = set(map(tuple, pairs[y == 0]))
                for u, v in positive[split]:
                    if [v, u] not in edges.tolist():
                        self.assertIn((v, u), negatives)
                self.assertNotIn((5, 6), negatives)
                self.assertNotIn((6, 5), negatives)
        self.assertEqual(metadata["split_counts"]["train"]["reverse_negative"], 1)

    # Kiểm âm giữ cùng tài khoản nguồn và tuân theo quy tắc matching đã công bố.
    def test_joint_exact_source_and_matching_rule(self):
        n, edges, context, positive, text = sampling_test_fixture()
        profiles, metadata = build_profiles(n, edges, context, positive, text, 42)
        self.assertEqual(len(metadata["matches"]), 7)
        for match in metadata["matches"]:
            self.assertIn([match["source"], match["positive_target"]], positive[match["split"]].tolist())
            pairs, y = profiles["joint_matched"][match["split"]]
            self.assertIn([match["source"], match["negative_target"]], pairs[y == 0].tolist())
        match = next(m for m in metadata["matches"] if m["source"] == 0)
        self.assertGreater(match["positive_two_hop"], 0)
        self.assertGreater(match["negative_two_hop"], 0)
        self.assertFalse(match["same_status_pool_exhausted_fallback"])

    # Cùng seed phải ra cùng cặp; absent-dyad không được dùng lại qua profile/split.
    def test_reproducibility_and_no_absent_dyad_reuse(self):
        args = sampling_test_fixture()
        first, metadata = build_profiles(*args, 91)
        second, _ = build_profiles(*args, 91)
        for profile in first:
            for split in first[profile]:
                for a, b in zip(first[profile][split], second[profile][split]):
                    np.testing.assert_array_equal(a, b)
        self.assertTrue(metadata["absent_dyads_unique_across_profiles_and_splits"])

    # Đổi thứ tự test không được tác động ngược đến cặp train/validation đã tạo.
    def test_test_reordering_cannot_change_training_or_validation(self):
        n, edges, context, positive, text = sampling_test_fixture()
        first, _ = build_profiles(n, edges, context, positive, text, 42)
        changed = {s: p.copy() for s, p in positive.items()}
        changed["test"] = changed["test"][::-1].copy()
        second, _ = build_profiles(n, edges, context, changed, text, 42)
        for profile in first:
            for split in ("train", "validation"):
                for a, b in zip(first[profile][split], second[profile][split]):
                    np.testing.assert_array_equal(a, b)

    # Cố tình đưa cạnh đích vào context; kiểm tra phải phát hiện rò rỉ.
    def test_target_in_context_raises(self):
        n, edges, context, positive, text = sampling_test_fixture()
        profiles, _ = build_profiles(n, edges, context, positive, text, 42)
        leaked = np.vstack([context, positive["test"][0]])
        with self.assertRaisesRegex(AssertionError, "overlap"):
            assert_robust_protocol(leaked, profiles["random"], edges)

    # Cố tình bỏ âm đảo chiều; kiểm tra phải phát hiện thiếu dữ liệu theo protocol.
    def test_missing_reverse_negative_raises(self):
        n, edges, context, positive, text = sampling_test_fixture()
        profiles, _ = build_profiles(n, edges, context, positive, text, 42)
        altered = dict(profiles["random"])
        pairs, y = altered["test"]
        keep = ~np.all(pairs == positive["test"][0][::-1], axis=1)
        altered["test"] = pairs[keep], y[keep]
        with self.assertRaisesRegex(AssertionError, "reverse-negative"):
            assert_robust_protocol(context, altered, edges)

    # Cố tình để chiều ngược của cạnh đích trong context; kiểm tra phải từ chối.
    def test_reversed_target_in_context_raises(self):
        n, edges, context, positive, text = sampling_test_fixture()
        profiles, _ = build_profiles(n, edges, context, positive, text, 42)
        leaked = np.vstack([context, positive["train"][1][::-1]])
        with self.assertRaisesRegex(AssertionError, "overlap"):
            assert_robust_protocol(leaked, profiles["joint_matched"], edges)


# ==================== 6. KIỂM TRA INPUT VÀ BẢO VỆ OUTPUT ====================
# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
class RuntimeChecks(unittest.TestCase):
    def test_seed_range_and_duplicates(self):
        self.assertEqual(validate_seeds([0,2**32-1]),[0,2**32-1])
        for seeds in ([],[42,42],[-1],[2**32],[True]):
            with self.assertRaises(ValueError):validate_seeds(seeds)

    def test_output_rejects_both_containment_directions(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';source.mkdir()
            for out in (source,source/'new',Path(temp)):
                with self.assertRaises(ValueError):ensure_separate_output(out,[source])
            self.assertEqual(ensure_separate_output(Path(temp)/'other',[source]),Path(temp)/'other')

    def test_existing_file_and_nonempty_output_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'file';p.write_text('keep')
            with self.assertRaises(ValueError):ensure_separate_output(p,[])
            with self.assertRaises(ValueError):ensure_separate_output(Path(temp),[])
            self.assertEqual(p.read_text(),'keep')

    def test_missing_input_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'new'
            args=SimpleNamespace(seeds=[42],jobs=1,gnn_epochs=1,shuffle_repeats=1,
                out=out,edges=root/'missing.csv',users_text=root/'users.csv',midterm_dir=root/'assets')
            with self.assertRaisesRegex(ValueError,'Required input files missing'):
                validate_training_args(args)
            self.assertFalse(out.exists())


# ==================== 7. NGƯỠNG CHỈ ĐƯỢC CHỌN TRÊN VALIDATION ====================
# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
class ThresholdChecks(unittest.TestCase):
    def test_perfect_ranking_has_perfect_balanced_threshold(self):
        p=select_thresholds([1,0,1,0],[.9,.1,.8,.2],.1)
        self.assertEqual(p['balanced_accuracy_validation'],.8)
        self.assertEqual(measure([1,0,1,0],[.9,.1,.8,.2],p['fpr10_validation'])['negative_false_positive_rate'],0.)

    def test_constant_ties_choose_all_negative_for_specificity(self):
        p=select_thresholds([1,0,1,0],[.5]*4,.5)
        self.assertGreater(p['balanced_accuracy_validation'],.5)
        self.assertGreater(p['fpr10_validation'],.5)

    def test_constraints_are_validation_only_not_test_guarantee(self):
        p=select_thresholds([1,1,0,0],[.9,.8,.2,.1],.5)
        result=measure([1,0,1,0],[.95,.99,.9,.98],p['fpr10_validation'])
        self.assertEqual(result['negative_false_positive_rate'],1.)

    def test_original_f1_threshold_is_preserved(self):
        p=select_thresholds([0,1],[.1,.9],.1234)
        self.assertEqual(p['f1_validation'],.1234)

    def test_score_order_input_does_not_change_thresholds(self):
        y=np.array([1,0,0,1,0,1]);s=np.array([.7,.7,.2,.9,.4,.7]);order=[5,0,2,1,4,3]
        self.assertEqual(select_thresholds(y,s,.5),select_thresholds(y[order],s[order],.5))

    def test_invalid_or_single_class_input_rejected(self):
        for y,s in (([1,1],[.2,.4]),([0,1],[np.nan,.2]),([0,1],[.2]),([],[])):
            with self.assertRaises(ValueError):select_thresholds(y,s,.5)

    def test_ap_auc_do_not_depend_on_threshold(self):
        y=[1,0,1,0];s=[.9,.5,.4,.2]
        a=measure(y,s,.1);b=measure(y,s,.8)
        self.assertEqual(a['average_precision'],b['average_precision'])
        self.assertEqual(a['roc_auc'],b['roc_auc'])
        self.assertNotEqual(a['negative_false_positive_rate'],b['negative_false_positive_rate'])


# ==================== 8. COVERAGE SEED VÀ KIỂM TRA BẢNG TỔNG HỢP ====================
# """Hồi quy cho lỗi kiểm toán thiếu seed và bỏ qua bảng kết quả tổng hợp."""



MODELS = ('Toy_A', 'Toy_B')


# [CAU-TRUC CT10 | KIEM THU] [BO-SUNG/SUA LOI SAU GK]
# Fixture nho kiem hanh vi cua module; khong phai mot mo hinh/thuc nghiem data moi.
# Cong thuc lien quan duoc ghi tai ham san xuat/kiem toan duoc goi ben duoi.
# Chi pass test khong thay the replay ket qua that hoac kiem provenance thoi gian.
def write_csv(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader(); writer.writerows(values)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def make_fixture(root, seeds):
    (root / 'run_status.json').write_text(json.dumps({'completed':True, 'seeds':seeds}), encoding='utf-8')
    families = (
        ('metrics', ('random', 'joint_matched'), 'metrics.csv', ('roc_auc','average_precision','f1','precision','recall')),
        ('ranking', ('ratio10', 'ratio100'), 'metrics.csv', ('n_queries','n_candidates','n_positive','mrr',
            'precision_at_10','recall_at_10','ndcg_at_10','precision_at_20','recall_at_20','ndcg_at_20')),
        ('orientation', ('random', 'joint_matched'), 'orientation_metrics.csv', ('paired_direction_win_rate_ties_half',)))
    for name, profiles, filename, metrics in families:
        all_rows = []
        for si, seed in enumerate(seeds):
            for pi, profile in enumerate(profiles):
                values=[]
                for mi, model in enumerate(MODELS):
                    row={'seed':seed, 'profile':profile, 'model':model}
                    if name == 'metrics':row['split']='test'
                    row.update({metric:.2 + .1*si + .01*pi + .001*mi for metric in metrics})
                    values.append(row)
                write_csv(root/f'seed{seed}'/profile/filename, values)
                all_rows.extend(values)
        write_csv(root/f'{name}_all_seeds.csv', all_rows)
        summary=[]
        for profile in profiles:
            for model in MODELS:
                group=[row for row in all_rows if row['profile']==profile and row['model']==model]
                row={'profile':profile,'model':model,'n_seeds':len(seeds)}
                for metric in metrics:
                    numbers=np.array([r[metric] for r in group])
                    row[metric+'_mean']=numbers.mean()
                    row[metric+'_std']=numbers.std(ddof=1) if len(seeds)>1 else None
                summary.append(row)
        write_csv(root/f'{name}_summary.csv', summary)


class VerifierCoverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def check_tables(self):
        seeds=verify_seed_coverage(self.root)
        return verify_aggregate_tables(self.root,seeds,expected_models=MODELS)

    def test_valid_three_seed_and_single_seed_sample_std(self):
        make_fixture(self.root,[42,43,44])
        self.assertEqual(set(self.check_tables()),{'metrics','ranking','orientation'})
        with tempfile.TemporaryDirectory() as other:
            root=Path(other);make_fixture(root,[42])
            self.assertEqual(verify_seed_coverage(root),[42])
            verify_aggregate_tables(root,[42],expected_models=MODELS)

    def test_missing_and_unexpected_seed_directory_rejected(self):
        make_fixture(self.root,[42,43,44])
        (self.root/'seed44').rename(self.root/'not_a_seed44')
        with self.assertRaisesRegex(ValueError,'missing'):verify_seed_coverage(self.root)
        (self.root/'not_a_seed44').rename(self.root/'seed44')
        (self.root/'seed99').mkdir()
        with self.assertRaisesRegex(ValueError,'unexpected'):verify_seed_coverage(self.root)

    def test_duplicate_boolean_float_and_out_of_range_seeds_rejected(self):
        for seeds in ([42,42],[True],[42.0],[-1],[2**32],[],None):
            with self.subTest(seeds=seeds),self.assertRaises(ValueError):
                verify_seed_coverage(self.root,{'seeds':seeds})

    def test_duplicate_global_key_rejected(self):
        make_fixture(self.root,[42,43,44])
        path=self.root/'metrics_all_seeds.csv';values=read_csv(path)
        write_csv(path,values+[values[0]])
        with self.assertRaisesRegex(ValueError,'Duplicate key'):self.check_tables()

    def test_global_mean_and_sample_std_tampering_rejected(self):
        for field in ('average_precision_mean','average_precision_std'):
            with self.subTest(field=field):
                make_fixture(self.root,[42,43,44])
                path=self.root/'metrics_summary.csv';values=read_csv(path)
                values[0][field]=float(values[0][field])+.05
                write_csv(path,values)
                with self.assertRaisesRegex(ValueError,'Incorrect'):self.check_tables()

    def test_missing_summary_group_and_missing_method_rejected(self):
        make_fixture(self.root,[42,43,44])
        path=self.root/'ranking_summary.csv';values=read_csv(path)
        write_csv(path,values[:-1])
        with self.assertRaisesRegex(ValueError,'coverage mismatch'):self.check_tables()
        make_fixture(self.root,[42,43,44])
        path=self.root/'seed43'/'random'/'metrics.csv';values=read_csv(path)
        write_csv(path,values[:-1])
        with self.assertRaisesRegex(ValueError,'Method coverage'):self.check_tables()

    def test_global_all_seed_values_and_empty_table_rejected(self):
        make_fixture(self.root,[42,43,44])
        path=self.root/'orientation_all_seeds.csv';values=read_csv(path)
        values[0]['paired_direction_win_rate_ties_half']=.999
        write_csv(path,values)
        with self.assertRaisesRegex(ValueError,'Value mismatch'):self.check_tables()
        make_fixture(self.root,[42,43,44])
        (self.root/'metrics_summary.csv').write_text('profile,model,n_seeds\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Empty table'):self.check_tables()

    def test_single_seed_std_nan_rejected(self):
        make_fixture(self.root,[42])
        path=self.root/'metrics_summary.csv';values=read_csv(path)
        values[0]['average_precision_std']='nan';write_csv(path,values)
        with self.assertRaisesRegex(ValueError,'Single-seed'):self.check_tables()

    def test_nested_run_source_path_fallback_and_missing_path(self):
        root=self.root/'run_output'/'results';root.mkdir(parents=True)
        expected=self.root/'data'/'source.csv';expected.parent.mkdir()
        expected.write_text('example',encoding='utf-8')
        self.assertEqual(resolve_source_path(root,self.root/'old_machine'/'source.csv'),expected)
        with self.assertRaises(FileNotFoundError):resolve_source_path(root,self.root/'old_machine'/'missing.csv')

    def test_invalid_jobs_fails_before_reading_sources(self):
        for jobs in (0,-1,True,1.5):
            with self.subTest(jobs=jobs),self.assertRaisesRegex(ValueError,'positive integer'):
                verify_core(self.root,jobs=jobs)

    def test_optimized_python_cannot_skip_assertion_checks(self):
        script="from verify_results import verify_core; verify_core('missing_results')"
        process=subprocess.run([sys.executable,'-O','-c',script],cwd=EVALUATION_DIR,
            capture_output=True,text=True)
        self.assertNotEqual(process.returncode,0)
        self.assertIn('Do not run verification with Python -O',process.stderr)
        self.assertNotIn('FileNotFoundError',process.stderr)


class IntegratedProjectTests(unittest.TestCase):
    """Kiểm thử không cần mạng hoặc tải thêm mô hình."""

    def test_svd_cosine_across_chunk_boundaries(self):
        from run_directed_svd import PairEncoder

        rng = np.random.default_rng(42)
        n = 40
        context = np.column_stack((np.arange(n), (np.arange(n) + 1) % n))
        text = rng.normal(size=(n, 384))
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        pairs = np.array([(u, v) for u in range(n) for v in range(n) if u != v])
        result = PairEncoder(n, context, text, 42).transform(pairs)["SVD_Fusion_RF"]
        expected = np.einsum("ij,ij->i", text[pairs[:, 0]], text[pairs[:, 1]])
        self.assertEqual(result.shape, (1560, 74))
        np.testing.assert_allclose(result[:, 71], expected, rtol=0, atol=1e-13)

    def test_collection_to_preprocessing_offline(self):
        import contextlib
        import importlib.util
        import io
        from unittest.mock import patch

        root = Path(__file__).resolve().parents[1]
        script = root / "data_collection" / "collect_bluesky_posts.py"
        spec = importlib.util.spec_from_file_location("collector", script)
        collector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collector)
        def entry(date):
            return {"post": {"author": {"handle": "example.test"}, "uri": "at://test/" + date,
                             "record": {"createdAt": date + "T00:00:00Z", "text": "Chào #Bluesky"}}}
        feed = {"feed": [entry(d) for d in ("2025-02-02", "2024-06-02", "2024-06-02", "2023-01-31")]}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = directory / "input.csv"
            data.write_text("handle,FechaHora\nexample.test,2025-02-01T00:00:00Z\n", encoding="utf-8")
            args = [str(script), "--input", str(data), "--out-dir", tmp, "--delay", "0"]
            with patch.object(sys, "argv", args), patch.object(collector, "request_page", return_value=feed) as api:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(collector.main(), 0)
                    self.assertEqual(collector.main(), 0)
                api.assert_called_once()
            raw = directory / "posts_raw.jsonl"
            posts = [json.loads(row) for row in raw.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["created_at"] for r in posts], ["2024-06-02T00:00:00Z"])
            clean = root / "data_preparation" / "preprocess_bluesky_posts.py"
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(clean), "--input", str(raw),
                            "--out-dir", tmp], check=True, capture_output=True)
            with (directory / "users_text.csv").open(encoding="utf-8-sig", newline="") as stream:
                users = list(csv.DictReader(stream))
            self.assertEqual([(r["handle"], r["posts_kept"]) for r in users], [("example.test", "1")])


if __name__ == '__main__':
    unittest.main(verbosity=2)


# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: test_pipeline.py
# SHA256 nguồn: c03f756b1764eea729645c4b850ae4c4d7dec8d7cf851a1aab8e1f61056e906d
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# """Các bài kiểm tra nhỏ cho công thức và quy trình, chạy bằng unittest.
# 
# Dùng dữ liệu giả có đáp án biết trước để phát hiện sai sót trong code.
# Đây không phải điểm đánh giá mô hình trên dữ liệu Bluesky thật.
# """
# import csv
# import tempfile
# import unittest
# from unittest.mock import patch
# from pathlib import Path
# 
# import numpy as np
# 
# from run_pipeline import (Features, assert_protocol, best_threshold, canonical,
#                           evaluate, evaluate_ranking, prepare_text,
#                           prepare_graph, read_user_scope, sample_negatives, split_edges)
# 
# 
# class ProtocolTests(unittest.TestCase):
#     """Nhóm kiểm tra độc lập, không sửa dữ liệu đầu vào của nhóm."""
#     def setUp(self):
#         import torch
#         torch.set_num_threads(2)
#         def fake_text(texts, cache_dir, log):
#             return np.ones((len(texts), 4), dtype=np.float32) / 2, {'test_mock': True}
#         self.encoder_patch = patch('run_pipeline.build_sbert_embeddings', side_effect=fake_text)
#         self.encoder_patch.start()
#         self.addCleanup(self.encoder_patch.stop)
# 
#     # [THAY ĐỔI 13 | kiểm tra nhỏ] Thêm ba kiểm tra: trọng số bước đi p/q,
#     # thứ tự lô tương đương DataLoader và lặp lại embedding với cùng seed.
#     # SBERT ở setUp được mock để kiểm tra nhẹ; lần chạy báo cáo dùng mô hình thật.
#     def test_node2vec_transition_weights(self):
#         """p=1 q=0,5 cho trọng số quay lại/gần/xa lần lượt là 1/1/2."""
#         from embedding_models import transition_probabilities
#         neighbors = [{1, 2}, {0, 2, 3}, {0, 1}, {1}]
#         weights = transition_probabilities(0, [0, 2, 3], neighbors, 1.0, 0.5)
#         np.testing.assert_allclose(weights, [0.25, 0.25, 0.5])
# 
#     def test_vectorized_batches_match_dataloader_order(self):
#         """Tối ưu lấy lô phải giữ đúng thứ tự mẫu của DataLoader qua nhiều epoch."""
#         import torch
#         from embedding_models import shuffled_batch_indices
#         first = torch.Generator().manual_seed(42)
#         second = torch.Generator().manual_seed(42)
#         loader = torch.utils.data.DataLoader(torch.arange(103), batch_size=17,
#                                              shuffle=True, generator=first, num_workers=0)
#         for _ in range(3):
#             expected = torch.cat(list(loader))
#             actual = torch.cat(list(shuffled_batch_indices(103, 17, second)))
#             torch.testing.assert_close(expected, actual, rtol=0, atol=0)
# 
#     def test_node2vec_training_is_repeatable_for_the_same_seed(self):
#         """Hai lần khởi tạo và fit với cùng seed phải cho cùng vector trên CPU."""
#         from embedding_models import train_node2vec
#         graph = [{1}, {0, 2}, {1}]
#         first, _, _ = train_node2vec(graph, 2, 42, lambda _: None)
#         second, _, _ = train_node2vec(graph, 2, 42, lambda _: None)
#         np.testing.assert_array_equal(first, second)
# 
#     def test_split_has_no_target_edges_in_message_graph(self):
#         """Split lặp lại được theo seed và phát hiện cạnh test lọt vào đồ thị ngữ cảnh."""
#         edges = {(a, b) for a in range(15) for b in range(a + 1, 15) if (a + b) % 3}
#         message, datasets = split_edges(edges, 15, 42)
#         checks = assert_protocol(message, datasets, edges)
#         self.assertTrue(all(checks.values()))
#         again, data_again = split_edges(edges, 15, 42)
#         np.testing.assert_array_equal(message, again)
#         for name in datasets:
#             np.testing.assert_array_equal(datasets[name][0], data_again[name][0])
#         # Cố tình chèn một cạnh test vào ngữ cảnh; bộ kiểm tra bắt buộc phải báo lỗi.
#         pairs, labels = datasets['test']
#         leaked = np.concatenate([message, pairs[labels == 1][:1]])
#         with self.assertRaises(AssertionError):
#             assert_protocol(leaked, datasets, edges)
# 
#     def test_negatives_are_unique_undirected_non_edges(self):
#         """Mẫu âm không tự nối, không lặp và không trùng cạnh đã quan sát."""
#         forbidden = {(0, 1), (1, 2), (2, 3)}
#         sampled = sample_negatives(6, 9, forbidden, np.random.default_rng(13))
#         self.assertEqual(len(set(sampled)), 9)
#         self.assertTrue(all(a < b for a, b in sampled))
#         self.assertFalse(set(sampled) & forbidden)
#         with self.assertRaises(ValueError):
#             sample_negatives(3, 4, set(), np.random.default_rng(0))
# 
#     def test_formula_values_and_symmetric_endpoint_features(self):
#         """Đối chiếu công thức bằng một đồ thị nhỏ và thử đổi chỗ hai đầu cạnh."""
#         graph = np.array([[0, 1], [1, 2], [1, 3], [2, 3]], dtype=np.int32)
#         extractor = Features(5, graph, [''] * 5, np.zeros(5, dtype=bool), 42, dimensions=2)
#         values = extractor.transform(np.array([[0, 2], [2, 0], [0, 4]], dtype=np.int32))
#         first = values['structure'][0]
#         # Node 0 và 2 chỉ có bạn chung là node 1; degree của node 1 bằng 3.
#         np.testing.assert_allclose(first, [1, 0.5, 1 / np.log(3), 2, 1 / 3, 1, 2], rtol=1e-6)
#         np.testing.assert_allclose(values['structure'][0], values['structure'][1])
#         np.testing.assert_allclose(values['embedding'][0], values['embedding'][1])
#         self.assertEqual(values['structure'][2, 0], 0)
# 
#     def test_threshold_comes_from_validation_and_metrics_match(self):
#         """Dùng ví dụ biết trước để kiểm tra ngưỡng validation và cách tính F1."""
#         validation_y = np.array([0, 0, 1, 1])
#         threshold = best_threshold(validation_y, np.array([0.1, 0.2, 0.7, 0.9]))
#         self.assertAlmostEqual(threshold, 0.7)
#         result = evaluate(np.array([0, 1, 0, 1]), np.array([0.2, 0.8, 0.9, 0.1]), threshold)
#         self.assertEqual(result['true_positive'], 1)
#         self.assertEqual(result['false_positive'], 1)
#         self.assertAlmostEqual(result['f1'], 0.5)
# 
#     def test_ranking_is_mean_per_query_user(self):
#         """Một gợi ý đúng trong top 10 phải có Precision@10=0,1 và Recall=1."""
#         pairs = np.array([[0, i] for i in range(1, 12)], dtype=np.int32)
#         groups = [(0, [(canonical(0, i), int(i == 1)) for i in range(1, 12)])]
#         scores = {'perfect': np.array([1.0] + [0.0] * 10)}
#         result, _ = evaluate_ranking(groups, pairs, scores)
#         self.assertAlmostEqual(result[0]['precision_at_10'], 0.1)
#         self.assertAlmostEqual(result[0]['recall_at_10'], 1.0)
# 
#     def test_graph_uses_exact_user_cohort_and_deduplicates_reverse_edges(self):
#         """Chỉ giữ đúng cohort; cạnh A-B và B-A được gộp trong đồ thị vô hướng."""
#         with tempfile.TemporaryDirectory(dir=EVALUATION_DIR) as directory:
#             folder = Path(directory)
#             source = folder / 'relations.csv'
#             selected = {f'user{i}' for i in range(12)}
#             records = [(f'user{a}', f'user{b}') for a in range(12) for b in range(12)
#                        if a != b and (a + b) % 3]
#             records += [('outsider', 'user0'), ('user0', 'outsider'), ('user0', 'user0')]
#             with source.open('w', encoding='utf-8', newline='') as stream:
#                 writer = csv.writer(stream)
#                 writer.writerow(['FechaHora', 'handle', 'handleSeguidor'])
#                 writer.writerows(('2025-02-01 00:00:00', a, b) for a, b in records)
#             handles, edges, stats = prepare_graph(source, folder / 'prepared', selected)
#             self.assertEqual(set(handles), selected)
#             expected = {tuple(sorted((a, b))) for a, b in records if a != b and a in selected and b in selected}
#             self.assertEqual(len(edges), len(expected))
#             self.assertEqual(stats['source_unique_authors'], 13)
#             self.assertEqual(stats['outside_scope_rows'], 2)
#             self.assertEqual(stats['isolated_nodes_in_full_graph'], 0)
#             with self.assertRaises(ValueError):
#                 prepare_graph(source, folder / 'bad', selected | {'missing'})
# 
#     def test_user_cohort_rejects_normalized_duplicates_and_blank_text(self):
#         """Không nhận hai handle trùng sau chuẩn hóa hoặc tài khoản có chữ rỗng."""
#         with tempfile.TemporaryDirectory(dir=EVALUATION_DIR) as directory:
#             source = Path(directory) / 'users.csv'
#             source.write_text('handle,combined_text\nA,hello\na,world\n', encoding='utf-8')
#             with self.assertRaises(ValueError):
#                 read_user_scope(source)
#             source.write_text('handle,combined_text\na,\n', encoding='utf-8')
#             with self.assertRaises(ValueError):
#                 read_user_scope(source)
# 
#     def test_user_text_mode_preserves_existing_group_documents(self):
#         """Giữ nguyên văn bản gộp của nhóm và ghi rõ chưa kiểm lại ngày từng bài."""
#         with tempfile.TemporaryDirectory(dir=EVALUATION_DIR) as directory:
#             folder = Path(directory)
#             source = folder / 'users.csv'
#             with source.open('w', encoding='utf-8', newline='') as stream:
#                 writer = csv.writer(stream)
#                 writer.writerow(['handle', 'combined_text'])
#                 writer.writerow(['a', 'Xin chào\nViệt Nam'])
#             texts, _, stats = prepare_text(['a'], source, folder / 'prepared')
#             self.assertEqual(texts[0], 'Xin chào\nViệt Nam')
#             self.assertFalse(stats['date_window_verified'])
#             self.assertEqual(stats['users_below_50_characters'], 1)
# 
#     def test_user_text_alignment_cap_and_missing_nodes(self):
#         """Căn theo node, giữ chữ đa ngôn ngữ và giới hạn ký tự như cấu hình cũ."""
#         with tempfile.TemporaryDirectory(dir=EVALUATION_DIR) as directory:
#             folder = Path(directory)
#             source = folder / 'users.csv'
#             with source.open('w', encoding='utf-8', newline='') as stream:
#                 writer = csv.writer(stream)
#                 writer.writerow(['handle', 'combined_text'])
#                 writer.writerow([' B ', '日本語 nội dung rất dài'])
#                 writer.writerow(['a', 'Xin chào'])
#             texts, present, stats = prepare_text(['a', 'b', 'missing'], source,
#                                                   folder / 'prepared', max_chars=12)
#             self.assertEqual(texts, ['Xin chào', '日本語 nội dung', ''])
#             self.assertEqual(present.tolist(), [True, True, False])
#             self.assertEqual(stats['max_characters_per_user'], 12)
#             self.assertFalse(stats['images_and_alt_text_used'])
# 
#     def test_ablation_blocks_remove_the_right_groups(self):
#         """Các ma trận ablation thực sự chứa đúng những nhóm đặc trưng đã khai báo."""
#         graph = np.array([[0, 1], [1, 2], [2, 3], [0, 3]], dtype=np.int32)
#         extractor = Features(5, graph, ['hello world'] * 5, np.ones(5, dtype=bool), 42, dimensions=2)
#         values = extractor.transform(np.array([[0, 2], [1, 3]], dtype=np.int32))
#         np.testing.assert_allclose(values['fusion'], np.hstack([values['structure'], values['embedding'], values['text']]))
#         np.testing.assert_allclose(values['embedding_text'], np.hstack([values['embedding'], values['text']]))
#         np.testing.assert_allclose(values['structure_text'], np.hstack([values['structure'], values['text']]))
#         np.testing.assert_allclose(values['structure_embedding'], np.hstack([values['structure'], values['embedding']]))
# 
# 
# if __name__ == '__main__':
#     unittest.main(verbosity=2)
