#!/usr/bin/env python3
"""Phân tích các điểm dự đoán đã lưu.
Xem độ khó, đổi ngưỡng và xuất bằng chứng; các bước này không huấn luyện lại."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import argparse,csv,hashlib,json,time
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
import ast
import io
import joblib
import argparse,csv,json,os,platform,subprocess,sys,time
from run_pipeline import ensure_separate_output, validate_seeds, require_files

GROUPS = ('all', 'structure_no_twohop', 'structure_with_twohop',
          'semantic_low_q25', 'semantic_mid_q25_q75', 'semantic_high_q75',
          'both_weak', 'both_strong', 'cold_endpoint', 'both_weak_warm', 'both_weak_cold')
SCHEMES = ('balanced_matched', 'matched_plus_reverse')
POSITIVE_VERSION = 'positive-negative-matched-block-stress-v1'

def positive_read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def positive_write_csv(path, values, fields=None):
    values = list(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(values[0]) if values else [])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)

def positive_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def positive_pairs_csv(path):
    return np.asarray([(int(r['u']), int(r['v'])) for r in positive_read_csv(path)], np.int64).reshape(-1, 2)

def positive_file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return {'sha256': h.hexdigest(), 'bytes': Path(path).stat().st_size}

def compute_positive_features(context, pairs, text):
    """Chỉ dùng cạnh CONTEXT; không đưa các cạnh dương bị ẩn trở lại graph."""
    text = np.asarray(text, np.float32)
    if text.ndim != 2 or not np.isfinite(text).all():
        raise ValueError('text must be a finite matrix')
    norms = np.linalg.norm(text, axis=1)
    if np.any(norms <= 0):
        raise ValueError('Nonzero text vectors required')
    text = text / norms[:, None]
    n = len(text)
    context = np.asarray(context, np.int64).reshape(-1, 2)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if np.any(context < 0) or np.any(context >= n) or np.any(pairs < 0) or np.any(pairs >= n):
        raise ValueError('Node ids out of range')

    outgoing, incoming = [set() for _ in range(n)], [set() for _ in range(n)]
    for u, v in context:
        outgoing[int(u)].add(int(v))
        incoming[int(v)].add(int(u))
    return {'two_hop': np.array([len(outgoing[int(u)] & incoming[int(v)]) for u,v in pairs], np.int64),
            'source_out_degree': np.array([len(outgoing[int(u)]) for u,v in pairs], np.int64),
            'target_in_degree': np.array([len(incoming[int(v)]) for u,v in pairs], np.int64),
            'cosine': np.clip(np.sum(text[pairs[:,0]] * text[pairs[:,1]], axis=1), -1., 1.)}

# [LOGIC] Chia cạnh test theo lượng thông tin có sẵn, chưa nhìn mô hình đoán đúng/sai.
# Đầu vào: two-hop, bậc nguồn/đích và cosine của các cạnh dương train/test.
# Xử lý: học Q25/Q75 từ TRAIN dương, rồi áp các ngưỡng cố định lên test.
# Vì sao: nếu chọn nhóm từ điểm/lỗi test, ta có thể vô tình chọn nhóm có lợi cho mô hình.
# Đầu ra: mask True/False cho từng nhóm và metadata mô tả ngưỡng/định nghĩa nhóm.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:612-614.
# subgroups = {'CN_zero': features['test']['structure'][:, 0] == 0,
#              'CN_at_least_3': features['test']['structure'][:, 0] >= 3,
#              'both_have_text': features['test']['text'][:, 1] == 1}
# [SAU GÓP Ý] Giữa kỳ đánh dấu nhóm bằng CN và cờ có text. Hàm dưới dùng đường đi hai bước có hướng,
# bậc theo vai trò đầu mút và mốc cosine học từ cạnh dương train.
def define_difficulty(train_features, test_features):
    """Ngưỡng chỉ fit bằng cosine TRAIN dương, không nhận điểm mô hình.

    Semantic partitions không giao nhau: low <= q25; mid >q25 và <q75;
    high >=q75 và >q25. Quy tắc >q25 cuối giúp trường hợp q25=q75 vẫn
    là một partition đầy đủ, không trùng lặp low/high.
    """
    required = {'two_hop', 'source_out_degree', 'target_in_degree', 'cosine'}
    if set(train_features) != required or set(test_features) != required:
        raise ValueError('Features must have exactly the documented keys')
    for features in (train_features, test_features):
        lengths = {len(np.asarray(v)) for v in features.values()}
        if len(lengths) != 1 or not lengths or 0 in lengths:
            raise ValueError('Nonempty aligned feature arrays required')
        if any(np.asarray(v).ndim != 1 or not np.isfinite(v).all() for v in features.values()):
            raise ValueError('Finite one-dimensional features required')

    # Chỉ cột cosine của train quyết định ranh giới thấp/cao; test không học lại ngưỡng.
    q25, q75 = map(float, np.quantile(train_features['cosine'], [.25, .75]))
    cosine = np.asarray(test_features['cosine'])
    no_path = np.asarray(test_features['two_hop']) == 0
    low = cosine <= q25
    high = (cosine >= q75) & ~low
    masks = {'all': np.ones(len(cosine), bool),
             'structure_no_twohop': no_path, 'structure_with_twohop': ~no_path,
             'semantic_low_q25': low,
             'semantic_mid_q25_q75': ~low & ~high, 'semantic_high_q75': high,
             'both_weak': no_path & low, 'both_strong': ~no_path & high,
             'cold_endpoint': (np.asarray(test_features['source_out_degree']) == 0) |
                              (np.asarray(test_features['target_in_degree']) == 0)}

    masks['both_weak_warm'] = masks['both_weak'] & ~masks['cold_endpoint']
    masks['both_weak_cold'] = masks['both_weak'] & masks['cold_endpoint']
    assert np.all(sum(masks[k].astype(int) for k in
        ('semantic_low_q25', 'semantic_mid_q25_q75', 'semantic_high_q75')) == 1)
    return masks, {'semantic_q25_from_train_positive': q25,
                   'semantic_q75_from_train_positive': q75,
                   'threshold_fit_split': 'train_positive_only',
                   'group_selection_uses_model_scores': False,
                   'definitions': {name: description for name,description in [
                     ('all','Every original held-out positive, unchanged'),
                     ('structure_no_twohop','No u->w->v path in context'),
                     ('structure_with_twohop','At least one u->w->v context path'),
                     ('semantic_low_q25','cosine <= training-positive q25'),
                     ('semantic_mid_q25_q75','training q25 < cosine < training q75'),
                     ('semantic_high_q75','cosine >= training q75 and > training q25'),
                     ('both_weak','No two-hop path AND low semantic similarity'),
                     ('both_strong','Has two-hop path AND high semantic similarity'),
                     ('cold_endpoint','source context-outdegree=0 OR target context-indegree=0'),
                     ('both_weak_warm','Both weak signals, source-outdegree and target-indegree both positive'),
                     ('both_weak_cold','Both weak signals, at least one endpoint role has zero degree')]}}

# [LOGIC] Giữ phép so sánh công bằng khi chỉ xét một nhóm cạnh dương.
# Đầu vào: các dương được chọn, âm đã ghép trước đó và đáp án đồ thị đầy đủ.
# Xử lý: mỗi dương giữ ĐÚNG âm matched cùng nguồn; thêm chiều ngược nếu scheme yêu cầu.
# Vì sao: không lấy lại âm theo kết quả test; chiều ngược đã quan sát không được gán nhãn âm.
# Đầu ra: pairs (m,2) và labels (m,); balanced_matched có số dương bằng số âm.
def build_group_blocks(positive_pairs, mask, match_lookup, observed, scheme):
    """Giữ một âm ghép CÙNG SOURCE cho từng dương; thêm đảo chiều nếu yêu cầu."""
    if scheme not in SCHEMES:
        raise ValueError('Unknown scheme')
    positive_pairs = np.asarray(positive_pairs, np.int64).reshape(-1,2)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (len(positive_pairs),):
        raise ValueError('Aligned Boolean mask required')
    selected = positive_pairs[mask]
    values, labels = [], []
    for u0,v0 in selected:
        u,v = int(u0),int(v0)
        if (u, v) not in observed:
            raise ValueError('Selected positive is not observed')
        if (u, v) not in match_lookup:
            raise ValueError('Missing matched negative')
        a,b = map(int,match_lookup[u,v])
        if a != u or a == b or (a,b) in observed or (b,a) in observed:
            raise ValueError('Matched negative must be absent dyad with same source')
        values.extend([(u, v), (a, b)])
        labels.extend([1, 0])

        if scheme == 'matched_plus_reverse' and (v,u) not in observed:
            values.append((v, u))
            labels.append(0)
    pairs = np.asarray(values, np.int64).reshape(-1, 2)
    y = np.asarray(labels, np.int8)
    if len(set(map(tuple,pairs.tolist()))) != len(pairs):
        raise ValueError('Repeated pair in group blocks')
    if scheme == 'balanced_matched':
        assert int(y.sum()) * 2 == len(y)
    return pairs,y

def metrics(y, scores, threshold):
    pred = scores >= threshold
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))

    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    return {'n_pairs':len(y),'n_positive':int(np.sum(y==1)),'n_negative':int(np.sum(y==0)),
            'positive_prevalence':float(y.mean()),
            'roc_auc':float(roc_auc_score(y,scores)),
            'average_precision':float(average_precision_score(y,scores)),
            'precision':tp/(tp+fp) if tp+fp else 0., 'recall':tpr,
            'positive_recall_at_fixed_validation_threshold':tpr,
            'negative_false_positive_rate_at_fixed_validation_threshold':1-tnr,
            'specificity':tnr,'balanced_accuracy':.5*(tpr+tnr),
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            'threshold_from_validation':threshold,'true_positive':tp,'false_positive':fp,
            'true_negative':tn,'false_negative':fn}

# [GIỮA KỲ - CODE CŨ] Midterm1/code/summarize_results.py:33-42.
# rows = []
# for name, values in table.groupby(group, sort=False):
#     row = {group: name, 'n_seeds': int(values.seed.nunique())}
#     for metric in METRICS:
#         row[metric + '_mean'] = float(values[metric].mean())
#         # ddof=1 là độ lệch chuẩn mẫu, thể hiện biến động giữa các lần chia dữ liệu.
#         # Một seed chưa đo được biến động; giá trị 0 ở đây chỉ là quy ước xuất bảng.
#         row[metric + '_std'] = float(values[metric].std(ddof=1)) if len(values) > 1 else 0.0
#     rows.append(row)
# return pd.DataFrame(rows)
# [SAU GÓP Ý] Bản cũ nhóm bằng một cột pandas. Hàm dưới nhận nhiều khóa, chẳng hạn nhóm độ khó,
# cách ghép âm và model, rồi dùng mean/std mẫu để giữ riêng mỗi phép so sánh.
def aggregate(records, group_keys, metric_keys):
    groups = defaultdict(list)
    for row in records:
        groups[tuple((row[k] for k in group_keys))].append(row)
    result=[]
    for key,values in groups.items():
        row = dict(zip(group_keys, key))
        row['n_seeds'] = len(values)
        for metric in metric_keys:
            array=np.asarray([v[metric] for v in values],float)
            row[metric+'_mean']=float(array.mean())
            row[metric+'_std']=float(array.std(ddof=1)) if len(array)>1 else None
        result.append(row)
    return result

# Giữ nguyên điểm; phân nhóm cạnh thật để xem mô hình gặp khó ở đâu.
# [LOGIC] Đọc lại kết quả đã học để xem mô hình khó ở nhóm nào; không train lại.
# Đầu vào: context, dương train/test, vector text, cách matching và điểm joint đã lưu.
# Xử lý: tạo nhóm bằng thông tin context/text rồi tính metric trên các cặp thuộc nhóm.
# Vì sao: điểm trung bình có thể che việc mô hình chỉ làm tốt trên nhóm nhiều tín hiệu.
# Đầu ra: positive_audit_results gồm cặp từng nhóm, metric, số lượng và ngưỡng phân nhóm.
def run_positive_audit(results:Path,out:Path):
    started = time.perf_counter()
    results = Path(results).resolve()
    out = Path(out).resolve()
    out=ensure_separate_output(out,[results])

    status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    if not status.get('completed'):
        raise ValueError('Completed source run required')
    source_paths={results/'run_status.json',results/'frozen_text_vectors.npy'}
    seeds=validate_seeds(status['seeds'])
    for seed in seeds:
        folder=results/f'seed{seed}'
        source_paths.update(folder/rel for rel in ('negative_sampling.json',
            'prepared/edges_directed.csv','prepared/context_edges.csv','prepared/train_positive.csv',
            'prepared/test_positive.csv','joint_matched/test_predictions.csv','joint_matched/metrics.csv'))

    require_files(source_paths)
    before={str(p.relative_to(results)):positive_file_hash(p) for p in sorted(source_paths)}
    text=np.load(results/'frozen_text_vectors.npy',allow_pickle=False)
    out.mkdir(parents=True,exist_ok=True)
    all_metrics = []
    all_counts = []
    all_orientation = []
    for seed in seeds:
        folder = results / f'seed{seed}'
        dest = out / f'seed{seed}'
        dest.mkdir()
        observed=set(map(tuple,positive_pairs_csv(folder/'prepared/edges_directed.csv').tolist()))
        context=positive_pairs_csv(folder/'prepared/context_edges.csv')
        train=positive_pairs_csv(folder/'prepared/train_positive.csv')
        test=positive_pairs_csv(folder/'prepared/test_positive.csv')
        observed_context=set(map(tuple,context.tolist()))
        if any(tuple(p) in observed_context or tuple(p[::-1]) in observed_context for p in test):
            raise ValueError('Held-out positive/reverse leaked into context')
        train_features=compute_positive_features(context,train,text)
        test_features=compute_positive_features(context,test,text)

        masks,thresholds=define_difficulty(train_features,test_features)
        positive_write_json(dest/'thresholds.json',thresholds)
        sampling=json.loads((folder/'negative_sampling.json').read_text(encoding='utf-8'))
        matching={(int(r['source']),int(r['positive_target'])):(int(r['source']),int(r['negative_target']))
                  for r in sampling['matches'] if r['split']=='test'}
        if set(matching) != set(map(tuple, test.tolist())):
            raise ValueError('Matching does not cover original positives')
        predictions=positive_read_csv(folder/'joint_matched/test_predictions.csv')
        index={(int(r['u']),int(r['v'])):r for r in predictions}
        if len(index) != len(predictions):
            raise ValueError('Duplicate source prediction')
        model_names=[k for k in predictions[0] if k not in ('u','v','label')]
        saved_metrics={r['model']:r for r in positive_read_csv(folder/'joint_matched/metrics.csv')}

        # Giữ ngưỡng từ validation đầy đủ; không tìm ngưỡng tốt nhất riêng cho từng nhóm test.
        model_thresholds={m:float(saved_metrics[m]['threshold_from_validation']) for m in model_names}
        features_rows=[]
        for i,(u0,v0) in enumerate(test):
            u,v=int(u0),int(v0)
            features_rows.append({'source':u,'target':v,
                **{k:float(values[i]) if k=='cosine' else int(values[i]) for k,values in test_features.items()},
                'matched_negative_source':matching[u,v][0],'matched_negative_target':matching[u,v][1],
                'has_absent_reverse':(v,u) not in observed,
                **{name:bool(mask[i]) for name,mask in masks.items()}})
        positive_write_csv(dest/'positive_difficulty.csv',features_rows)
        records = []
        counts = []
        orientations = []
        memberships = []

        for name,mask in masks.items():
            selected=test[mask]
            for scheme in SCHEMES:
                pairs,y=build_group_blocks(test,mask,matching,observed,scheme)
                count={'seed':seed,'group':name,'scheme':scheme,'n_positive':len(selected),
                       'n_negative':int(np.sum(y==0)),'positive_prevalence':float(y.mean()) if len(y) else None,
                       'mean_positive_two_hop':float(test_features['two_hop'][mask].mean()) if mask.any() else None,
                       'fraction_positive_with_two_hop':float(np.mean(test_features['two_hop'][mask]>0)) if mask.any() else None,
                       'mean_positive_cosine':float(test_features['cosine'][mask].mean()) if mask.any() else None}
                counts.append(count)
                for pair,label in zip(pairs,y):
                    value=tuple(map(int,pair))
                    if value not in index or int(index[value]['label']) != int(label):
                        raise ValueError('Group pair does not match original frozen predictions')
                    memberships.append({'group':name,'scheme':scheme,'u':value[0],'v':value[1],'label':int(label)})
                if not len(pairs):
                    continue
                for model in model_names:
                    scores=np.asarray([float(index[tuple(map(int,p))][model]) for p in pairs])
                    records.append({'seed':seed,'group':name,'scheme':scheme,'model':model,
                                    **metrics(y,scores,model_thresholds[model])})

            one_way=[(int(u),int(v)) for u,v in selected if (int(v),int(u)) not in observed]
            if one_way:
                for model in model_names:
                    forward=np.array([float(index[u,v][model]) for u,v in one_way])
                    reverse=np.array([float(index[v,u][model]) for u,v in one_way])
                    orientations.append({'seed':seed,'group':name,'model':model,'n_one_way_dyads':len(one_way),
                        'paired_direction_win_rate_ties_half':float(np.mean((forward>reverse)+.5*(forward==reverse)))})
        positive_write_csv(dest/'group_pairs.csv',memberships)
        positive_write_csv(dest / 'metrics.csv', records)
        positive_write_csv(dest / 'groups.csv', counts)
        positive_write_csv(dest/'orientation_metrics.csv',orientations)
        all_metrics.extend(records)
        all_counts.extend(counts)
        all_orientation.extend(orientations)

        full,y_full=build_group_blocks(test,masks['all'],matching,observed,'matched_plus_reverse')
        assert set(map(tuple,full.tolist()))==set(index)
        for model in model_names:
            actual=next(r for r in records if r['group']=='all' and r['scheme']=='matched_plus_reverse' and r['model']==model)
            for key in ('average_precision','roc_auc','f1','recall'):
                if not np.isclose(actual[key],float(saved_metrics[model][key]),atol=1e-12,rtol=0):
                    raise ValueError('Fullcase failed to reproduce original metric')

    positive_write_csv(out/'metrics_all_seeds.csv',all_metrics)
    numeric=['n_positive','n_negative','positive_prevalence','average_precision','roc_auc','f1',
             'positive_recall_at_fixed_validation_threshold',
             'negative_false_positive_rate_at_fixed_validation_threshold','specificity','balanced_accuracy']
    positive_write_csv(out/'metrics_summary.csv',aggregate(all_metrics,['group','scheme','model'],numeric))
    positive_write_csv(out/'groups_all_seeds.csv',all_counts)
    nonempty=[r for r in all_counts if r['n_positive']]
    positive_write_csv(out/'groups_summary.csv',aggregate(nonempty,['group','scheme'],[
        'n_positive','n_negative','positive_prevalence','mean_positive_two_hop',
        'fraction_positive_with_two_hop','mean_positive_cosine']))
    positive_write_csv(out/'orientation_all_seeds.csv',all_orientation)
    positive_write_csv(out/'orientation_summary.csv',aggregate(all_orientation,['group','model'],[
        'n_one_way_dyads','paired_direction_win_rate_ties_half']))
    after={str(p.relative_to(results)):positive_file_hash(p) for p in sorted(source_paths)}
    if before != after:
        raise RuntimeError('Source artifacts changed during audit')
    positive_write_json(out/'source_checksums.json',before)
    result={'completed':True,'version':POSITIVE_VERSION,'seeds':seeds,'seconds':time.perf_counter()-started,
        'source_results_unchanged':True,'source_files_hashed':len(before),'trained_new_models':False,
        'original_full_positive_set_preserved':True,'model_scores_and_validation_thresholds_unchanged':True,
        'semantic_threshold_fit':'train positive only','groups_selected_using_model_test_scores':False,
        'n_metric_rows':len(all_metrics),'limitations':[
          'Difficulty groups are context/text proxies, not guaranteed hard examples.',
          'Subsets are stress tests; do not replace the full original benchmark.',
          'Groups overlap except documented semantic/structural partitions.',
          'Balanced matched case has AP baseline 0.5; reverse-enriched prevalence varies by group.',
          'Cold endpoints and low cosine can make absent matched negatives less informative too.',
          'Snapshot reconstruction, not future prediction; temporal text provenance unresolved.']}
    positive_write_json(out/'run_status.json',result)
    return result

def threshold_read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def threshold_write(path,values):
    values = list(values)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)

def threshold_save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def threshold_fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def threshold_arrays(y,s):
    y = np.asarray(y)
    s = np.asarray(s, float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or (not len(y)):
        raise ValueError('Aligned nonempty vectors required')
    if not np.all((y == 0) | (y == 1)) or len(np.unique(y)) != 2:
        raise ValueError('Both binary classes required')
    if not np.isfinite(s).all():
        raise ValueError('Finite scores required')
    return y.astype(np.int8),s

# [LOGIC] Một dãy điểm có thể cho quyết định khác nhau khi thay ngưỡng.
# Đầu vào: nhãn/điểm VALIDATION và ngưỡng F1 đã chọn ở core; không nhận nhãn test.
# Xử lý: giữ F1 gốc; tìm BA lớn nhất và recall lớn nhất dưới điều kiện FPR<=10%.
# Vì sao: cần cân đối tìm cạnh thật với báo nhầm; FPR10 KHÔNG phải đặt threshold=0,10.
# Đầu ra: ba ngưỡng; ràng buộc trên validation không bảo đảm mọi test cũng đạt FPR<=10%.
# [BỔ SUNG SAU GÓP Ý] Giữ ngưỡng F1 đã chọn trên validation, thêm ngưỡng balanced accuracy cao nhất
# và ngưỡng đạt recall cao nhất trong giới hạn FPR 10% trên validation.
def select_thresholds(y_val,s_val,original_threshold):
    """Chỉ nhận validation: không nhận model/cặp/nhãn test.

    Quét các nhóm điểm hòa; thêm ứng viên dự đoán tất cả âm. Ties BA chọn
    ngưỡng cao hơn. FPR10 chọn recall lớn nhất, rồi FPR thấp nhất, ngưỡng cao nhất.
    """
    y,s=threshold_arrays(y_val,s_val)
    if not np.isfinite(original_threshold):
        raise ValueError('Finite original threshold required')
    maximum=float(s.max())
    if maximum == np.finfo(float).max:
        raise ValueError('Scores too large to represent all-negative threshold')
    above=np.nextafter(maximum,np.inf)
    order = np.argsort(-s, kind='stable')
    ys = y[order]
    ss = s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0)+1,len(s)]
    tp = np.r_[0, np.cumsum(ys)[ends - 1]]
    fp = np.r_[0, ends - tp[1:]]
    thresholds=np.r_[above,ss[ends-1]]
    tpr = tp / y.sum()
    fpr = fp / (len(y) - y.sum())
    ba = (tpr + 1 - fpr) / 2
    best=max(range(len(thresholds)),key=lambda i:(float(ba[i]),float(thresholds[i])))
    eligible=np.flatnonzero(fpr<=.10+1e-15)
    constrained=max(eligible,key=lambda i:(float(tpr[i]),-float(fpr[i]),float(thresholds[i])))
    return {'f1_validation':float(original_threshold),
        'balanced_accuracy_validation':float(thresholds[best]),
        'fpr10_validation':float(thresholds[constrained])}

def measure(y,s,threshold):
    y, s = threshold_arrays(y, s)
    pred = s >= threshold
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    p = int(y.sum())
    n = len(y) - p
    tn = n - fp
    fn = p - tp
    tpr = tp / p
    fpr = fp / n
    return {'n_pairs':len(y),'n_positive':p,'n_negative':n,'positive_prevalence':p/len(y),
        'roc_auc':float(roc_auc_score(y,s)),'average_precision':float(average_precision_score(y,s)),
        'threshold_from_validation':float(threshold),'positive_recall':tpr,'negative_false_positive_rate':fpr,
        'specificity':1-fpr,'balanced_accuracy':(tpr+1-fpr)/2,
        'precision':tp/(tp+fp) if tp+fp else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'true_positive':tp,'false_positive':fp,'true_negative':tn,'false_negative':fn}

# Giữ nguyên điểm; so ngưỡng F1, BA và FPR10 được chọn trên validation.
# [LOGIC] So chính sách ra quyết định, không so các mô hình vừa huấn luyện khác nhau.
# Đầu vào: điểm validation/test và ngưỡng F1 của lần chạy đã hoàn tất.
# Xử lý: chọn ngưỡng trên validation, áp lên CÙNG điểm test của từng model/profile.
# Vì sao: chỉ đổi threshold thì TP/FP/FN/TN đổi, còn AP/AUC từ thứ tự điểm giữ nguyên.
# Đầu ra: threshold_audit_results với metric từng seed và bảng mean/sample SD.
def run_threshold_audit(results,out):
    started = time.perf_counter()
    results = Path(results).resolve()
    out = ensure_separate_output(out, [results])
    status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    if not status.get('completed'):
        raise ValueError('Completed source results required')
    seeds = validate_seeds(status['seeds'])
    files = [results / 'run_status.json']
    for seed in seeds:
        f=results/f'seed{seed}';files.extend([f/'validation_predictions.csv',f/'validation_metrics.csv',
            f/'random/test_predictions.csv',f/'joint_matched/test_predictions.csv'])
    require_files(files)
    hashes = {str(p.relative_to(results)): threshold_fingerprint(p) for p in files}
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for seed in seeds:
        f = results / f'seed{seed}'
        dest = out / f'seed{seed}'
        dest.mkdir()
        val = threshold_read(f / 'validation_predictions.csv')
        y = np.array([int(r['label']) for r in val])
        models=[k for k in val[0] if k not in ('u','v','label')]
        original={r['model']:float(r['threshold_from_validation']) for r in threshold_read(f/'validation_metrics.csv')}
        chosen = {}
        vrows = []
        for model in models:
            s = np.array([float(r[model]) for r in val])
            chosen[model] = select_thresholds(y, s, original[model])
            for policy, t in chosen[model].items():
                vrows.append({'seed': seed, 'model': model, 'policy': policy, **measure(y, s, t)})
        threshold_save_json(dest / 'thresholds.json', chosen)
        threshold_write(dest / 'validation_metrics.csv', vrows)
        records=[]
        for profile in ('random','joint_matched'):
            test = threshold_read(f / profile / 'test_predictions.csv')
            yt = np.array([int(r['label']) for r in test])
            for model in models:
                s=np.array([float(r[model]) for r in test])
                for policy,t in chosen[model].items():
                    records.append({'seed':seed,'profile':profile,'model':model,'policy':policy,**measure(yt,s,t)})
        threshold_write(dest / 'metrics.csv', records)
        all_rows.extend(records)
    threshold_write(out/'metrics_all_seeds.csv',all_rows)
    grouped=defaultdict(list)
    for r in all_rows:
        grouped[r['profile'], r['model'], r['policy']].append(r)
    summaries=[]
    keys=('roc_auc','average_precision','positive_recall','negative_false_positive_rate','balanced_accuracy','precision','f1')
    for (profile,model,policy),rr in grouped.items():
        row={'profile':profile,'model':model,'policy':policy,'n_seeds':len(rr)}
        for key in keys:
            # Tính metric từng seed rồi lấy trung bình; mean(F1) không phải F1(mean(P),mean(R)).
            a = np.array([r[key] for r in rr])
            row[key + '_mean'] = float(a.mean())
            row[key+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
        summaries.append(row)
    threshold_write(out/'metrics_summary.csv',summaries)
    if hashes != {str(p.relative_to(results)): threshold_fingerprint(p) for p in files}:
        raise RuntimeError('Source predictions changed')
    threshold_save_json(out/'source_checksums.json',hashes)
    result={'completed':True,'seeds':seeds,'source_unchanged':True,'new_models_trained':False,
        'selection_split':'validation_only','target_fpr_is_validation_constraint_not_test_guarantee':True,
        'n_rows':len(all_rows),'seconds':time.perf_counter()-started}
    threshold_save_json(out / 'run_status.json', result)
    return result

PROPOSAL_VERSION = "proposal-aligned-exports-v1"
PROPOSAL_GROUP_SLICES = {"structure": (0, 7), "embedding": (7, 71), "text": (71, 74)}
PROPOSAL_ERROR_FIELDS = ["seed", "profile", "model", "error_type", "u", "v", "label",
                "prediction", "score", "threshold_from_validation",
                "directed_two_hop_paths", "sbert_cosine"]

def proposal_sha256(path):
    """Dấu vân tay nội dung để chứng minh nguồn không bị sửa khi xuất bảng."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def proposal_read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def proposal_csv_bytes(rows, fields=None):
    """CSV BOM đọc được trong Excel; luôn giữ header kể cả không có FP/FN."""
    rows = list(rows)
    fields = fields or list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")

def proposal_json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")

def proposal_feature_names():
    """Đọc schema S/T từ AST, không import entry legacy hay thực thi thí nghiệm.

    [PROPOSAL: mục 6, 8.2] E có32 tích source[u]*target[v] và32 sai khác tuyệt
    đối; ý nghĩa mỗi chiều là toạ độ ẩn, không tự gán thành khái niệm ngôn ngữ.
    """
    definitions = {}
    code = Path(__file__).with_name("run_pipeline.py")
    for node in ast.parse(code.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("S_NAMES", "T_NAMES"):
                definitions[target.id] = ast.literal_eval(node.value)
    names = (definitions["S_NAMES"] + [f"role_product_{i}" for i in range(32)]
             + [f"role_absdiff_{i}" for i in range(32)] + definitions["T_NAMES"])
    if len(names) != 74 or len(set(names)) != 74:
        raise ValueError("Feature schema must contain exactly74 distinct Fusion columns")
    return names

def proposal_source_inventory(results, positive):
    """Chặn kết quả thiếu seed/dở dang trước khi tạo output.

    Tên nguồn lưu tương đối theo results/ và positive/ để gói có thể di chuyển.
    Hash mọi tệp thực sự dùng, kể cả metric làm đối chiếu confusion matrix.
    """
    results, positive = Path(results).resolve(), Path(positive).resolve()
    require_files([results / "run_status.json", positive / "run_status.json"])
    status = json.loads((results / "run_status.json").read_text(encoding="utf-8"))
    audit = json.loads((positive / "run_status.json").read_text(encoding="utf-8"))
    if not status.get("completed") or not audit.get("completed"):
        raise ValueError("Both source runs must be completed")
    seeds = validate_seeds(status.get("seeds", []))
    if set(validate_seeds(audit.get("seeds", []))) != set(seeds):
        raise ValueError("Positive audit must cover all seeds in source results")
    directories = {p.name for p in results.glob("seed*") if p.is_dir()}
    if directories != {f"seed{s}" for s in seeds}:
        raise ValueError("Source seed directories must exactly match declared seeds")
    paths = {"results/run_status.json": results / "run_status.json",
             "positive/run_status.json": positive / "run_status.json",
             "results/metrics_summary.csv": results / "metrics_summary.csv",
             "positive/metrics_summary.csv": positive / "metrics_summary.csv",
             "code/run_pipeline.py": Path(__file__).with_name("run_pipeline.py")}
    for seed in seeds:
        for name in ("classifiers.joblib", "joint_matched/test_predictions.csv",
                     "joint_matched/metrics.csv"):
            paths[f"results/seed{seed}/{name}"] = results / f"seed{seed}" / name
    require_files(paths.values())
    return seeds, paths

# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:589-597.
# error_rows = []
# if 'Fusion_RF' in test_predictions:
#     score = test_predictions['Fusion_RF']
#     predicted = score >= thresholds['Fusion_RF']
#     for error_type, mask in [('false_positive', (test_y == 0) & predicted),
#                              ('false_negative', (test_y == 1) & ~predicted)]:
#         indices = np.flatnonzero(mask)
#         indices = indices[np.argsort(-score[indices] if error_type == 'false_positive' else score[indices])][
#             :20]
# [SAU GÓP Ý] Chuyển việc chọn ví dụ lỗi sang bước đọc dự đoán joint_matched đã lưu.
# Vẫn tách FP/FN theo ngưỡng validation và lấy tối đa 20 cặp mỗi loại; thêm số đếm confusion.
def proposal_derive_errors(predictions, threshold, seed):
    """[PROPOSAL: RQ3, TN4] Đọc nguyên điểm và ngưỡng validation để gắn FP/FN.

    Chọn tối đa20 FP điểm cao nhất và20 FN điểm thấp nhất mỗi seed để minh hoạ.
    Đây là ví dụ sai rõ theo score, KHÔNG phải mẫu đại diện thống kê và không
    dùng để chỉnh ngưỡng/mô hình. Nhãn âm chỉ là chưa thấy cạnh trong snapshot.
    """
    if not np.isfinite(threshold):
        raise ValueError("Validation threshold must be finite")
    confusion = {"true_positive": 0, "false_positive": 0,
                 "true_negative": 0, "false_negative": 0}
    errors, seen = [], set()
    for source_row in predictions:
        u, v = int(source_row["u"]), int(source_row["v"])
        if u == v or (u, v) in seen:
            raise ValueError("Prediction pairs must be distinct and non-self")
        seen.add((u, v))
        label = int(source_row["label"])
        score = float(source_row["Fusion_RF"])
        twohop = float(source_row["Directed_TwoHop"])
        cosine = float(source_row["Text_SBERT"])
        if label not in (0, 1) or not np.isfinite([score, twohop, cosine]).all():
            raise ValueError("Invalid label or non-finite saved prediction")
        if not 0 <= score <= 1:
            raise ValueError("Fusion probability must lie in[0,1]")
        prediction = int(score >= threshold)
        key = ("true_positive" if label and prediction else
               "false_negative" if label else "false_positive" if prediction else "true_negative")
        confusion[key] += 1
        if label != prediction:
            errors.append(dict(zip(PROPOSAL_ERROR_FIELDS, [seed, "joint_matched", "Fusion_RF",
                "FP" if prediction else "FN", u, v, label, prediction, score, threshold,
                twohop, cosine])))
    errors.sort(key=lambda row: (0 if row["error_type"] == "FP" else 1,
        -row["score"] if row["error_type"] == "FP" else row["score"], row["u"], row["v"]))
    selected = ([r for r in errors if r["error_type"] == "FP"][:20]
                + [r for r in errors if r["error_type"] == "FN"][:20])
    return errors, selected, confusion

# [LOGIC] Biến kết quả có sẵn thành các bằng chứng trả lời câu hỏi của proposal.
# Đầu vào: RF đã fit, importance, điểm/ngưỡng test và các bảng tổng hợp/phân nhóm.
# Xử lý: tính chênh Fusion-baseline, gộp importance và lấy ví dụ FP/FN; không fit/predict.
# Vì sao: báo cáo phải truy lại được số nguồn; importance là mô tả RF, không phải nhân quả.
# Đầu ra: byte CSV/JSON trong bộ nhớ và ngưỡng đã lưu; chưa ghi đè file nào.
# [GIỮA KỲ - CODE CŨ] Midterm1/code/run_pipeline.py:636-641.
# importance = []
# for name, fitted in learned.items():
#     if hasattr(fitted['model'], 'feature_importances_'):
#         importance += [{'model': name, 'feature': feature, 'impurity_importance': float(value)}
#                        for feature, value in
#                        zip(group_names[fitted['group']], fitted['model'].feature_importances_)]
# [SAU GÓP Ý] Giữa kỳ ghi impurity importance cho các RF theo từng seed lúc chạy pipeline.
# Bước dưới đọc Fusion RF đã lưu, kiểm 74 đặc trưng và tổng hợp importance theo nhóm.
def proposal_derive(results, positive, seeds):
    """Tính toàn bộ bảng trong bộ nhớ trước khi ghi; không gọi fit/predict.

    [RQ3] Impurity importance là mô tả fittedRF. Nhóm64 chiều có lợi thế số
    chiều và tương quan; không diễn giải phần trăm như đóng góp nhân quả.
    [RQ1/RQ2] Xuất số liệu kiểm định giả thuyết, giữ nguyên protocol/tỷ lệ lớp.
    """
    names, vectors, thresholds, errors, selected, confusion_rows = proposal_feature_names(), [], {}, [], [], []
    for seed in seeds:
        folder = Path(results) / f"seed{seed}"
        saved = joblib.load(folder / "classifiers.joblib")
        model = saved["learned"]["Fusion_RF"]["model"]
        values = np.asarray(model.feature_importances_, dtype=float)
        if values.shape != (74,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"seed{seed}: expected74 finite nonnegative RF importances")
        np.testing.assert_allclose(values.sum(), 1., atol=1e-12)
        vectors.append(values)
        threshold = float(saved["thresholds"]["Fusion_RF"])
        thresholds[str(seed)] = threshold
        predictions = proposal_read_csv(folder / "joint_matched/test_predictions.csv")
        all_errors, examples, confusion = proposal_derive_errors(predictions, threshold, seed)

        metric = [r for r in proposal_read_csv(folder / "joint_matched/metrics.csv")
                  if r["model"] == "Fusion_RF" and r["split"] == "test"]
        if len(metric) != 1:
            raise ValueError(f"seed{seed}: expected exactly one Fusion test metric")
        if any(int(metric[0][key]) != value for key, value in confusion.items()):
            raise ValueError(f"seed{seed}: confusion matrix differs from original metrics")
        if not np.isclose(float(metric[0]["threshold_from_validation"]), threshold, rtol=0, atol=1e-12):
            raise ValueError(f"seed{seed}: validation threshold mismatch")
        errors.extend(all_errors)
        selected.extend(examples)
        confusion_rows.append({"seed": seed, "profile": "joint_matched", "model": "Fusion_RF",
            "n_pairs": len(predictions), "threshold_from_validation": threshold, **confusion})
    matrix = np.stack(vectors)
    ddof = 1 if len(seeds) > 1 else 0
    rows = []
    for index, name in enumerate(names):
        group = next(label for label, (start, stop) in PROPOSAL_GROUP_SLICES.items() if start <= index < stop)
        rows.append({"feature_index": index, "feature": name, "group": group,
            "n_seeds": len(seeds), "importance_mean": float(matrix[:, index].mean()),
            "importance_std": float(matrix[:, index].std(ddof=ddof)),
            **{f"importance_seed{seed}": float(matrix[i, index]) for i, seed in enumerate(seeds)}})
    groups = []
    for label, (start, stop) in PROPOSAL_GROUP_SLICES.items():
        values = matrix[:, start:stop].sum(axis=1)
        groups.append({"group": label, "feature_count": stop - start, "n_seeds": len(seeds),
            "importance_mean": float(values.mean()), "importance_std": float(values.std(ddof=ddof)),
            "percentage_mean": float(100 * values.mean()),
            **{f"importance_seed{seed}": float(values[i]) for i, seed in enumerate(seeds)}})
    main = proposal_read_csv(Path(results) / "metrics_summary.csv")
    sparse = proposal_read_csv(Path(positive) / "metrics_summary.csv")
    if any(int(r["n_seeds"]) != len(seeds) for r in main + sparse):
        raise ValueError("Summary seed coverage differs from source run")
    lookup = {(r["profile"], r["model"]): r for r in main}
    sparse_lookup = {(r["group"], r["scheme"], r["model"]): r for r in sparse}
    def delta(profile, baseline):
        return {metric: float(lookup[profile, "Fusion_RF"][f"{metric}_mean"])
                - float(lookup[profile, baseline][f"{metric}_mean"])
                for metric in ("average_precision", "roc_auc", "f1")}
    h2 = {}
    for group in ("structure_no_twohop", "both_weak"):
        a = sparse_lookup[group, "matched_plus_reverse", "Fusion_RF"]
        b = sparse_lookup[group, "matched_plus_reverse", "Structure_DirectedWalk_RF"]
        h2[group] = {metric: float(a[f"{metric}_mean"]) - float(b[f"{metric}_mean"])
                     for metric in ("average_precision", "roc_auc", "f1")}
    assessment = {"scope": "directed snapshot reconstruction; not temporal forecasting",
        "H1": {"fusion_minus_structural_rf_joint": delta("joint_matched", "Structural_RF"),
               "fusion_minus_no_text_joint": delta("joint_matched", "Structure_DirectedWalk_RF"),
               "interpretation": "Conditional evidence only; inspect all baseline/profile metrics, no universal superiority or significance claim"},
        "H2": {"fusion_minus_no_text_matched_plus_reverse": h2,
               "interpretation": "Small/inconsistent gains do not establish a robust text advantage"},
        "RQ3": {"importance": "RF impurity importance is descriptive and dimension/correlation biased; not causal",
                "errors": "At most20FP and20FN per seed, chosen by extreme score for qualitative inspection"},
        "standard_deviation": "Sample ddof1 for>=2seeds; std0 for a single seed, not an uncertainty estimate",
        "temporal_text_provenance_verified": False}
    plan = {"original_proposal_experiments": {
        "TN1": "Compare baselines/Fusion/three ablations on identical pairs and context per seed",
        "TN2": "Sparse directed two-hop=0 analysis with matched negatives; compare Fusion versus no-text",
        "TN3": "Repeat each experiment across declared seeds; mean and sample standard deviation",
        "TN4": "RF impurity importance and at most20FP/20FN examples per seed"},
        "teacher_feedback_extensions": {
        "BT1": "Directed dyad-blocked split/context leakage audit and label-shuffle control",
        "BT2": "Random versus joint-matched absent negatives plus reverse negatives; positive/negative difficulty",
        "BT3": "Directed GraphSAGE-style baseline on the same splits and evaluation pairs",
        "BT4": "Sampled ranking1:10/1:100 and validation-only balanced-accuracy/FPR10 threshold audit"},
        "class_ratio_warning": "Main test adds reverse negatives to absent-dyad1:1; balanced_matched audit alone is1:1",
        "task": "directed static snapshot link reconstruction"}
    outputs = {
        "importance_all74.csv": proposal_csv_bytes(rows),
        "importance_top8.csv": proposal_csv_bytes(sorted(rows, key=lambda r: (-r["importance_mean"], r["feature_index"]))[:8]),
        "importance_group_summary.csv": proposal_csv_bytes(groups),
        "error_examples_all_seeds.csv": proposal_csv_bytes(errors, PROPOSAL_ERROR_FIELDS),
        "error_examples_selected.csv": proposal_csv_bytes(selected, PROPOSAL_ERROR_FIELDS),
        "confusion_all_seeds.csv": proposal_csv_bytes(confusion_rows),
        "rq1_comparison.csv": proposal_csv_bytes(main),
        "rq2_sparse_comparison.csv": proposal_csv_bytes([r for r in sparse if r["group"] in
            ("structure_no_twohop", "both_weak") and r["model"] in
            ("Structural_RF", "Structure_Text_RF", "Structure_DirectedWalk_RF", "Fusion_RF")]),
        "hypothesis_assessment.json": proposal_json_bytes(assessment),
        "experimental_plan.json": proposal_json_bytes(plan)}
    return outputs, thresholds

# Tổng hợp bảng bằng chứng, importance và lỗi FP/FN từ kết quả có sẵn.
# [LOGIC] Chỉ ghi bằng chứng sau khi đã tính và kiểm tra xong nguồn.
# Đầu vào: hai thư mục kết quả nguồn và output mới/tách riêng.
# Xử lý: hash nguồn trước/sau, gọi proposal_derive rồi ghi CSV/JSON cùng provenance.
# Vì sao: phát hiện nguồn bị đổi; hash code cũng đổi khi sửa chú thích nên giữ riêng kết quả cũ.
# Đầu ra: proposal_evidence; kiểm tra hash không xác minh được cutoff thời gian của văn bản.
def export_proposal(results, positive, output):
    """Xuất mới; sourcehash trước/sau phải trùng và completed chỉ sau khi ghi đủ."""
    results, positive = Path(results).resolve(), Path(positive).resolve()
    output = ensure_separate_output(output, [results, positive])
    seeds, paths = proposal_source_inventory(results, positive)
    before = {name: proposal_sha256(path) for name, path in paths.items()}
    outputs, thresholds = proposal_derive(results, positive, seeds)
    after = {name: proposal_sha256(path) for name, path in paths.items()}
    if before != after:
        raise ValueError("Source files changed during read-only proposal export")
    output.mkdir(parents=True, exist_ok=True)
    for name, value in outputs.items():
        (output / name).write_bytes(value)
    provenance = {"version": PROPOSAL_VERSION, "seeds": seeds, "completed": True,
        "method": "Read saved estimators/predictions only; no refit, no predict, no threshold selection",
        "all_source_hashes_unchanged": True, "source_sha256": before,
        "output_sha256": {name: proposal_sha256(output / name) for name in outputs},
        "feature_group_slices_zero_based_half_open": PROPOSAL_GROUP_SLICES,
        "thresholds_from_saved_models": thresholds, "prediction_rule": "score>=threshold",
        "script_sha256": proposal_sha256(Path(__file__)), "temporal_text_provenance_verified": False}
    (output / "evidence_provenance.json").write_bytes(proposal_json_bytes(provenance))
    return provenance

CODE=Path(__file__).resolve().parent

def report_read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

# Tạo bản tổng hợp Markdown từ các bảng; không xuất Word/PDF.
# [LOGIC] Gom các bảng đã có thành một bản đọc nhanh cho người xem kết quả.
# Đầu vào: thư mục output chứa core, phân nhóm, ngưỡng và bằng chứng đã xuất.
# Xử lý: đọc đúng dòng/profile, chèn số thực vào nội dung tóm tắt; không học mô hình.
# Đầu ra: BAO_CAO_PHAN_HOI_GOP_Y.md; đây là Markdown, không phải bản Word/PDF nộp bài.
# [BỔ SUNG SAU GÓP Ý] Đọc bảng kết quả đã kiểm tra để tạo bản tóm tắt Markdown theo protocol có hướng.
def build_report(out):
    """Chỉ dùng số thật từ các bảng đã kiểm tra, không chèn số dự kiến."""
    stats=json.loads((out/'results/graph_stats.json').read_text(encoding='utf-8'))
    # [GIỮA KỲ - CODE CŨ] Midterm1/code/summarize_results.py:63-67.
    # metrics = read_csv(folder / 'metrics.csv')
    # test = metrics.loc[metrics.split.eq('test')].copy()
    # ranking = read_csv(folder / 'ranking_metrics.csv')
    # # Ghép chỉ số phân loại và ranking bằng tên mô hình, tránh ghép nhầm hàng.
    # merged = test.merge(ranking, on='model', validate='one_to_one')
    # [SAU GÓP Ý] Kết quả giữa kỳ ghép classification và ranking theo model. Hiện run_pipeline.py
    # lưu hai bảng riêng. Báo cáo đọc từng bảng và tra theo cả profile lẫn model.
    summary = report_read(out / 'results/metrics_summary.csv')
    rank = report_read(out / 'results/ranking_summary.csv')
    thresholds=report_read(out/'threshold_audit_results/metrics_summary.csv')
    seeds=json.loads((out/'results/run_status.json').read_text(encoding='utf-8'))['seeds']
    lookup={(r['profile'],r['model']):r for r in summary}
    lines=['# G05 A.2 — Khôi phục liên kết trong snapshot Bluesky có hướng','',
        'Bản hoàn thiện theo feedback: kiểm tra cạnh bị ẩn, âm khó, phạm vi snapshot và baseline GNN.',
        f"Dữ liệu: {stats['n_users']:,} tài khoản, {stats['n_edges']:,} cạnh có hướng; seed {', '.join(map(str,seeds))}.",
        '', '## 1. Phạm vi và experimental plan', '',
        '- Giữ dữ liệu gốc làm đáp án. Chia dyad, giữ cả hai hướng cùng block; chỉ context được dùng tính graph features, directed walk và message passing.',
        '- Train/validation: joint matched + reverse. Chọn cấu hình bằng AP validation và giữ nguyên model khi đổi tập test; ngưỡng F1 gốc giữ nguyên để đối chiếu.',
        '- TN1 của proposal: so baseline/Fusion và ba ablation trên cùng context/cặp/nhãn trong từng seed.',
        '- TN2 của proposal: phân tích nhóm không có đường đi hai bước có hướng; so Fusion với biến thể bỏ text.',
        '- TN3 của proposal: lặp các seed đã khai báo, tổng hợp mean và sample standard deviation.',
        '- TN4 của proposal: impurity importance của RF; tối đa20FP và20FN mỗi seed từ điểm/ngưỡng đã lưu.',
        '- BT1–BT4 theo feedback: kiểm tra dyad/context và xáo nhãn; âm joint matched+reverse và cả độ khó dương; GNN cùng split; ranking1:10/1:100 và ngưỡng validation BA/FPR10.',
        '', '## 2. Baseline và proposed method', '',
        'Fusion RF nối 7 đặc trưng cấu trúc có hướng, 64 đặc trưng cặp directed-walk và 3 đặc trưng văn bản. SBERT 384 chiều/node đóng băng, có kiểm tra mapping/hash, không học nhãn cạnh. Baseline GNN là GraphSAGE-style có incoming/outgoing riêng và decoder source/target; cùng split và cặp đánh giá.',
        '', '| Phương pháp | AP joint+reverse trung bình ± std | ROC-AUC | F1 ngưỡng gốc |',
        '|---|---:|---:|---:|']
    for model in ('Structural_RF','Structure_DirectedWalk_RF','Structure_Text_RF','DirectedWalk_Text_RF','Fusion_RF','Directed_GraphSAGE'):
        r=lookup['joint_matched',model]
        sd=float(r['average_precision_std']) if r['average_precision_std'] else 0.
        lines.append(f"| {model} | {float(r['average_precision_mean']):.4f} ± {sd:.4f} | {float(r['roc_auc_mean']):.4f} | {float(r['f1_mean']):.4f} |")
    a = lookup['random', 'Fusion_RF']
    b = lookup['joint_matched', 'Fusion_RF']
    lines+=['', f"Cùng model Fusion: AP random+reverse={float(a['average_precision_mean']):.4f}; joint+reverse={float(b['average_precision_mean']):.4f}. Hai tập có cùng dương, âm đảo chiều và tỷ lệ lớp; độ khó âm absent-dyad ảnh hưởng rõ điểm số.",
        f"Trong ablation, Fusion so với bỏ văn bản có chênh AP {float(b['average_precision_mean'])-float(lookup['joint_matched','Structure_DirectedWalk_RF']['average_precision_mean']):.4f}. Đây là chênh lệch nhỏ; chưa đủ để khẳng định chắc chắn lợi ích bổ sung văn bản trong protocol khó này chỉ từ các giá trị trung bình.",
        'Dấu ± là độ lệch chuẩn mẫu giữa seed, không phải CI 95%. AP không phải accuracy. Không so trực tiếp các bảng có tỷ lệ lớp khác nhau để quy về chất lượng model.',
        '', '## 3. Ngưỡng phân loại và lỗi báo nhầm', '',
        'Giữ nguyên điểm/model; chỉ dùng validation để chọn operating point. FPR10 ràng buộc trên validation, không bảo đảm FPR test<=10%.',
        '', '| Ngưỡng Fusion trên joint+reverse | Recall dương | FPR trên âm | Balanced accuracy | F1 |',
        '|---|---:|---:|---:|---:|']
    for r in thresholds:
        if r['profile']=='joint_matched' and r['model']=='Fusion_RF':
            lines.append(f"| {r['policy']} | {float(r['positive_recall_mean']):.2%} | {float(r['negative_false_positive_rate_mean']):.2%} | {float(r['balanced_accuracy_mean']):.4f} | {float(r['f1_mean']):.4f} |")
    lines+=['', 'Ngưỡng F1 không mặc nhiên phù hợp đề xuất follow. Cần đọc recall dương cùng FPR và Precision@K; thêm bảng này không làm AP/AUC đổi và không thay bảng ngưỡng gốc.',
        '', '## 4. Ranking và độ khó dương', '',
        '| Phương pháp, ứng viên 1:100 | MRR | Recall@10 | Precision@10 |', '|---|---:|---:|---:|']
    for r in rank:
        if r['profile']=='ratio100' and r['model'] in ('Structural_LR','Text_SBERT','Structural_RF','Structure_Text_RF','Fusion_RF','Directed_GraphSAGE'):
            lines.append(f"| {r['model']} | {float(r['mrr_mean']):.4f} | {float(r['recall_at_10_mean']):.4f} | {float(r['precision_at_10_mean']):.4f} |")
    lines+=['', 'Ứng viên chặn cả dyad của âm train/validation đã dùng; ratio10 là tập con ratio100. Chỉ source có test dương được đánh giá; thiếu ứng viên được ghi shortfall, không lặp mẫu.',
        '', '| Nhóm dương với âm ghép 1:1 | AP Fusion | ROC-AUC Fusion |', '|---|---:|---:|']
    for r in report_read(out/'positive_audit_results/metrics_summary.csv'):
        if r['scheme']=='balanced_matched' and r['model']=='Fusion_RF' and r['group'] in ('all','structure_no_twohop','both_weak','both_strong','cold_endpoint'):
            lines.append(f"| {r['group']} | {float(r['average_precision_mean']):.4f} | {float(r['roc_auc_mean']):.4f} |")
    lines+=['', 'Các nhóm dương dựa trên context và quantile TRAIN, không chọn bằng lỗi test. Đây là chỉ báo độ khó, không bảo đảm mọi cạnh trong nhóm đều khó. Nhóm nhỏ là stress test; full test vẫn giữ nguyên.',
        '', '## 5. RQ3 và kết luận giả thuyết', '',
        'Bảng importance và ví dụ FP/FN thực tế nằm trong proposal_evidence/. Hai cờ có text là hằng trên cohort này nên importance bằng0. RF impurity importance chịu ảnh hưởng số chiều và tương quan; không diễn giải thành đóng góp nhân quả.',
        'H1 được hỗ trợ có điều kiện theo baseline/protocol; Fusion chưa vượt mọi phương pháp. H2 cần đọc chênh Fusion–no-text trong nhóm no-twohop và both_weak; không suy ra lợi ích text chắc chắn từ chênh trung bình nhỏ. hypothesis_assessment.json giữ chênh thực tế để đối chiếu.',
        '', '## 6. Phản hồi từng góp ý và giới hạn', '',
        '- So sánh/ablation/CN0: có kết quả trong metrics, ablation theo tổ hợp và positive/subgroup audit.',
        '- Leakage cạnh: kiểm tra target/ngược vắng trong context, dyad không giao split, âm không trùng cạnh quan sát; kiểm toán nhãn, đặc trưng, model selection, replay xác suất và toàn bộ bảng tổng hợp.',
        '- Snapshot: toàn bộ tên/phạm vi báo cáo này là khôi phục liên kết; không kết luận dự đoán quan hệ tương lai.',
        '- Âm khó: ghép đồng thời degree, đường đi hai bước và cosine, thêm reverse; có metadata từng cặp/fallback.',
        '- GNN: đã chạy trên cùng split/các cặp. Kết luận ưu thế phải theo metric/protocol, không khẳng định Fusion luôn tốt nhất.',
        '- Timestamp văn bản còn chưa xác minh. Các kiểm tra cấu trúc đã đạt không chứng minh loại trừ mọi leakage thời gian.',
        '- Nonedge là chưa quan sát trong snapshot. Matching dùng đặc trưng của dương để dựng benchmark có điều kiện, không phải phân bố triển khai tự nhiên. Ranking vẫn là lấy mẫu, chưa mọi đích hợp lệ.',
        '', '## Appendix: tái lập và kiểm tra', '',
        'Lệnh chạy duy nhất ở README. run_status.json cấp trên chỉ completed sau đủ tám bước và kiểm toán. Bước07/08 bổ sung TN4/RQ3 bằng cách đọc kết quả, không fit/predict lại.',
        'Xem independent_verification.json trong results/, positive_audit_results/, threshold_audit_results/ và proposal_evidence/; nhật ký từng bước ở logs/.',
        '']
    (out/'BAO_CAO_PHAN_HOI_GOP_Y.md').write_text('\n'.join(lines),encoding='utf-8')

# ĐIỂM BẮT ĐẦU: nhận tham số và gọi các bước theo thứ tự.
def main(argv=None):
    """Chạy từng phần phân tích; không train lại và không sửa dữ liệu gốc.

    [CẤU TRÚC 6 FILE] Các bước phân tích vốn nằm ở nhiều module sau GK nay
    được đưa về summarize_results.py, đúng vai trò tổng hợp của file giữa kỳ.
    --stage positive: phân nhóm dương và ghép cả âm tương ứng.
    --stage threshold: ngưỡng BA/FPR chỉ chọn trên validation.
    --stage export: bảng ablation, importance, FP/FN từ kết quả đã lưu.
    --stage report: bản diễn giải ngắn theo các số đã kiểm tra.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('positive','threshold','export','report'),required=True)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--positive-results','--positive',dest='positive_results',type=Path)
    parser.add_argument('--out','--out-dir',dest='out',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.stage=='report':
        build_report(args.out)
        result={'completed':True,'report':str(args.out/'BAO_CAO_PHAN_HOI_GOP_Y.md')}
    else:
        if args.results is None:
            parser.error('--results is required for this stage')
        if args.stage=='positive':result=run_positive_audit(args.results,args.out)
        elif args.stage=='threshold':result=run_threshold_audit(args.results,args.out)
        else:
            positive=args.positive_results or args.results.parent/'positive_audit_results'
            result=export_proposal(args.results,positive,args.out)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    main()
