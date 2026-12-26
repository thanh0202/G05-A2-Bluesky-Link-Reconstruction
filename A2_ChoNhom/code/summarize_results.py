#!/usr/bin/env python3
"""G05 A.2 — tổng hợp, kiểm tra độ khó, ngưỡng validation và bằng chứng proposal.

Phát triển từ summarize_results.py giữa kỳ: giữ nhiệm vụ tổng hợp, gom các
phân tích bổ sung theo góp ý về đúng file này. Toàn bộ nguồn GK nguyên văn
được lưu cuối file bằng chú thích. Các hàm chỉ đọc model/điểm đã có; không
fit, không đổi split, không dùng nhãn test để chọn ngưỡng."""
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
import sys
CODE_DIR = Path(__file__).resolve().parent
# Các mô-đun đánh giá và huấn luyện nằm cùng thư mục code/.
from run_pipeline import ensure_separate_output, validate_seeds, require_files

# Không nhập module phân tích cũ; các hàm bên dưới là mã Python trực tiếp.



# ==================== CT09 — ĐỘ KHÓ CẢ MẪU DƯƠNG VÀ ÂM ====================
#!/usr/bin/env python3
# [PROPOSAL: mục1 RQ2/H2,9.2; Appendix3 TN2 + feedback khó dương/âm]
# CN0 vô hướng cũ đổi thành directed_twohop=0. So text trên cùng nhóm/cặp:
# Fusion_RF đối chiếu Structure_DirectedWalk_RF. Đọc recall cùng FPR vì
# recallcao có thể kèm báo nhầmcao. Không thay fulltest để làm đẹp số liệu.
# HƯỚNG DẪN ĐỌC FILE: PHÂN TÍCH SAU HUẤN LUYỆN, CẢ DƯƠNG VÀ ÂM.
# Lệnh: python evaluation/summarize_results.py --stage positive --results results --out positive_audit_chay_moi
# Đầu vào: kết quả run_pipeline.py đã hoàn tất, gồm cạnh context/train/test,
# vector văn bản đóng băng, từng cặp âm đã ghép và điểm dự đoán đã lưu.
# Đầu ra: các bảng theo nhóm dương, cặp dương-âm, AP/AUC/TPR/FPR, ngưỡng
# phân nhóm và hash nguồn. File này KHÔNG fit, encode hoặc dự đoán lại model.
# Đọc theo thứ tự: compute_positive_features -> define_difficulty ->
# build_group_blocks -> metrics -> run. Nhóm all giữ đủ dương test gốc.
# Các nhóm ít/nhiều tín hiệu là chỉ báo độ khó; không phải cam kết khó/dễ
# cho mọi mô hình. Các nhóm có thể chồng nhau, không cộng số nhóm với nhau.
# Hai phép thử: balanced_matched có đúng 1 dương : 1 âm absent-dyad;
# matched_plus_reverse thêm âm đảo chiều nên tỷ lệ dương thay đổi.
# Kết quả này vẫn là khôi phục snapshot; chưa kiểm tra thời điểm bài đăng.
# """Kiểm tra độ khó của CẢ cạnh dương bị ẩn và mẫu âm ghép tương đồng.
# 
# Đây là phân tích sau huấn luyện, sử dụng nguyên điểm và ngưỡng validation đã
# lưu. Nhóm dương được định nghĩa bằng context và ngưỡng cosine học từ TRAIN
# dương; tuyệt đối không chọn nhóm theo lỗi/điểm dự đoán trên test. Các nhóm
# chỉ là proxy mức độ thông tin sẵn có, không phải nhãn 'khó' được xác nhận.
# """



GROUPS = ('all', 'structure_no_twohop', 'structure_with_twohop',
          'semantic_low_q25', 'semantic_mid_q25_q75', 'semantic_high_q75',
          'both_weak', 'both_strong', 'cold_endpoint', 'both_weak_warm', 'both_weak_cold')
SCHEMES = ('balanced_matched', 'matched_plus_reverse')
POSITIVE_VERSION = 'positive-negative-matched-block-stress-v1'


# Đọc CSV có BOM thành danh sách dict; chưa biến đổi nhãn hoặc thứ tự cặp.
def positive_read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


# Ghi bảng kiểm tra; tạo thư mục cha, giữ tiếng Việt bằng UTF-8 có BOM.
def positive_write_csv(path, values, fields=None):
    values = list(values)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(values[0]) if values else [])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(values)


# Ghi metadata có dấu tiếng Việt; cấm NaN để tệp kết quả là JSON chuẩn.
def positive_write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


# Chuyển hai cột u,v thành mảng số nguyên (n_pairs, 2), vẫn giữ thứ tự cạnh có hướng.
def positive_pairs_csv(path):
    return np.asarray([(int(r['u']), int(r['v'])) for r in positive_read_csv(path)], np.int64).reshape(-1, 2)


# SHA-256 và số byte làm dấu vân tay: đối chiếu trước/sau để phát hiện nguồn bị đổi.
def positive_file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(part)
    return {'sha256': h.hexdigest(), 'bytes': Path(path).stat().st_size}


# Đầu vào: context (m,2), cặp cần xét (p,2), text (n,d). Trả bốn mảng dài p.
# Không cần nhãn test hoặc điểm model để xác định lượng tín hiệu của một cặp.
# [CAU-TRUC CT09 | TÍN HIỆU DƯƠNG BỊ ẨN] [PROPOSAL RQ2/H2,9.2; Appendix3 TN2]
# [CONG-THUC PA01] Out_C(u)={w:(u,w) trong contextC};
# In_C(v)={w:(w,v) trongC}; two_hop(u,v)=|Out_C(u) giao In_C(v)|.
# source_out_degree=|Out_C(u)|; target_in_degree=|In_C(v)|.
# e'_u=e_u/||e_u||_2; cosine=clip(e'_u.T*e'_v,-1,1).
# Chỉ adjacency context tạo degree/two-hop; không hoàn lại cạnh bị che.
# Mapping/hash text đúng chưa chứng minh cutoff thời gian hợp lệ.

def compute_positive_features(context, pairs, text):
    """Chỉ dùng cạnh CONTEXT; không đưa các cạnh dương bị ẩn trở lại graph."""
    text = np.asarray(text, np.float32)
    if text.ndim != 2 or not np.isfinite(text).all():
        raise ValueError('text must be a finite matrix')
    norms = np.linalg.norm(text, axis=1)
    if np.any(norms <= 0): raise ValueError('Nonzero text vectors required')
    text = text / norms[:, None]
    n = len(text)
    context = np.asarray(context, np.int64).reshape(-1, 2)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if np.any(context < 0) or np.any(context >= n) or np.any(pairs < 0) or np.any(pairs >= n):
        raise ValueError('Node ids out of range')
    # N_out(u) và N_in(v) đều xuất phát từ context. Giao hai tập đếm đường u->w->v.
    outgoing, incoming = [set() for _ in range(n)], [set() for _ in range(n)]
    for u, v in context:
        outgoing[int(u)].add(int(v)); incoming[int(v)].add(int(u))
    return {'two_hop': np.array([len(outgoing[int(u)] & incoming[int(v)]) for u,v in pairs], np.int64),
            'source_out_degree': np.array([len(outgoing[int(u)]) for u,v in pairs], np.int64),
            'target_in_degree': np.array([len(incoming[int(v)]) for u,v in pairs], np.int64),
            'cosine': np.clip(np.sum(text[pairs[:,0]] * text[pairs[:,1]], axis=1), -1., 1.)}


# Nhận đặc trưng dương train và test; trả masks theo nhóm và ngưỡng đã học.
# Chỉ cosine TRAIN tạo Q25/Q75; tuyệt đối không tối ưu nhóm để làm AP test cao/thấp.
# [GK-CU BEGIN GK-CN-SUBGROUPS]
# Nguồn nguyên văn: run_pipeline.py:612-621 (bản giữa kỳ đã nộp).
# [THAY-THE] GK đã có CN=0/CN>=3 và giữ ngưỡng validation. Mới dùng directed two-hop, cosine TRAIN dương và âm ghép theo từng dương; không khẳng định mọi cạnh trong nhóm đều khó.
# Chỉ lưu bằng chú thích; không bỏ dấu # để chạy cùng logic hiện tại.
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
# [GK-CU END GK-CN-SUBGROUPS]

# [CAU-TRUC CT09 | NHÓM ĐỘ KHÓ] [PROPOSAL RQ2/H2; TN2 + feedback cả dương/âm]
# [BO-SUNG] GK không có Q25/Q75, both_weak/cold_endpoint tương ứng; đoạn nguyên
# văn phía trên là phân nhóm CN cũ được thay thế/mở rộng, không phải cùng công thức.
# [CONG-THUC PA02] q25=quantile(cosine_TRAIN_POS,0.25);
# q75=quantile(cosine_TRAIN_POS,0.75), không fit từTEST.
# no_path=[C=0]; low=[cos<=q25]; high=[cos>=q75] AND NOT low;
# mid=NOT low AND NOT high. Loại low khỏihigh giữ partition cả khiq25=q75.
# [CONG-THUC PA03] both_weak=no_path AND low;
# both_strong=NOT no_path AND high;
# cold=[d_out(source)=0] OR [d_in(target)=0], đều tính từcontext.
# both_weak_warm=both_weak AND NOT cold; both_weak_cold=both_weak AND cold.
# Các nhóm có thể giao nhau, không cộng số nhóm như phần rời.
# Cold là thiếu evidence vai trò trong context, không đồng nghĩa người dùng mới.
# Nhóm dựa tín hiệu, không dựa score/lỗi TEST; đây là proxy, không bảo đảm mọi mẫu khó.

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
    # Q25/Q75 được khóa từ TRAIN dương. Phân vị test tuyệt đối không tham gia ở đây.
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
    # Tách ít tín hiệu khỏi thiếu thông tin endpoint: cold nghĩa là source-outdegree=0
    # hoặc target-indegree=0 trong context, không nhất thiết tài khoản mới.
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


# Nhận toàn bộ dương, mask nhóm, ánh xạ từng dương->âm ghép, graph gốc và cách giữ âm.
# Trả pairs (k,2), y (k,) với nhãn giữ nguyên sự thật quan sát của snapshot.
# [CAU-TRUC CT09 | GIỮ CẢ DƯƠNG VÀ ÂM] [PROPOSAL TN2; feedback mẫu âm/dương]
# [CONG-THUC PA04] Với dương nhómG và m(u,v)=(u,w) absent-dyad cùng source:
# balanced_matched=hợp_{p trongG}{(p,1),(m(p),0)}.
# N_pos=|G|; N_neg=|G|; prevalence=1/2 khiG không rỗng.
# matched_plus_reverse thêm{((v,u),0)} khi(u,v) trongG và(v,u) chưa observed.
# N_neg=|G|+N_reverse; prevalence=|G|/(2*|G|+N_reverse).
# Nếu(v,u) đã observed thì nó là dương, không ép thành âm.
# [BO-SUNG] Giữ đúng âm matched ban đầu của từng dương, không đổi âm sau khi xem score.
# Không soAP hai scheme như cùng prevalence; không thay fulltest bằng nhóm dễ hơn.

def build_group_blocks(positive_pairs, mask, match_lookup, observed, scheme):
    """Giữ một âm ghép CÙNG SOURCE cho từng dương; thêm đảo chiều nếu yêu cầu."""
    if scheme not in SCHEMES: raise ValueError('Unknown scheme')
    positive_pairs = np.asarray(positive_pairs, np.int64).reshape(-1,2)
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (len(positive_pairs),):
        raise ValueError('Aligned Boolean mask required')
    selected = positive_pairs[mask]
    values, labels = [], []
    for u0,v0 in selected:
        u,v = int(u0),int(v0)
        if (u,v) not in observed: raise ValueError('Selected positive is not observed')
        if (u,v) not in match_lookup: raise ValueError('Missing matched negative')
        a,b = map(int,match_lookup[u,v])
        if a != u or a == b or (a,b) in observed or (b,a) in observed:
            raise ValueError('Matched negative must be absent dyad with same source')
        values.extend([(u,v),(a,b)]); labels.extend([1,0])
        # Chỉ chiều chưa được quan sát mới là âm. Nếu v->u đã có thật thì nó giữ nhãn dương.
        if scheme == 'matched_plus_reverse' and (v,u) not in observed:
            values.append((v,u)); labels.append(0)
    pairs = np.asarray(values,np.int64).reshape(-1,2); y = np.asarray(labels,np.int8)
    if len(set(map(tuple,pairs.tolist()))) != len(pairs):
        raise ValueError('Repeated pair in group blocks')
    if scheme == 'balanced_matched': assert int(y.sum()) * 2 == len(y)
    return pairs,y


# Đánh giá cùng một ngưỡng lấy từ validation; không chọn ngưỡng riêng cho từng nhóm test.
# Trả chỉ số xếp hạng điểm và confusion để đọc cả phía dương lẫn phía âm.
# [GK-CU BEGIN GK-BINARY-EVALUATION]
# Nguồn nguyên văn: run_pipeline.py:353-368 (bản giữa kỳ đã nộp).
# [GIU-NGUYEN] Metric dùng score liên tục và ngưỡng validation có từ GK. [BO-SUNG] Audit đọc thêm TPR/FPR/specificity/BA để tránh hiểu recall cao là ít báo nhầm.
# Chỉ lưu bằng chú thích; không bỏ dấu # để chạy cùng logic hiện tại.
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
# [GK-CU END GK-BINARY-EVALUATION]

# [CAU-TRUC CT09 | ĐÁNH GIÁ CẢ HAI LỚP] [PROPOSAL mục4,9.2]
# [CONG-THUC PA05] yhat_i=[score_i>=tau_validation];
# TP=sum[y=1 AND yhat=1]; FP=sum[y=0 AND yhat=1];
# TN=sum[y=0 AND yhat=0]; FN=sum[y=1 AND yhat=0].
# Precision=TP/(TP+FP) (0 khi mẫu số 0); Recall=TP/(TP+FN);
# F1=2TP/(2TP+FP+FN); FPR=FP/(FP+TN); specificity=TN/(TN+FP);
# BA=(Recall+specificity)/2. Caller giữ nhóm không rỗng có cả dương/âm.
# [CONG-THUC PA06] AP=sum_j(Recall_j-Recall_{j-1})*Precision_j theo các mức score;
# ROC-AUC=Pr(s_pos>s_neg)+0.5*Pr(s_pos=s_neg).
# AP/AUC dùngscore, không dùngtau; AP khác accuracy/PR-AUC hình thang.
# Nếu mọi cặp dự đoán dương: Recall=FPR=1, BA=0.5,
# F1=2*pi/(1+pi), pi=tỷ lệ dương. F1 cao vẫn có thể báo nhầm rất nhiều.
# [GIU-NGUYEN] Mỗi nhóm dùng nguyên ngưỡng validation; không tune lại trênnhóm TEST.

def metrics(y, scores, threshold):
    pred = scores >= threshold
    tp = int(np.sum((y==1)&pred)); fp = int(np.sum((y==0)&pred))
    tn = int(np.sum((y==0)&~pred)); fn = int(np.sum((y==1)&~pred))
    # TPR = TP/(TP+FN); FPR = FP/(FP+TN); balanced accuracy = (TPR + TNR)/2.
    # Ví dụ dự đoán tất cả là dương ở tỷ lệ 1:1 cho recall=1, FPR=1, F1=2/3
    # nhưng balanced accuracy chỉ 0,5; vì vậy không đọc recall hoặc F1 đơn lẻ.
    tpr = tp/(tp+fn); tnr = tn/(tn+fp)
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


# Gom cùng group/scheme/model qua các seed; mean và std mẫu (ddof=1).
# Std giữa ba seed không phải khoảng tin cậy 95%.
# [CAU-TRUC CT09 | TỔNG HỢP SEED] [PROPOSAL Appendix3 TN3]
# [CONG-THUC PA07] Với S seed cùng(group,scheme,model):
# mean=(sum_s x_s)/S;
# sample_std=sqrt(sum_s(x_s-mean)^2/(S-1)) khi S>=2, còn S=1 code để None.
# Metric tính riêngtừng seed rồi mới gộp; std không phảiCI 95% hay kiểm định ý nghĩa.

def aggregate(records, group_keys, metric_keys):
    groups = defaultdict(list)
    for row in records:groups[tuple(row[k] for k in group_keys)].append(row)
    result=[]
    for key,values in groups.items():
        row=dict(zip(group_keys,key));row['n_seeds']=len(values)
        for metric in metric_keys:
            array=np.asarray([v[metric] for v in values],float)
            row[metric+'_mean']=float(array.mean())
            row[metric+'_std']=float(array.std(ddof=1)) if len(array)>1 else None
        result.append(row)
    return result


# Hàm điều phối: đọc nguồn -> phân nhóm dương -> giữ âm tương ứng -> tính lại chỉ số.
# Kết quả cũ không bị ghi đè; thư mục output phải mới/rỗng.
# [CAU-TRUC CT09 | AUDIT SAU HUẤN LUYỆN]
# Không fit/encode/predict lại: đọc score và tau validation đã lưu rồi đo theo nhóm.
# [CONG-THUC PA08] H_truoc(path)=SHA256(bytes_nguon);
# H_sau(path)=SHA256(bytes_nguon); yêu cầu H_truoc=H_sau với mọi nguồn.
# Nhómall+matched_plus_reverse phải khôi phục đúng cặp/nhãn full test ban đầu.
# Đây là kiểm nhất quán/không sửa nguồn, không chứng minh mọi leakage đã hết.

def run_positive_audit(results:Path,out:Path):
    started=time.perf_counter(); results=Path(results).resolve(); out=Path(out).resolve()
    out=ensure_separate_output(out,[results])
    # Phần phân tích chỉ được chạy trên một lần thực nghiệm đã hoàn tất.
    status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    if not status.get('completed'):raise ValueError('Completed source run required')
    source_paths={results/'run_status.json',results/'frozen_text_vectors.npy'}
    seeds=validate_seeds(status['seeds'])
    for seed in seeds:
        folder=results/f'seed{seed}'
        source_paths.update(folder/rel for rel in ('negative_sampling.json',
            'prepared/edges_directed.csv','prepared/context_edges.csv','prepared/train_positive.csv',
            'prepared/test_positive.csv','joint_matched/test_predictions.csv','joint_matched/metrics.csv'))
    # Lưu hash mọi nguồn đã dùng. Cuối run đọc hash lại để chứng minh không ghi sửa kết quả cũ.
    require_files(source_paths)
    before={str(p.relative_to(results)):positive_file_hash(p) for p in sorted(source_paths)}
    text=np.load(results/'frozen_text_vectors.npy',allow_pickle=False)
    out.mkdir(parents=True,exist_ok=True)
    all_metrics=[];all_counts=[];all_orientation=[]
    for seed in seeds:
        folder=results/f'seed{seed}'; dest=out/f'seed{seed}';dest.mkdir()
        observed=set(map(tuple,positive_pairs_csv(folder/'prepared/edges_directed.csv').tolist()))
        context=positive_pairs_csv(folder/'prepared/context_edges.csv')
        train=positive_pairs_csv(folder/'prepared/train_positive.csv')
        test=positive_pairs_csv(folder/'prepared/test_positive.csv')
        observed_context=set(map(tuple,context.tolist()))
        if any(tuple(p) in observed_context or tuple(p[::-1]) in observed_context for p in test):
            raise ValueError('Held-out positive/reverse leaked into context')
        train_features=compute_positive_features(context,train,text)
        test_features=compute_positive_features(context,test,text)
        # Tên thresholds ở đây là ngưỡng PHÂN NHÓM cosine, khác ngưỡng phân loại model bên dưới.
        masks,thresholds=define_difficulty(train_features,test_features)
        positive_write_json(dest/'thresholds.json',thresholds)
        sampling=json.loads((folder/'negative_sampling.json').read_text(encoding='utf-8'))
        matching={(int(r['source']),int(r['positive_target'])):(int(r['source']),int(r['negative_target']))
                  for r in sampling['matches'] if r['split']=='test'}
        if set(matching)!=set(map(tuple,test.tolist())):raise ValueError('Matching does not cover original positives')
        predictions=positive_read_csv(folder/'joint_matched/test_predictions.csv')
        index={(int(r['u']),int(r['v'])):r for r in predictions}
        if len(index)!=len(predictions):raise ValueError('Duplicate source prediction')
        model_names=[k for k in predictions[0] if k not in ('u','v','label')]
        saved_metrics={r['model']:r for r in positive_read_csv(folder/'joint_matched/metrics.csv')}
        # Dùng nguyên ngưỡng phân loại đã chọn trên validation đầy đủ, không tối ưu trên nhóm test.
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
        records=[];counts=[];orientations=[];memberships=[]
        # Giữ mọi nhóm định trước, kể cả nhóm điểm thấp; các mask có thể giao nhau.
        # Mọi model nhận cùng cặp và nhãn trong một group/scheme.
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
                if not len(pairs):continue
                for model in model_names:
                    scores=np.asarray([float(index[tuple(map(int,p))][model]) for p in pairs])
                    records.append({'seed':seed,'group':name,'scheme':scheme,'model':model,
                                    **metrics(y,scores,model_thresholds[model])})
            # [CONG-THUC PA09] Với dyad mộtchiều(u,v), direction_win=
            # 1[score(u,v)>score(v,u)]+0.5*1[hai điểm bằng nhau].
            # Bảngorientation lấymean direction_win trên các dyad hợp lệ của nhóm;
            # đây không phải AP/F1 và không dùng đểchọn ngưỡng.

            one_way=[(int(u),int(v)) for u,v in selected if (int(v),int(u)) not in observed]
            if one_way:
                for model in model_names:
                    forward=np.array([float(index[u,v][model]) for u,v in one_way])
                    reverse=np.array([float(index[v,u][model]) for u,v in one_way])
                    orientations.append({'seed':seed,'group':name,'model':model,'n_one_way_dyads':len(one_way),
                        'paired_direction_win_rate_ties_half':float(np.mean((forward>reverse)+.5*(forward==reverse)))})
        positive_write_csv(dest/'group_pairs.csv',memberships)
        positive_write_csv(dest/'metrics.csv',records); positive_write_csv(dest/'groups.csv',counts)
        positive_write_csv(dest/'orientation_metrics.csv',orientations)
        all_metrics.extend(records);all_counts.extend(counts);all_orientation.extend(orientations)
        # Fullcase có đủ TẤT CẢ mẫu dương và toàn bộ âm của protocol đã chạy.
        # Đối chứng toàn tập: đủ mọi dương và âm gốc, metric phải khớp lần thực nghiệm trước.
        full,y_full=build_group_blocks(test,masks['all'],matching,observed,'matched_plus_reverse')
        assert set(map(tuple,full.tolist()))==set(index)
        for model in model_names:
            actual=next(r for r in records if r['group']=='all' and r['scheme']=='matched_plus_reverse' and r['model']==model)
            for key in ('average_precision','roc_auc','f1','recall'):
                if not np.isclose(actual[key],float(saved_metrics[model][key]),atol=1e-12,rtol=0):
                    raise ValueError('Fullcase failed to reproduce original metric')
    # Xuất cả kết quả từng seed và bảng mean/std, giúp truy nguyên số đưa vào báo cáo.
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
    if before!=after:raise RuntimeError('Source artifacts changed during audit')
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


# ==================== CT10 — NGƯỠNG CHỌN BẰNG VALIDATION ====================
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


def threshold_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def threshold_write(path,values):
    values=list(values);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)


def threshold_save_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def threshold_fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def threshold_arrays(y,s):
    y=np.asarray(y);s=np.asarray(s,float)
    if y.ndim!=1 or s.ndim!=1 or len(y)!=len(s) or not len(y):raise ValueError('Aligned nonempty vectors required')
    if not np.all((y==0)|(y==1)) or len(np.unique(y))!=2:raise ValueError('Both binary classes required')
    if not np.isfinite(s).all():raise ValueError('Finite scores required')
    return y.astype(np.int8),s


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

def select_thresholds(y_val,s_val,original_threshold):
    """Chỉ nhận validation: không nhận model/cặp/nhãn test.

    Quét các nhóm điểm hòa; thêm ứng viên dự đoán tất cả âm. Ties BA chọn
    ngưỡng cao hơn. FPR10 chọn recall lớn nhất, rồi FPR thấp nhất, ngưỡng cao nhất.
    """
    y,s=threshold_arrays(y_val,s_val)
    if not np.isfinite(original_threshold):raise ValueError('Finite original threshold required')
    maximum=float(s.max())
    if maximum==np.finfo(float).max:raise ValueError('Scores too large to represent all-negative threshold')
    above=np.nextafter(maximum,np.inf)
    order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order]
    ends=np.r_[np.flatnonzero(np.diff(ss)!=0)+1,len(s)]
    tp=np.r_[0,np.cumsum(ys)[ends-1]];fp=np.r_[0,ends-tp[1:]]
    thresholds=np.r_[above,ss[ends-1]]
    tpr=tp/y.sum();fpr=fp/(len(y)-y.sum());ba=(tpr+1-fpr)/2
    best=max(range(len(thresholds)),key=lambda i:(float(ba[i]),float(thresholds[i])))
    eligible=np.flatnonzero(fpr<=.10+1e-15)
    constrained=max(eligible,key=lambda i:(float(tpr[i]),-float(fpr[i]),float(thresholds[i])))
    return {'f1_validation':float(original_threshold),
        'balanced_accuracy_validation':float(thresholds[best]),
        'fpr10_validation':float(thresholds[constrained])}


# [CAU-TRUC CT10 | ÁP NGƯỠNG CỐ ĐỊNH] [PROPOSAL mục4,9]
# [CONG-THUC TH04] yhat=[s>=tau]; TP=sum[y=1 AND yhat]; FP=sum[y=0 AND yhat];
# TN=N_neg-FP; FN=N_pos-TP; Recall=TP/N_pos; FPR=FP/N_neg;
# specificity=1-FPR; BA=(Recall+1-FPR)/2;
# Precision=TP/(TP+FP); F1=2TP/(2TP+FP+FN), chia0 trả0 theo nhánhcode.
# [CONG-THUC TH05] AP=sum_j deltaRecall_j*Precision_j;
# AUC=Pr(s_pos>s_neg)+0.5Pr(s_pos=s_neg), dùngscore liên tục.
# Giữ s,y và chỉđổi tau thay TP/FP/TN/FN, nhưng KHÔNG đổi AP/AUC.
# Prevalence=N_pos/(N_pos+N_neg), không nhầm với accuracy.

def measure(y,s,threshold):
    y,s=threshold_arrays(y,s);pred=s>=threshold
    tp=int(np.sum((y==1)&pred));fp=int(np.sum((y==0)&pred));p=int(y.sum());n=len(y)-p
    tn=n-fp;fn=p-tp;tpr=tp/p;fpr=fp/n
    return {'n_pairs':len(y),'n_positive':p,'n_negative':n,'positive_prevalence':p/len(y),
        'roc_auc':float(roc_auc_score(y,s)),'average_precision':float(average_precision_score(y,s)),
        'threshold_from_validation':float(threshold),'positive_recall':tpr,'negative_false_positive_rate':fpr,
        'specificity':1-fpr,'balanced_accuracy':(tpr+1-fpr)/2,
        'precision':tp/(tp+fp) if tp+fp else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        'true_positive':tp,'false_positive':fp,'true_negative':tn,'false_negative':fn}


# [CAU-TRUC CT10 | AUDIT NGƯỠNG, KHÔNG TRAIN MỚI]
# [BO-SUNG] Validation chọn chính sách; random/joint TEST dùngcùng điểm model đã lưu.
# Không tốiưu ngưỡngriêng theo từng profile TEST.
# [CONG-THUC TH06] mean=(sum_seed x_seed)/S;
# std=sqrt(sum_seed(x_seed-mean)^2/(S-1)) nếuS>=2, còn S=1 thìNone.
# Hashnguồn trước/sau phảibằngnhau. Đổi ngưỡng là trade-off,
# không phải huấn luyện lại hoặc tăng khả năng xếp hạng model.

def run_threshold_audit(results,out):
    started=time.perf_counter();results=Path(results).resolve();out=ensure_separate_output(out,[results])
    status=json.loads((results/'run_status.json').read_text(encoding='utf-8'))
    if not status.get('completed'):raise ValueError('Completed source results required')
    seeds=validate_seeds(status['seeds']);files=[results/'run_status.json']
    for seed in seeds:
        f=results/f'seed{seed}';files.extend([f/'validation_predictions.csv',f/'validation_metrics.csv',
            f/'random/test_predictions.csv',f/'joint_matched/test_predictions.csv'])
    require_files(files);hashes={str(p.relative_to(results)):threshold_fingerprint(p) for p in files}
    out.mkdir(parents=True,exist_ok=True);all_rows=[]
    for seed in seeds:
        f=results/f'seed{seed}';dest=out/f'seed{seed}';dest.mkdir()
        val=threshold_read(f/'validation_predictions.csv');y=np.array([int(r['label']) for r in val])
        models=[k for k in val[0] if k not in ('u','v','label')]
        original={r['model']:float(r['threshold_from_validation']) for r in threshold_read(f/'validation_metrics.csv')}
        chosen={};vrows=[]
        for model in models:
            s=np.array([float(r[model]) for r in val]);chosen[model]=select_thresholds(y,s,original[model])
            for policy,t in chosen[model].items():vrows.append({'seed':seed,'model':model,'policy':policy,**measure(y,s,t)})
        threshold_save_json(dest/'thresholds.json',chosen);threshold_write(dest/'validation_metrics.csv',vrows)
        records=[]
        for profile in ('random','joint_matched'):
            test=threshold_read(f/profile/'test_predictions.csv');yt=np.array([int(r['label']) for r in test])
            for model in models:
                s=np.array([float(r[model]) for r in test])
                for policy,t in chosen[model].items():
                    records.append({'seed':seed,'profile':profile,'model':model,'policy':policy,**measure(yt,s,t)})
        threshold_write(dest/'metrics.csv',records);all_rows.extend(records)
    threshold_write(out/'metrics_all_seeds.csv',all_rows)
    grouped=defaultdict(list)
    for r in all_rows:grouped[r['profile'],r['model'],r['policy']].append(r)
    summaries=[]
    keys=('roc_auc','average_precision','positive_recall','negative_false_positive_rate','balanced_accuracy','precision','f1')
    for (profile,model,policy),rr in grouped.items():
        row={'profile':profile,'model':model,'policy':policy,'n_seeds':len(rr)}
        for key in keys:
            a=np.array([r[key] for r in rr]);row[key+'_mean']=float(a.mean())
            row[key+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
        summaries.append(row)
    threshold_write(out/'metrics_summary.csv',summaries)
    if hashes!={str(p.relative_to(results)):threshold_fingerprint(p) for p in files}:raise RuntimeError('Source predictions changed')
    threshold_save_json(out/'source_checksums.json',hashes)
    result={'completed':True,'seeds':seeds,'source_unchanged':True,'new_models_trained':False,
        'selection_split':'validation_only','target_fpr_is_validation_constraint_not_test_guarantee':True,
        'n_rows':len(all_rows),'seconds':time.perf_counter()-started}
    threshold_save_json(out/'run_status.json',result);return result


# [CAU-TRUC CT10 | KIỂM TOÁN ĐỘC LẬP]
# [CONG-THUC TH07] ROC(drop_intermediate=False) tính lại(FPR_val,TPR_val,tau).
# Verifier chọn lại argmax BA, max TPR trongFPR<=0.1, rồi kiểm:
# |saved-recomputed|<=2e-10 với rtol=0; key model/seed/policy khớp chính xác,
# mean/std vàhashnguồn cũng khớp. Không chỉtin completed=True/filetồn tại.
# Không dùng python -O vì có assert bảo vệ.


# ==================== CT11 — BẢNG KẾT QUẢ THEO PROPOSAL ====================
#!/usr/bin/env python3
# """Xuất bằng chứng RQ1–RQ3 và TN1–TN4 từ kết quả đã có, không huấn luyện lại.
# 
# [PROPOSAL: mục 1, 8, 9; Appendix 3 Experimental plan]
# Đầu vào là models/điểm/ngưỡng validation đã lưu bởi run_pipeline.py và bảng phân
# nhóm của summarize_results.py --stage positive. Chương trình KHÔNG fit, predict, đổi split,
# đổi nhãn, hay dùng test để chọn ngưỡng. Output mới nằm ngoài các nguồn đầu vào.
# 
# Chạy: python evaluation/summarize_results.py --stage export --results run_output/results
#        --positive run_output/positive_audit_results --out proposal_results_moi
# Kiểm lại bằng verify_results.py --stage export; không ghi đè bảng nguồn.
# Chỉ đọc classifiers.joblib do chính dự án tạo; không mở pickle từ nguồn lạ.
# """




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
    code = CODE_DIR / "run_pipeline.py"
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


# [CAU-TRUC CT11] [BO-SUNG | TINH TOAN LAI CO NGUON]
# [CONG-THUC P04] seeds_thuc_te = seeds_khai_bao; H_before(file)=H_after(file),
# H la SHA256. Chi completed sau khi du nguon/seed; hash khong chung minh
# ngay bai dang, khong chung minh du lieu khong co selection bias.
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
             "code/run_pipeline.py": CODE_DIR / "run_pipeline.py"}
    for seed in seeds:
        for name in ("classifiers.joblib", "joint_matched/test_predictions.csv",
                     "joint_matched/metrics.csv"):
            paths[f"results/seed{seed}/{name}"] = results / f"seed{seed}" / name
    require_files(paths.values())
    return seeds, paths


# [CAU-TRUC CT11] [PROPOSAL: RQ3, muc 9.2; TN4]
# [GIU-NGUYEN] GK da co FP/FN; nay xuat du tat ca loi3seed va mau minh hoa.
# [CONG-THUC P01] yhat_i=1[score_i >= tau_validation];
# TP=sum 1[y=1,yhat=1]; FP=sum 1[y=0,yhat=1];
# TN=sum 1[y=0,yhat=0]; FN=sum 1[y=1,yhat=0].
# Lay toi da20FP score CAO va20FN score THAP/seed; la chon vi du, khong la
# mau dai dien thong ke va khong dung de tinh lai threshold.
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
        # Đối chiếu tất cả TP/FP/TN/FN với metric gốc, tránh ví dụ và báo cáo lệch.
        metric = [r for r in proposal_read_csv(folder / "joint_matched/metrics.csv")
                  if r["model"] == "Fusion_RF" and r["split"] == "test"]
        if len(metric) != 1:
            raise ValueError(f"seed{seed}: expected exactly one Fusion test metric")
        if any(int(metric[0][key]) != value for key, value in confusion.items()):
            raise ValueError(f"seed{seed}: confusion matrix differs from original metrics")
        if not np.isclose(float(metric[0]["threshold_from_validation"]), threshold, rtol=0, atol=1e-12):
            raise ValueError(f"seed{seed}: validation threshold mismatch")
        errors.extend(all_errors); selected.extend(examples)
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


# [BO-SUNG] Xuat moi vao thu muc tach khoi results/positive; source khong bi sua.
# [CONG-THUC P05] output_table = derive(saved_models,saved_predictions,tau_val).
# Khong fit, khong predict lai, khong thay y/score/tau; provenance luu hash.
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


# [BO-SUNG] Kiem lai tung byte bang xuat va nguon, khong chi tin completed=True.
# [CONG-THUC P06] saved_table == derive(current_sources) AND H_source==H_recorded.
# Verifier chi ghi independent_verification.json o output, khong sua model/metric.


# ==================== CT11 — DIỄN GIẢI TỪ SỐ ĐÃ KIỂM TRA ====================
#!/usr/bin/env python3
# """G05 A.2 — chạy proposal và feedback: đồ thị có hướng, mẫu khó, GNN và kiểm toán.
# 
# Đứng tại thư mục gói đã giải nén:
#   python pipeline/run_training.py --edges data/BlueSky_dataset.csv \
#     --users-text data/users_text_4506.csv --midterm-dir text_assets \
#     --out run_output --seeds 42 43 44 --jobs 4
# Mỗi bước ghi log riêng; chỉ completed sau đủ kiểm tra. Không ghi đè output cũ.
# 
# [PROPOSAL: mục 1–10; Appendix3]
# TN1 so phương pháp/ablation; TN2 nhóm không có two-hop; TN3 ba seed;
# TN4 importance và FP/FN. Các kiểm tra teacher feedback là phần mở rộng BT1–BT4,
# không thay định nghĩa TN1–TN4 của proposal. Bước07/08 chỉ đọc model/điểm đã có.
# """

CODE=Path(__file__).resolve().parent




def report_read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


# [CAU-TRUC CT11 | TONG HOP] [PROPOSAL: muc 9, 10; TN1-TN4]
# [GIU-NGUYEN] GK da tong hop metric/ablation/importance. Ham nay doc so da co.
# [CONG-THUC O02] delta_AP = AP(Fusion) - AP(baseline), chi so cung profile.
# mean = sum_seed(x_seed)/S; sample_std dung mau so S-1 khi S>=2.
# Khong dien so ky vong vao ket qua, khong goi AP la accuracy.
# H1 ho tro co dieu kien; H2 text tang nho/khong nhat quan. Mau am, ty le lop
# hoac graph thay doi thi AP khong con la phep so sanh chat luong thuan tuy.
def build_report(out):
    """Chỉ dùng số thật từ các bảng đã kiểm tra, không chèn số dự kiến."""
    stats=json.loads((out/'results/graph_stats.json').read_text(encoding='utf-8'))
    summary=report_read(out/'results/metrics_summary.csv');rank=report_read(out/'results/ranking_summary.csv')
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
    a=lookup['random','Fusion_RF'];b=lookup['joint_matched','Fusion_RF']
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


# [GK-CU BEGIN root-01]
# Nguon GK: run_training.py:23-34; luu nguyen van, KHONG thuc thi.
# [THAY-THE] Dieu phoi/log duoc tach 8 buoc; GK da co stdout/stderr log, khong phai tinh nang lan dau.
# TIEN TO # | ben duoi chi de luu ma cu; khong bo # de chen lai vao luong moi.
# | def run_logged(command, log_path):
# |     """Hiện tiến độ trên màn hình và giữ nguyên stdout/stderr trong log UTF-8."""
# |     log_path.parent.mkdir(parents=True, exist_ok=True)
# |     with log_path.open('a', encoding='utf-8') as log_file:
# |         process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
# |                                    text=True, encoding='utf-8', errors='replace', bufsize=1)
# |         for line in process.stdout:
# |             print(line, end='', flush=True)
# |             log_file.write(line)
# |             log_file.flush()
# |         if process.wait() != 0:
# |             raise subprocess.CalledProcessError(process.returncode, command)
# [GK-CU END root-01]


# [CAU-TRUC CT00 | DIEU PHOI] [PROPOSAL: muc 4, 8; Appendix 3]
# [THAY-THE] Entry GK la run_training.py, nay entry chinh la run_training.py.
# GK co --resume; ban hien tai yeu cau output moi/rong, KHONG resume epoch.
# [CONG-THUC O01] completed = AND(ok_step_1, ..., ok_step_8, build_report_ok).
# Day la dieu kien hoan tat luong, khong phai cong thuc hoc may.
# Thu tu: train/evaluate -> verify -> positive audit -> verify positive
#         -> threshold audit -> verify threshold -> proposal export -> verify export.
# Hai buoc 07/08 chi doc model/diem da luu; khong fit hoac doi du doan.
# Chi them chu thich khong tao mot lan huan luyen moi. Lich su 6+2 van giu nguyen.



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
        if args.results is None:parser.error('--results is required for this stage')
        if args.stage=='positive':result=run_positive_audit(args.results,args.out)
        elif args.stage=='threshold':result=run_threshold_audit(args.results,args.out)
        else:
            positive=args.positive_results or args.results.parent/'positive_audit_results'
            result=export_proposal(args.results,positive,args.out)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    main()


# ============================================================================
# [GK-GOC DAY-DU] Nguồn giữa kỳ nguyên văn; toàn bộ bên dưới là chú thích.
# Tệp: summarize_results.py
# SHA256 nguồn: a2abb043788698128b05554d7535337ede46d168ea0c09720e8eb576fd7640ea
# Không bỏ dấu # để bật chung thuật toán cũ với phần sau góp ý.
# ============================================================================
# """Gom các seed đã kiểm tra thành bảng số liệu và biểu đồ để nhóm tự viết báo cáo.
# 
# File này không fit mô hình. Đầu vào là các thư mục seed đã hoàn thành;
# đầu ra gồm CSV tổng hợp, biểu đồ PNG và thống kê JSON, không tạo nội dung báo cáo.
# """
# from __future__ import annotations
# 
# import argparse
# import json
# from pathlib import Path
# 
# import matplotlib
# # Agg cho phép lưu biểu đồ thành ảnh mà không mở cửa sổ tương tác.
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from sklearn.metrics import precision_recall_curve, roc_curve
# 
# # Giữ riêng AP và PR-AUC hình thang vì chúng dùng hai cách tổng hợp đường PR.
# METRICS = ['roc_auc', 'average_precision', 'pr_auc_trapezoid', 'f1', 'precision', 'recall',
#            'precision_at_10', 'recall_at_10', 'precision_at_20', 'recall_at_20',
#            'precision_at_50', 'recall_at_50']
# 
# 
# def read_csv(path):
#     """Đọc CSV và giữ chính xác các số thực đã ghi, nhất là điểm RF bằng nhau."""
#     return pd.read_csv(path, float_precision='round_trip')
# 
# 
# def aggregate(table, group):
#     """Tính mean và độ lệch chuẩn mẫu của từng mô hình/ablation qua các seed."""
#     rows = []
#     for name, values in table.groupby(group, sort=False):
#         row = {group: name, 'n_seeds': int(values.seed.nunique())}
#         for metric in METRICS:
#             row[metric + '_mean'] = float(values[metric].mean())
#             # ddof=1 là độ lệch chuẩn mẫu, thể hiện biến động giữa các lần chia dữ liệu.
#             # Một seed chưa đo được biến động; giá trị 0 ở đây chỉ là quy ước xuất bảng.
#             row[metric + '_std'] = float(values[metric].std(ddof=1)) if len(values) > 1 else 0.0
#         rows.append(row)
#     return pd.DataFrame(rows)
# 
# 
# def summarize_results(root, seeds):
#     """Đọc kết quả từng seed, ghép bảng, kiểm chứng số liệu và lưu ba biểu đồ."""
#     tables, ablations, selections, errors, subgroups, manifests = [], [], [], [], [], []
#     first_nodes = None
#     # 1. Chỉ gom những seed đã qua verify_results; kiểm tra cùng nguồn và thứ tự node.
#     for seed in seeds:
#         folder = root / f'seed{seed}'
#         manifest = json.loads((folder / 'split_manifest.json').read_text(encoding='utf-8'))
#         verification = json.loads((folder / 'verification.json').read_text(encoding='utf-8'))
#         if not verification['passed']:
#             raise ValueError(f'Seed {seed} is not verified')
#         nodes = read_csv(folder / 'prepared' / 'nodes.csv')
#         if first_nodes is not None:
#             pd.testing.assert_frame_equal(first_nodes, nodes)
#             if [item['sha256'] for item in manifests[0]['sources']] != [item['sha256'] for item in manifest['sources']]:
#                 raise ValueError('Input data differs between seeds')
#         first_nodes = nodes
#         manifests.append(manifest)
#         metrics = read_csv(folder / 'metrics.csv')
#         test = metrics.loc[metrics.split.eq('test')].copy()
#         ranking = read_csv(folder / 'ranking_metrics.csv')
#         # Ghép chỉ số phân loại và ranking bằng tên mô hình, tránh ghép nhầm hàng.
#         merged = test.merge(ranking, on='model', validate='one_to_one')
#         merged['seed'] = seed
#         tables.append(merged)
#         ablation = read_csv(folder / 'ablation_metrics.csv')
#         ablation['seed'] = seed
#         ablations.append(ablation)
#         example = read_csv(folder / 'error_examples.csv')
#         example['seed'] = seed
#         errors.append(example)
#         subgroup = read_csv(folder / 'subgroup_metrics.csv')
#         subgroup['seed'] = seed
#         subgroups.append(subgroup)
#         # Ghi lại mô hình đã được chọn trên validation, không chọn lại bằng bảng test.
#         selected = manifest['selected_model_by_validation_ap']
#         validation = metrics.loc[metrics.split.eq('validation') & metrics.model.eq(selected)].iloc[0]
#         selected_test = merged.loc[merged.model.eq(selected)].iloc[0]
#         selections.append({'seed': seed, 'selected_by_validation': selected,
#                            'validation_AP': float(validation.average_precision),
#                            'test_AP': float(selected_test.average_precision),
#                            'test_ROC_AUC': float(selected_test.roc_auc), 'test_F1': float(selected_test.f1)})
#     # 2. Gom các seed và tính mean/std. Sắp AP chỉ để trình bày bảng kết quả.
#     all_metrics = pd.concat(tables, ignore_index=True)
#     summary = aggregate(all_metrics, 'model').sort_values('average_precision_mean', ascending=False)
#     ablation_all = pd.concat(ablations, ignore_index=True)
#     ablation_summary = aggregate(ablation_all, 'variant')
#     selection = pd.DataFrame(selections)
#     # 3. Lưu cả bảng chi tiết và bảng tổng hợp để người viết báo cáo kiểm tra được.
#     all_metrics.to_csv(root / 'metrics_all_seeds.csv', index=False, encoding='utf-8-sig')
#     summary.to_csv(root / 'metrics_summary.csv', index=False, encoding='utf-8-sig')
#     ablation_all.to_csv(root / 'ablation_all_seeds.csv', index=False, encoding='utf-8-sig')
#     ablation_summary.to_csv(root / 'ablation_summary.csv', index=False, encoding='utf-8-sig')
#     selection.to_csv(root / 'selected_models.csv', index=False, encoding='utf-8-sig')
#     pd.concat(errors, ignore_index=True).to_csv(root / 'error_examples_all_seeds.csv', index=False, encoding='utf-8-sig')
#     subgroup_all = pd.concat(subgroups, ignore_index=True)
#     subgroup_all.to_csv(root / 'subgroup_all_seeds.csv', index=False, encoding='utf-8-sig')
# 
#     # 4. Biểu đồ baseline: thanh là mean, vạch ngang nhỏ là std qua các seed.
#     figures = root / 'figures'
#     figures.mkdir(exist_ok=True)
#     plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
#     view = summary.sort_values('average_precision_mean')
#     y = np.arange(len(view))
#     fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
#     for ax, metric, title in zip(axes, ['average_precision', 'roc_auc'], ['Average Precision', 'ROC-AUC']):
#         colors = ['#125b8e' if model == 'Fusion_RF' else '#7995a8' for model in view.model]
#         ax.barh(y, view[metric + '_mean'], xerr=view[metric + '_std'], color=colors, capsize=3)
#         ax.set_yticks(y, labels=view.model)
#         ax.set_xlim(0, 1.02)
#         ax.set_xlabel(f'{title}, mean ± std ({len(seeds)} seeds)')
#         ax.grid(axis='x', alpha=0.2)
#         ax.set_axisbelow(True)
#     fig.suptitle('Bluesky: 4,506 accounts, identical evaluation protocol')
#     fig.tight_layout()
#     fig.savefig(figures / 'baseline_comparison.png', dpi=180)
#     plt.close(fig)
# 
#     # 5. Biểu đồ ablation: so full với từng trường hợp bỏ một nhóm đặc trưng.
#     view_ablation = ablation_summary.set_index('variant').loc[['Full', 'No_text', 'No_graph_embedding', 'No_structure']]
#     fig, ax = plt.subplots(figsize=(8, 4.5))
#     ax.bar(np.arange(4), view_ablation.average_precision_mean, yerr=view_ablation.average_precision_std,
#            color=['#125b8e', '#7ba7bc', '#7ba7bc', '#7ba7bc'], capsize=4)
#     ax.set_xticks(np.arange(4), ['Full', 'Without text', 'Without graph embedding', 'Without structure'])
#     ax.set_ylabel('Average Precision, mean ± std')
#     ax.set_ylim(0, 1.04)
#     ax.set_title('Ablation with Random Forest; settings chosen on validation')
#     ax.grid(axis='y', alpha=0.2)
#     ax.set_axisbelow(True)
#     fig.tight_layout()
#     fig.savefig(figures / 'ablation_comparison.png', dpi=180)
#     plt.close(fig)
# 
#     # 6. ROC/PR minh họa seed đầu tiên; không gọi đây là đường cong trung bình ba seed.
#     predictions = read_csv(root / f'seed{seeds[0]}' / 'predictions_test.csv')
#     fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
#     for name in ['Adamic_Adar', 'Structural_RF', 'Node2Vec_LR', 'Fusion_RF']:
#         fpr, tpr, _ = roc_curve(predictions.label, predictions[name])
#         precision, recall, _ = precision_recall_curve(predictions.label, predictions[name])
#         axes[0].plot(fpr, tpr, label=name)
#         axes[1].step(recall, precision, where='post', label=name)
#     axes[0].plot([0, 1], [0, 1], '--', color='gray', label='Random reference')
#     axes[1].axhline(predictions.label.mean(), linestyle='--', color='gray', label='Sample prevalence')
#     for ax in axes:
#         ax.set_xlim(0, 1)
#         ax.set_ylim(0, 1.02)
#         ax.grid(alpha=0.2)
#         ax.legend(fontsize=8, loc='lower right' if ax is axes[0] else 'lower left')
#     axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title=f'ROC, seed {seeds[0]}')
#     axes[1].set(xlabel='Recall', ylabel='Precision', title=f'Precision–Recall, seed {seeds[0]}')
#     fig.tight_layout()
#     fig.savefig(figures / 'roc_pr_curves.png', dpi=180)
#     plt.close(fig)
# 
#     # 7. JSON ngắn để đọc nhanh số node/cạnh và chỉ số Fusion, không phải báo cáo viết sẵn.
#     manifest = manifests[0]
#     graph = manifest['graph_stats']
#     fusion = summary.loc[summary.model.eq('Fusion_RF')].iloc[0]
#     total_seconds = sum(item['timings']['total_seconds'] for item in manifests)
#     (root / 'midterm_summary.json').write_text(json.dumps({
#         'seeds': seeds, 'nodes': graph['nodes'], 'undirected_edges': graph['undirected_edges'],
#         'models': len(summary), 'ablations': 3, 'all_runs_independently_verified': True,
#         'fusion_test_AP_mean': float(fusion.average_precision_mean),
#         'fusion_test_AP_std': float(fusion.average_precision_std),
#         'fusion_test_ROC_AUC_mean': float(fusion.roc_auc_mean),
#         'fusion_test_F1_mean': float(fusion.f1_mean),
#         'pipeline_total_seconds': total_seconds}, indent=2), encoding='utf-8')
#     # 8. Đọc lại bảng vừa ghi và đối chiếu mean/std bằng NumPy để bắt lỗi xuất dữ liệu.
#     exported = read_csv(root / 'metrics_summary.csv')
#     for row in exported.itertuples(index=False):
#         values = all_metrics.loc[all_metrics.model.eq(row.model)]
#         if len(values) != len(seeds) or values.seed.nunique() != len(seeds):
#             raise AssertionError('Model does not have one result per seed')
#         for metric in METRICS:
#             expected_mean = float(np.mean(values[metric].to_numpy()))
#             expected_std = float(np.std(values[metric].to_numpy(), ddof=1)) if len(values) > 1 else 0.0
#             np.testing.assert_allclose(getattr(row, metric + '_mean'), expected_mean, atol=1e-12, rtol=0)
#             np.testing.assert_allclose(getattr(row, metric + '_std'), expected_std, atol=1e-12, rtol=0)
#     (root / 'summary_verification.json').write_text(json.dumps({
#         'passed': True, 'seeds': seeds, 'models': len(exported),
#         'exported_means_and_sample_stds_match_seed_metrics': True,
#         'charts_exported': 3, 'automatic_report_export_enabled': False}, indent=2), encoding='utf-8')
#     print(f'Result tables and plots: {root}', flush=True)
#     return summary
# 
# 
# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description=__doc__)
#     parser.add_argument('results', type=Path)
#     parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
#     args = parser.parse_args()
#     summarize_results(args.results.resolve(), args.seeds)
# 
