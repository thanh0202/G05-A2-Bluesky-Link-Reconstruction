# Đọc code A.2 từ bài toán đến kết quả

[Mở hướng dẫn xem từng seed](../README.md#xem-kết-quả-chạy-theo-seed) · [Kết quả gốc](../results_reference/results/) · [Thí nghiệm bổ sung](../results_final/) · [Nhật ký](../logs/)

[Hướng dẫn chạy](../README.md) · [Mở báo cáo](../BaoCao.pdf) · [Mở code chính](../code/)

## 1. Bài này thực sự giải quyết việc gì?

Ta biết một mạng follow tại một lần quan sát. Ta cố ý che bớt cạnh, chỉ cho mô hình nhìn phần còn lại, rồi kiểm tra xem nó có tìm lại được các cạnh bị che hay không.

Ví dụ dữ liệu thật có An→Bình, Bình→Chi và An→Chi. Nếu che An→Chi, mô hình chỉ được nhìn các cạnh context còn lại. Đường An→Bình→Chi là một dấu hiệu hợp lệ để gợi ý An→Chi. Nó không tự động là rò rỉ dữ liệu: vấn đề là cạnh bị che, cạnh ngược hoặc nhãn test có bị đưa trở lại đầu vào/học tham số không.

Cạnh An→Bình có nghĩa An theo dõi Bình. Bình→An là cạnh khác, có thể có hoặc không. Vì dữ liệu không xác minh thời điểm hình thành từng cạnh, kết luận hiện tại là **khôi phục cạnh có hướng trong snapshot**, chưa phải dự đoán quan hệ tương lai và cũng không chứng minh hai người là bạn ngoài đời.

Nonedge được gán nhãn 0 vì chưa quan sát cạnh trong snapshot; không có nghĩa hai người sẽ không bao giờ kết nối.

## 2. Sơ đồ hoạt động

```text
BlueSky_dataset.csv       users_text_4506.csv + SBERT đóng băng
         │                               │
         └──────── đọc, kiểm tra, ghép ID ┘
                            │
           chia DYAD: context / train / validation / test
                            │
          ┌─────────────────┴───────────────────┐
          │                                     │
   context tạo đặc trưng              tạo cặp dương/âm
   cấu trúc + DirectedWalk            và giữ nhãn riêng
          │                                     │
          └─────────────────┬───────────────────┘
                            │
        ┌───────────────────┴────────────────────┐
        │                                        │
  bảng cặp: S7 + E64 + T3                 node: SBERT384
        = 74 chiều                       + 2 log-degree
        │                                        │
       LR/RF                         GNN trên context, 386 chiều
        └───────────────────┬────────────────────┘
                            │
            học train → chọn bằng validation
                            │
                cố định model và ngưỡng
                            │
           chấm test + ranking → CSV/JSON/logs
                            │
          kiểm tra → phân tích nhóm/ngưỡng → tổng hợp
                            │
             xuất bảng CSV + biểu đồ SVG/PDF
```

Mũi tên là luồng xử lý. Nhãn test chỉ dùng chấm kết quả, không đưa vào `fit` hoặc chọn mô hình/ngưỡng.

## 3. Nên mở file nào trước?

Bắt đầu ở [main.py](../code/main.py). Mỗi lệnh tương ứng với một công việc. Bảng dưới theo luồng huấn luyện nền. Mục 14–16 giải thích SVD, GAE, XGBoost, xếp hạng âm khó và cách tra bảng báo cáo.

Trong mã nguồn, [CONG-THUC] giải thích cách tính, [THAY-THE] ghi lý do sửa. Những đoạn có dấu # chỉ dùng làm chú thích.

| Thứ tự | File/hàm | Vai trò và câu hỏi cần trả lời |
|---|---|---|
| 1 | [run_training.py](../code/run_training.py), `main` | Người điều phối: gọi các phần theo thứ tự nào? |
| 2 | [run_pipeline.py](../code/run_pipeline.py), `train_main` | Đọc đầu vào rồi lặp các seed như thế nào? |
| 3 | Cùng file, `run_seed` | Một lần chia dữ liệu đi qua mười bước gì? |
| 4 | Cùng file, `Features` | Một cặp tài khoản được biến thành các con số thế nào? |
| 5 | Cùng file, `train_classifiers`, `metric` | Học, chọn và đánh giá khác nhau ở đâu? |
| 6 | [embedding_models.py](../code/embedding_models.py) | DirectedWalk/GNN học biểu diễn như thế nào? |
| 7 | [summarize_results.py](../code/summarize_results.py) | Phân tích độ khó, ngưỡng, importance và giả thuyết |
| 8 | [verify_results.py](../code/verify_results.py) | Kiểm tra lại dữ liệu/kết quả đã lưu |
| 9 | [test_pipeline.py](../code/test_pipeline.py) | Các ví dụ nhỏ bắt lỗi logic; chạy riêng |
| 10 | [export_report_assets.py](../tools/export_report_assets.py) | Số liệu nào đi vào bảng/hình báo cáo? |

Hai bước thu thập và làm sạch được tách thành [collect_bluesky_posts.py](../data_collection/collect_bluesky_posts.py) và [preprocess_bluesky_posts.py](../code/preprocess_bluesky_posts.py). Chúng phục vụ thu thập/làm sạch trước thí nghiệm; lệnh chạy chính dùng đầu vào đã chuẩn bị và bổ sung riêng.

## 4. Dữ liệu vào và cách chia

### 4.1. `load_graph`: đọc dữ liệu có hướng

- `data/BlueSky_dataset.csv`: đọc `handleSeguidor` làm nguồn, `handle` làm đích.
- `data/users_text_4506.csv`: đọc `handle` và `combined_text`; danh sách tài khoản ở đây xác định cohort.
- Chuẩn hóa handle, bỏ cạnh ngoài cohort, self-loop và cạnh có thứ tự trùng. Giữ cạnh ngược nếu thực sự xuất hiện.
- Sắp xếp handle rồi tạo ID số để mọi mảng dùng cùng thứ tự. Đọc vector text kèm kiểm tra mapping/hash và tài liệu tương ứng.

Với đúng đầu vào ghi trong manifest, sau lọc có 4.506 node, 28.509 cạnh có hướng và 17.833 dyad. Một dyad là cặp người không xét thứ tự: {An,Bình}. Dyad giúp chia dữ liệu; không làm đồ thị biến thành vô hướng. Một dyad có thể chứa một hoặc hai cạnh có hướng.

### 4.2. `split_grouped`: vì sao chia theo dyad?

Nếu An→Bình ở train nhưng Bình→An ở test, mô hình có thể được lợi từ việc đã nhìn quan hệ ngược. Code giữ cả hai hướng cùng block, đồng thời kiểm tra các cạnh mục tiêu và hướng ngược không nằm trong context.

Chia ngoài theo dyad train/validation/test khoảng 70/15/15%; trong phần train ngoài, 80% làm context. Tương ứng 9.986 dyad context, 2.497 dyad nhãn train, 2.674 validation và 2.676 test. Đây là **số dyad**, không phải số cạnh có hướng hoặc số hàng sau thêm mẫu âm.

Context dùng tạo dấu hiệu đồ thị. Cạnh dương train dùng dạy bộ phân loại nhưng vẫn bị ẩn khỏi context. Validation chọn mô hình/ngưỡng. Test đo chất lượng sau lựa chọn.

### 4.3. `build_profiles`: âm và dương

Dương là cạnh thật bị che. Mẫu âm cơ sở là cặp thuộc dyad chưa nối trong dữ liệu quan sát; mỗi dương được ghép một âm. Sau đó thêm hướng ngược còn thiếu của các dyad dương một chiều. Vì thêm reverse nên tập phân loại chính không còn đúng tỷ lệ 1:1.

- `random`: mẫu âm cơ sở lấy ngẫu nhiên để đối chiếu.
- `joint_matched`: âm cơ sở giữ nguồn, ghép đích gần dương về bậc vào, đường hai bước và độ giống text; có metadata về ghép và fallback.
- Cả hai cộng thêm âm reverse phù hợp. Train và validation để học/chọn đều dùng `joint_matched`; khi đổi profile test vẫn giữ nguyên model và ngưỡng.

Matching có dùng đặc trưng của mẫu dương để thiết kế benchmark có điều kiện. Đây là lựa chọn đánh giá có chủ đích, không đại diện tỷ lệ cạnh tự nhiên khi triển khai.

## 5. Đọc các biến và câu lệnh thường gặp

| Tên | Nghĩa đơn giản |
|---|---|
| `edges` | Toàn bộ cạnh quan sát sau lọc, dùng làm đáp án |
| `context` | Những cạnh mô hình được phép nhìn để tạo thông tin đồ thị |
| `pairs` | Bảng m×2: mỗi dòng là một câu hỏi u→v |
| `y`, `labels` | m đáp án 0/1 cùng thứ tự với `pairs` |
| `features['train']['fusion']` | Bảng m×74, mỗi dòng mô tả một câu hỏi train |
| `scores` | m điểm mô hình chấm; điểm lớn hơn nghĩa ưu tiên liên kết hơn |
| `thresholds` | Ngưỡng đổi điểm thành dự đoán 0/1 cho từng mô hình |

`selected['train']` chứa `(pairs, labels)`. Vì vậy `[0]` lấy các cặp, `[1]` lấy đáp án. Dấu `*selected['train']` truyền hai thành phần thành hai tham số của hàm. Nó không nhân dữ liệu.

Mỗi hàng của mảng cặp, đặc trưng, nhãn và điểm phải nói về cùng một u→v. Đổi thứ tự một mảng mà không đổi các mảng còn lại sẽ làm học hoặc chấm sai.

## 6. `Features.transform`: 74 con số là gì?

Đặt `out(u)` là người u follow, `in(v)` là người follow v trong **context**. Khi đó C = out(u) ∩ in(v) gồm các w tạo đường u→w→v. Đặt d(w) = bậc ra(w) + bậc vào(w).

### 6.1. Bảy đặc trưng cấu trúc S

| Đặc trưng | Công thức trong code | Trực giác |
|---|---|---|
| Two-hop/CN | card(C) | Có bao nhiêu đường hai bước nối u tới v? |
| Jaccard | card(C) / card(out(u) ∪ in(v)) | Chuẩn hóa số đường theo kích thước tập lân cận |
| Adamic–Adar | Σ(w∈C) 1/ln(d(w)) | Giảm trọng số node trung gian quá phổ biến |
| Preferential attachment | d_out(u) × d_in(v) | Nguồn hay follow và đích nhiều follower có dễ nối không? |
| Resource allocation | Σ(w∈C) 1/d(w) | Chia đóng góp của node trung gian theo bậc |
| Source outdegree | d_out(u) | Nguồn có bao nhiêu liên kết đi? |
| Target indegree | d_in(v) | Đích có bao nhiêu liên kết đến? |

Trong bảng này, card nghĩa số phần tử của tập. Nếu union rỗng, Jaccard trả 0. Node nằm trên đường hai bước có tổng bậc ít nhất 2 nên mẫu số log hợp lệ.

### 6.2. 64 đặc trưng embedding E

DirectedWalk tạo hai vector 32 chiều cho mỗi node, với vai trò nguồn và đích khác nhau. Đối với u→v, lấy `source[u]` và `target[v]`:

```text
E(u,v) = nối( source[u] * target[v], abs(source[u] - target[v]) )
           32 chiều nhân từng phần       32 chiều chênh lệch
```

Hai phép toán cho 64 cột. Đổi u và v cũng đổi vai trò source/target nên đặc trưng có thể khác nhau giữa hai hướng.

### 6.3. Ba đặc trưng text T

SBERT đóng băng cung cấp vector 384 chiều cho từng tài khoản. Vector đã chuẩn hóa L2, vì vậy cosine là tích vô hướng Σ text[u][j]×text[v][j]. Hai cột còn lại được gán cố định 1 và 0 trong bản này; chúng không kiểm tra trạng thái thiếu text và không phân biệt được các cặp.

Fusion nối `[S, E, T]` thành 7+64+3=74 chiều. Không nối trực tiếp hai vector SBERT 384 vào bảng Fusion. Hàm tạo đặc trưng không nhận nhãn để điền đáp án vào các cột.

## 7. Mô hình học như thế nào?

### 7.1. Baseline không học bộ phân loại

Random, CN, Jaccard, Adamic–Adar, preferential attachment, resource allocation, cosine SBERT và phép đối chiếu hướng cạnh dùng các quy tắc chấm điểm tương ứng trong code. Cần đọc danh sách model ở kết quả thực tế; không lấy bảng giữa kỳ vô hướng cũ thay cho bảng chạy hiện tại.

### 7.2. `train_classifiers`: LR và RF

LR nhận S hoặc E. Pipeline chuẩn hóa bằng thống kê **train**, rồi fit Logistic Regression. Thử C = 0,1; 1; 10, chọn AP validation cao nhất.

RF nhận S, S+E, S+T, E+T hoặc S+E+T. Mỗi cấu hình có 160 cây, depth 16, `max_features='sqrt'`; thử `min_samples_leaf` = 2 hoặc 8 và chọn bằng AP validation. Điểm RF là xác suất lớp 1 do `predict_proba` trả về; không mặc nhiên là xác suất follow được hiệu chỉnh cho mạng thực tế.

Ba ablation là bỏ text (S+E, 71 chiều), bỏ embedding (S+T, 10 chiều), bỏ structure (E+T, 67 chiều). Mục đích là kiểm tra khi bỏ một nguồn thông tin thì kết quả thay đổi thế nào trên cùng cách chia và cặp đánh giá.

### 7.3. `train_directed_walk`: học biểu diễn context

Đi theo các cạnh outgoing của context, tạo chuỗi node rồi học để các node xuất hiện gần nhau trên chuỗi có điểm tương thích cao. Dùng walk có bias p=1, q=0,5; 10 walk/node, dài 20, cửa sổ 5, huấn luyện 5 epoch.

Loss dạng negative sampling:

```text
L = -log sigmoid(source[u]·target[v])
    - Σ log sigmoid(-source[u]·target[noise])
```

Node `noise` phục vụ loss embedding; chúng không phải tập âm follow được lưu trong train/test. Vì học vector chỉ từ context, các cạnh mục tiêu không được thêm vào walk.

### 7.4. `fit_predict_gnn`: baseline Directed GraphSAGE

Mỗi node bắt đầu bằng 384 giá trị SBERT + log(1+bậc ra) + log(1+bậc vào), tổng 386 chiều. Hai tầng gom riêng thông tin hàng xóm incoming, outgoing và bản thân. Sau đó hai projection khác nhau tạo vai trò nguồn/đích:

```text
logit(u,v) = (P_source z_u)·(P_target z_v) / sqrt(hidden_dim) + bias
score(u,v) = sigmoid(logit(u,v))
L_BCE = -mean[ y log(score) + (1-y) log(1-score) ]
```

Code dùng BCE với logits để tính ổn định hơn. Thử hidden 32/64, Adam 0,001, dropout 0,2, weight decay 0,0001, giới hạn gradient 5; batch chấm cặp 65.536. Mặc định tối đa 100 epoch, patience 15; checkpoint tốt nhất chọn bằng AP validation.

Node của test vẫn nằm trong mạng context; đây là thiết lập transductive, không phải bài toán tài khoản mới hoàn toàn. Nhãn cạnh test không dùng học loss. Nếu best epoch chạm giới hạn, cần cân nhắc tăng ngân sách và kiểm tra hội tụ trước khi kết luận thứ hạng thuật toán.

### 7.5. Vì sao cần validation và threshold?

AP chọn model/cấu hình dựa trên thứ tự điểm; ngưỡng quyết định lúc nào phát ra nhãn 1. Ví dụ hai điểm 0,45 và 0,62 sẽ cho dự đoán khác nhau nếu ngưỡng là 0,4 so với 0,6.

`best_threshold` chọn ngưỡng F1 trên validation. Phân tích thêm chọn ngưỡng balanced accuracy và ngưỡng ràng buộc FPR≤10% trên validation. Các ngưỡng này được mang sang test nguyên trạng. Ràng buộc 10% trên validation không bảo đảm test cũng ≤10%.

## 8. `run_seed` và tám bước tổng có gì khác nhau?

`run_seed` là một lần thí nghiệm bên trong bước huấn luyện: chia cạnh → tạo âm → chọn train/validation → DirectedWalk → features → LR/RF → GNN → chọn ngưỡng → chấm test → ranking. Seed 42,43,44 tạo ba lần chia/lấy mẫu/học có kiểm soát; không phải ba phần dữ liệu cố định.

`run_training.main` điều phối toàn bộ tám bước lớn:

| Bước/log | Thao tác | Nơi ghi kết quả |
|---|---|---|
| `01_train` | Huấn luyện, đánh giá tất cả seed | `results/` |
| `02_verify_results` | Kiểm tra kết quả core, replay khi cần | `results/independent_verification.json` |
| `03_positive_audit` | Phân tích nhóm dương/âm ghép | `positive_audit_results/` |
| `04_verify_positive` | Kiểm tra phân tích nhóm | Cùng thư mục audit |
| `05_threshold_audit` | So chính sách ngưỡng validation | `threshold_audit_results/` |
| `06_verify_threshold` | Kiểm tra lại ngưỡng/chỉ số | Cùng thư mục audit |
| `07_export_proposal` | Tổng hợp plan, importance, lỗi và giả thuyết | `proposal_evidence/` |
| `08_verify_proposal` | Đối chiếu bằng chứng xuất ra | `proposal_evidence/independent_verification.json` |

Mỗi bước có `logs/<tên bước>.log`. Nếu một bước lỗi, chương trình dừng và chưa đánh dấu hoàn tất. Sau đủ tám bước, `build_report` tạo `BAO_CAO_PHAN_HOI_GOP_Y.md`; đây là Markdown tóm tắt, không tự tạo báo cáo Word/PDF hoàn chỉnh.

## 9. Các chỉ số: đọc sao cho đúng?

TP = dương đoán đúng; FP = âm bị đoán thành dương; TN = âm đoán đúng; FN = dương bị bỏ sót.

| Chỉ số | Công thức/cách hiểu | Câu hỏi nó trả lời |
|---|---|---|
| Precision | TP/(TP+FP) | Trong các dự đoán có cạnh, bao nhiêu đúng? |
| Recall | TP/(TP+FN) | Trong các cạnh thật bị che, tìm lại được bao nhiêu? |
| F1 | 2TP/(2TP+FP+FN) | Cân bằng precision và recall tại một ngưỡng |
| FPR | FP/(FP+TN) | Trong các nonedge, báo nhầm bao nhiêu? |
| Balanced accuracy | (Recall + TN/(TN+FP))/2 | Chất lượng trung bình trên hai lớp |
| ROC-AUC | Xác suất xếp dương cao hơn âm, tie tính nửa | Điểm có phân biệt hai lớp không? |
| AP | Tổng các mức tăng recall nhân precision tương ứng | Các điểm cao có tập trung cạnh thật không? |
| MRR | Trung bình 1/vị trí cạnh đúng đầu tiên mỗi query | Cạnh đúng đầu tiên nằm gần đầu danh sách không? |
| P@K | Số dương trong top K / min(K, số ứng viên) | K gợi ý đầu đúng được bao nhiêu? |
| R@K | Số dương trong top K / tổng dương của query | Top K tìm được bao nhiêu cạnh đúng? |
| nDCG@K | DCG/IDCG; DCG=Σ label_i/log2(i+1) | Có đẩy cạnh đúng lên vị trí cao không? |

Nếu query ít hơn K ứng viên, code có xử lý kích thước thực tế; đọc `evaluate_ranking` thay vì tự áp công thức K máy móc. Ranking lấy macro mean theo nguồn. Đánh giá dùng tỷ lệ ứng viên mục tiêu 1:10 và 1:100, K=10,20; số âm thực tế có thể lệch khi thiếu ứng viên hoặc nhiều reverse bắt buộc. `ranking_sampling.json` ghi shortfall và excess. Chưa có K=50 và chưa xếp trên toàn bộ đích hợp lệ.

AP không phải accuracy. Mốc ngẫu nhiên của AP phụ thuộc tỷ lệ dương; AUC ngẫu nhiên khoảng 0,5. Không so AP giữa hai benchmark có tỷ lệ lớp khác nhau rồi quy toàn bộ chênh lệch cho model.

`*_mean` là trung bình các seed được chọn, mặc định 42,43,44; `*_std` là độ lệch chuẩn mẫu giữa seed, không phải khoảng tin cậy 95%. Trung bình F1 từng seed thường không bằng F1 tính từ precision trung bình và recall trung bình.

`Paired direction win rate` xét dyad một chiều: trung bình của 1[điểm hướng thật > điểm hướng ngược] + 0,5×1[bằng nhau]. Đây là phép kiểm tra phân biệt hướng, không phải accuracy trên toàn bộ test; phải ghi profile đang dùng.

## 10. Audit thêm gì so với chỉ nhìn bảng điểm?

`verify_results.py` kiểm tra dyad/context không chồng nhau, âm không trùng cạnh thật, mapping/text assets, model/ngưỡng chỉ chọn bằng validation, cùng model khi đổi test và số liệu tổng hợp. Phần kiểm chứng export dùng chung `proposal_derive` với phần sinh bằng chứng, vì vậy không phải mọi phép kiểm đều là thuật toán độc lập hoàn toàn.

Xáo nhãn kiểm tra xem tín hiệu có còn bất thường khi phá mối quan hệ feature–label không. Mặc định 5 lần/seed, tổng 15 lần với ba seed. Nó hỗ trợ phát hiện lỗi, không chứng minh loại trừ mọi dạng leakage.

`define_difficulty` dùng context và cosine của positive train để đặt ngưỡng q25/q75. Nhóm no-twohop không có đường u→w→v; both-weak không có đường đó và cosine thấp; both-strong có đường hai bước và cosine cao (≥q75 và >q25); cold có source outdegree=0 hoặc target indegree=0. Không chọn nhóm theo lỗi test.

`run_positive_audit` giữ các cạnh dương test đã ẩn và so nhóm với âm ghép. `run_threshold_audit` dùng điểm đã lưu, không fit lại model. Importance RF là impurity importance, chịu ảnh hưởng số chiều/tương quan, không phải phần trăm đóng góp nhân quả.

## 11. Thư mục kết quả: mở những gì trước?

Các đường dẫn dưới đây xuất hiện **sau khi chạy**, không được đóng sẵn như kết quả mới trong gói này.

```text
run_output/
├── run_status.json                       # hoàn tất toàn bộ tám bước chưa?
├── logs/                                 # lỗi hoặc tiến độ của từng bước
├── results/
│   ├── graph_stats.json                   # số node, cạnh và thống kê lọc
│   ├── metrics_summary.csv               # bảng phân loại trung bình/std
│   ├── metrics_all_seeds.csv              # số riêng từng seed
│   ├── ranking_summary.csv               # bảng ranking trung bình/std
│   ├── orientation_summary.csv           # phân biệt chiều liên kết
│   ├── label_shuffle_all_seeds.csv        # kiểm tra xáo nhãn
│   └── seed42/                           # seed43, seed44 tương tự
│       ├── prepared/                     # node, context, cạnh dương đã che
│       ├── train_pairs.csv               # câu hỏi + nhãn train
│       ├── validation_pairs.csv          # câu hỏi + nhãn validation
│       ├── tuning.csv                    # cấu hình thử và AP validation
│       ├── validation_predictions.csv    # điểm validation
│       ├── joint_matched/                # test khó: pairs, predictions, metrics
│       ├── random/                       # test đối chiếu, cùng model
│       ├── ratio10/, ratio100/            # ứng viên và chỉ số ranking
│       ├── leakage_audit.json            # kiểm tra context/split
│       ├── negative_sampling.json        # thống kê lấy mẫu
│       ├── gnn_metadata.json             # checkpoint/epoch/lựa chọn GNN
│       └── classifiers.joblib, *.pt       # model/checkpoint đã học
├── positive_audit_results/                # độ khó dương và âm ghép
├── threshold_audit_results/               # các chính sách ngưỡng
├── proposal_evidence/                     # plan, importance, lỗi, giả thuyết
└── BAO_CAO_PHAN_HOI_GOP_Y.md               # tóm tắt sinh từ số liệu
```

Cây trên chỉ liệt kê các file chính, không phải toàn bộ file tự sinh. Mỗi CSV có nhiệm vụ riêng: cặp/nhãn là đầu vào chấm; predictions là điểm từng cặp; metrics là số đo; summary là gộp seed. Chúng giúp kiểm tra kết luận từ số liệu gốc.

Đọc nhanh theo thứ tự: trạng thái → `metrics_summary.csv` lọc `joint_matched` → ranking ratio100 → threshold audit → positive audit → logs nếu bất thường. Muốn giải thích một lỗi cụ thể, dùng `prepared/nodes.csv` đổi u,v thành handle rồi tra predictions.

## 12. Bảng và biểu đồ được xuất ở đâu trong code?

[build_report.py](../tools/build_report.py) tạo báo cáo PDF cuối kỳ từ các kết quả đã lưu trong kho. Phần bên dưới mô tả riêng [export_report_assets.py](../tools/export_report_assets.py) dùng để xuất bảng và biểu đồ của nhóm thí nghiệm nền.

Các hàm `metric`/`evaluate_ranking` tính số; `train_main` tổng hợp seed; `export_tables` trong công cụ exporter đọc các CSV/JSON đã hoàn tất để chọn đúng hàng và tạo bảng. `export_figure1` vẽ biểu đồ AP từ chính các hàng số liệu đó.

| File sau lệnh xuất, trong `report_assets/` | Nội dung/nguồn chính |
|---|---|
| `tables/table_01_experimental_plan.csv` | Kế hoạch TN1–TN4 từ proposal evidence |
| `tables/table_02_main_models.csv` | Phương pháp chính: AP/AUC/F1 từ metrics summary |
| `tables/table_A1_all_models.csv` | Toàn bộ phương pháp được exporter chọn từ summary |
| `tables/table_02b_error_examples.csv` | Ví dụ dự đoán sai đã lưu |
| `tables/table_03_ablation.csv` | Fusion và các biến thể bỏ nhóm đặc trưng |
| `tables/table_04_balanced_matched.csv` | Phân nhóm với âm ghép 1:1, không phải bảng chính có reverse |
| `tables/table_05_ranking_ratio100_k10.csv` | MRR, R@10, P@10 và nDCG@10 |
| `tables/table_06_thresholds.csv` | Ba ngưỡng Fusion; các giá trị là gộp seed |
| `tables/table_07_split_sizes.csv` | Kích thước context và dương/âm từng split, từng seed |
| `tables/figure_01_ap_data.csv` | Số liệu AP của biểu đồ, hai profile test |
| `figures/figure_01_ap_comparison.svg` | Biểu đồ vector dễ phóng lớn |
| `figures/figure_01_ap_comparison.pdf` | Cùng biểu đồ dạng PDF, chưa phải báo cáo PDF |
| `asset_manifest.json` | Nguồn, hash, số hàng và file xuất để đối chiếu |

Vậy exporter tạo **9 CSV bảng + 1 CSV dữ liệu hình**, cùng hình SVG/PDF. Công cụ kiểm tra run đã hoàn tất đủ tám bước, không chèn hình vào Word và không tự viết báo cáo PDF. Sơ đồ luồng trong mục 2 là hướng dẫn đọc logic; không phải một sơ đồ kết quả tự sinh bởi exporter.

## 13. Những điều cần nói rõ khi trình bày

1. Dữ liệu có hướng; dyad chỉ là đơn vị để chặn hai chiều khi chia.
2. Tất cả graph features/embedding/message passing lấy từ context. Đặc trưng dễ đoán từ đường hai bước có thể hợp lệ, nên cần audit độ khó cả dương và âm.
3. Chọn cấu hình và ngưỡng bằng validation; chấm test sau khi cố định. Không thử ngưỡng test để lấy kết quả đẹp hơn.
4. Fusion ghép các nguồn thông tin; không bảo đảm luôn thắng GNN/baseline ở mọi metric hoặc profile.
5. Kết quả đang là snapshot reconstruction. Timestamp văn bản chưa xác minh; chưa được kết luận dự đoán tương lai hoặc đã loại trừ mọi leakage thời gian.
6. Ngưỡng F1 có thể cho recall cao nhưng FP nhiều; phải đọc thêm precision/FPR và ranking.
7. GNN có ngân sách epoch hữu hạn; ranking là ứng viên lấy mẫu, chỉ nguồn có test dương. Không suy rộng trực tiếp sang triển khai toàn mạng.

## 14. Các mô hình mở rộng hoạt động ra sao?

### 14.1. Directed SVD phân biệt hai hướng như thế nào?

Mở [PairEncoder](../code/run_directed_svd.py#L101). Ma trận A có hàng là người theo dõi, cột là người được theo dõi. Nếu An theo dõi Bình thì A[An, Bình] bằng 1. Phần tử A[Bình, An] vẫn có thể bằng 0.

1. Tạo A từ các cạnh context. Cạnh cần chấm điểm đã bị che.
2. Giữ 32 thành phần của phép phân rã A ≈ UΣVᵀ. Mỗi tài khoản có một vector nguồn từ U√Σ và một vector đích từ V√Σ.
3. Với u → v, lấy vector nguồn của u và vector đích của v. Đổi hướng sẽ lấy hai vector khác. Tổng 32 tích từng chiều cho điểm `DirectedSVD_Dot`.
4. Để huấn luyện LR hoặc RF, giữ lại cả 32 tích và 32 chênh lệch tuyệt đối. Như vậy mỗi cặp có 64 cột. Thêm 7 cột cấu trúc được 71 cột. Thêm 3 cột văn bản được 74 cột.

[Đọc bảng kết quả SVD](../results_final/svd/classification_summary.csv). So sánh hai dòng SVD dùng RF trên cùng tập âm ghép. Có văn bản, AP đạt 0,6309. Bỏ văn bản, AP còn 0,6307. Chênh lệch 0,0002 qua ba seed chưa đủ để kết luận văn bản cải thiện ổn định.

### 14.2. Directed GAE học từ những cạnh nào?

Trong [DirectedGAE](../code/run_xgb_gae.py#L29), vai trò nguồn nhận thông tin từ các tài khoản mà u theo dõi. Vai trò đích nhận thông tin từ những người theo dõi v. Mô hình chuẩn hóa hai vector rồi chấm điểm bằng 6 lần tích vô hướng của chúng.

[train_gae](../code/run_xgb_gae.py#L99) học cách dựng lại cạnh context. Hàm mất mát dành 50% trọng số cho cạnh có thật, 25% cho chiều đảo vắng mặt và 25% cho các cặp âm lấy mẫu. Mục đích là tăng điểm cạnh có thật và hạ điểm hai loại âm. Các dyad dành riêng cho đánh giá được loại khỏi quá trình lấy âm. Chọn vector ở lần đánh giá có AP validation tốt nhất. Nếu qua 40 epoch mà không cải thiện theo điều kiện trong code, quá trình huấn luyện dừng sớm.

### 14.3. XGBoost thay đổi phần nào?

[feature_sets](../code/run_xgb_gae.py#L139) giữ 7 cột cấu trúc và 3 cột văn bản, thay nhóm 64 cột ở giữa bằng SVD hoặc GAE. [fit_classifiers](../code/run_xgb_gae.py#L153) thử XGBoost với 180 cây, tốc độ học 0,05 và độ sâu tối đa 3 hoặc 6. AP validation quyết định cấu hình được giữ.

Để so sánh bộ phân loại, giữ cùng biểu diễn SVD rồi đổi RF sang XGBoost. Trên bộ âm ghép, AP lần lượt là 0,6309 và 0,6272. Để so sánh biểu diễn, giữ RF rồi đổi từ SVD sang GAE. AP của GAE Fusion RF là 0,6026. [Xem bảng so sánh](../results_final/top_k/classification_summary.csv).

## 15. Đọc kết quả xếp hạng âm khó

Giả sử An có một cạnh thật cần tìm. Tỷ lệ 1:10 đặt mục tiêu có 10 ứng viên âm cho mỗi cạnh thật. Với 1:100, mục tiêu tăng lên 100. Đánh giá riêng từng tài khoản nguồn, sau đó lấy trung bình.

1. [Chuẩn bị mô hình](../code/prepare_hard_ranking.py) và dùng lại tập chia của thí nghiệm.
2. [Ghép ứng viên](../code/run_hard_ranking.py#L25) giữ đích thật, các âm đảo chiều và số ứng viên của từng nguồn. Ưu tiên âm có cùng trạng thái có hoặc không có đường đi hai bước với đích thật. Tiếp theo, chọn đích gần nhất theo bậc vào, số đường hai bước và cosine văn bản. Mỗi âm chỉ dùng một lần cho một nguồn.
3. Khi cần nới điều kiện hai bước, chương trình đánh dấu để [phân tích theo nhóm](../results_final/hard_ranking/matching_groups.csv). Độ khó giữa các nguồn có thể khác nhau.
4. [Ba biến thể LR](../code/run_hard_ranking.py#L117) thử riêng nhóm bậc, nhóm đường đi và cặp Adamic–Adar với bậc vào. Đây là cách kiểm tra cấu trúc nào hữu ích cho xếp hạng.

Trong [comparison.csv](../results_final/hard_ranking/comparison.csv), chọn `profile` là `ratio10` hoặc `ratio100`. Cột `precision_at_10_random` dùng danh sách gốc, `precision_at_10_matched` dùng âm ghép và `precision_at_10_delta` bằng điểm ghép trừ điểm gốc.

| Phương án | P@10 âm ghép 1:10 | P@10 âm ghép 1:100 |
|---|---:|---:|
| LR_AA_in | 0,1453 | 0,0826 |
| Structural_LR | 0,1437 | 0,0835 |
| SVD_Fusion_RF | 0,1362 | 0,0700 |

Structural LR có P@10 cao nhất ở 1:100. LR_AA_in dẫn ở 1:10. SVD Fusion RF có AP phân loại cao nhất. Ba nhận xét này có thể cùng đúng vì AP gộp các cặp, còn P@10 chỉ quan tâm mười vị trí đầu của từng nguồn. Tập ứng viên của hai bài đánh giá cũng khác nhau.

## 16. Tìm kết quả trên báo cáo

- [Báo cáo PDF](../BaoCao.pdf) trang 5 tổng hợp 24 phương án. Tìm tên trong [mã tạo báo cáo](../tools/build_report.py#L306) để biết bảng được đọc từ đâu.
- Trang 7, 9 và 11 dùng tên “Fusion RF (DirectedWalk)” cho khóa `Fusion_RF`. [Danh sách hiển thị](../tools/build_report.py#L345) giúp đối chiếu nhãn với CSV.
- [Bảng tra cứu tương tác](../A2_Tra_cuu_code_va_mo_hinh.html) có ô tìm kiếm theo tên mô hình. Mở bằng trình duyệt sau khi tải kho về máy.
- [Demo](../tools/demo_offline.py) đọc điểm đã lưu để xếp hạng ứng viên của một nguồn. [58 kiểm thử](../logs/run_check/tests.log) chạy được bằng dữ liệu mẫu. Xem [hướng dẫn chạy](../README.md) để phân biệt lệnh nào cần gói dữ liệu đầy đủ.
