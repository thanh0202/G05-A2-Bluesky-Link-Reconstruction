# G05 · A.2 | Bản cuối kỳ Bluesky

**[Đọc giải thích code và công thức](docs/HUONG_DAN_CODE_LOGIC.md)** · [Mở main.py](code/main.py) · [Đọc báo cáo](BaoCao.pdf) · [Tra cứu code và mô hình](A2_Tra_cuu_code_va_mo_hinh.html) · [Kiểm thử](logs/run_check/tests.log)

## Bắt đầu từ đâu?

Mở PowerShell ở thư mục A2_ChoNhom. Chạy **python code/main.py --help** để xem các lệnh. Đường dẫn tương đối của các lệnh qua main.py được tính từ A2_ChoNhom.

| Nơi lưu | Số tệp Python | Nhiệm vụ |
|---|---:|---|
| [code/](code/) | 17 | Điều phối, làm sạch, kiểm tra thời gian, mô hình, xếp hạng và kiểm thử |
| [data_collection/](data_collection/) | 1 | Lấy bài đăng qua Bluesky API khi cần |
| [tools/](tools/) | 3 | Demo, xuất bảng và tạo báo cáo PDF |

Mở [main.py](code/main.py) để xem lệnh gọi từng bước. [run_training.py](code/run_training.py) điều phối huấn luyện. [run_pipeline.py](code/run_pipeline.py) chia dữ liệu và tạo đặc trưng. [Directed SVD](code/run_directed_svd.py), [GAE và XGBoost](code/run_xgb_gae.py) cùng [xếp hạng âm khó](code/run_hard_ranking.py) nằm trong cùng dự án.

Trên GitHub, đọc [hướng dẫn chi tiết](docs/HUONG_DAN_CODE_LOGIC.md) trực tiếp. Muốn tìm một mô hình trong bảng tương tác, mở A2_Tra_cuu_code_va_mo_hinh.html bằng trình duyệt trên máy, giữ tệp cạnh README.md.

## Xem kết quả chạy theo seed

Từ thư mục `A2_ChoNhom`, dùng Python 3.13 để kiểm tra và xem demo từ điểm đã lưu. Hai lệnh này chỉ cần thư viện chuẩn.

~~~powershell
python code/main.py check
python code/main.py demo --source 6 --seed 42 --top-k 10
~~~

`python code/main.py` chạy lần lượt cả hai bước. Dùng `python code/main.py demo --list-models` để xem tên 24 phương án. Có thể đổi seed thành 43 hoặc 44. Để kết xuất lại PDF, cài các thư viện ở mục kiểm thử, dùng Windows có phông Segoe UI và chạy `python code/main.py report ../BaoCao_moi.pdf` với tên tệp mới.

| Kết quả | Tệp cần mở |
|---|---|
| Tập chia và điểm gốc | [Seed 42](results_reference/results/seed42/) · [Seed 43](results_reference/results/seed43/) · [Seed 44](results_reference/results/seed44/) |
| Ví dụ một cặp u → v | [Nhãn và điểm 16 phương án gốc](results_reference/results/seed42/joint_matched/test_predictions.csv) · [4 phương án SVD](results_final/svd/seed42_joint_matched_scores.csv) · [4 phương án GAE và XGBoost](results_final/top_k/seed42_joint_matched_scores.csv) |
| Kiểm tra rò rỉ | [Cạnh đảo và đường hai bước](results_reference/results/seed42/leakage_audit.json) · [Xáo nhãn](results_reference/results/label_shuffle_all_seeds.csv) |
| Phân tích bổ sung | [Độ khó mẫu dương](results_reference/positive_audit_results/) · [Chọn ngưỡng](results_reference/threshold_audit_results/) · [Importance và ví dụ sai](results_reference/proposal_evidence/) |
| So sánh theo seed | [Phân loại gốc](results_reference/results/metrics_all_seeds.csv) · [SVD](results_final/svd/per_seed_metrics.csv) · [GAE và XGBoost](results_final/top_k/per_seed_metrics.csv) |
| Xếp hạng | [Danh sách ngắn](results_final/paired_ranking/) · [Top-K](results_final/top_k/ranking_per_seed.csv) · [Âm khó](results_final/hard_ranking/) |
| Nhật ký | [Các bước chạy](logs/) · [Đối chiếu kết quả](logs/run_check/comparison.csv) · [Log benchmark](results_final/logs/) |

Để so sánh điểm cho cùng một cặp, ghép theo đúng seed, bộ test, nguồn u và đích v. Đổi u và v là một dự đoán khác. Cột nhãn 0 biểu thị chiều chưa quan sát trong snapshot. Các bảng `test_predictions.csv` dùng cho phân loại. Điểm từng truy vấn xếp hạng có trong `query_metrics.csv` hoặc các tệp `*_queries.csv`.

Kho có 282 tệp kết quả và nhật ký, gồm 191 tệp trong [results_reference](results_reference/), 68 trong [results_final](results_final/) và 23 trong [logs](logs/). Ba tệp NPZ lưu cặp ID số và nhãn của danh sách âm ghép. Dùng `numpy.load(..., allow_pickle=False)` để đọc chúng. Các tệp lớn có thể cần tải về để mở đầy đủ.

ID số chỉ dùng để đối chiếu trong nghiên cứu. Ba bảng `prepared/nodes.csv` chứa tên tài khoản, văn bản gốc và vector được giữ riêng. Đường dẫn trên máy cá nhân đã được thay bằng đường dẫn tương đối trong ba nhật ký và hai tệp JSON về nguồn dữ liệu. Các log lịch sử phản ánh cấu trúc thư mục tại thời điểm chạy.

Lệnh `check` trên bản GitHub tính lại thống kê từ kết quả từng seed và kiểm tra nhãn, chia dyad, xếp hạng âm khó. Kiểm tra SHA-256 của bảy đầu vào và huấn luyện lại cần gói nội bộ.

## Đọc bảng tổng hợp

| Nội dung | Vị trí |
|---|---|
| 16 phương án gốc | [Phân loại](results_reference/results/metrics_summary.csv) và [xếp hạng](results_reference/results/ranking_summary.csv) |
| Directed SVD | [Phân loại và đối chứng](results_final/svd/classification_summary.csv) |
| Directed GAE và XGBoost | [Phân loại](results_final/top_k/classification_summary.csv) và [xếp hạng Top-K](results_final/top_k/ranking_summary.csv) |
| Âm khó 1:10 và 1:100 | [So sánh](results_final/hard_ranking/comparison.csv) và [phân nhóm ghép](results_final/hard_ranking/matching_groups.csv) |

Các bảng phân loại có phương án đối chứng lặp lại. Tính theo tên duy nhất có 24 phương án. Bản PDF trên GitHub dùng tên **Fusion RF (DirectedWalk)** cho `Fusion_RF` đủ 74 đặc trưng. Biến thể `Structure_DirectedWalk_RF` dùng 71 đặc trưng. Bản GitHub đã lược thông tin cá nhân của nhóm.

## Chạy 58 kiểm thử với mã nguồn trên GitHub

Mở PowerShell tại thư mục `A2_ChoNhom`, dùng Python 3.13. Bộ kiểm thử dùng dữ liệu mẫu và có thể chạy độc lập với bộ dữ liệu nghiên cứu.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code/main.py test
~~~

## Chạy với dữ liệu nội bộ

[Danh mục bảy tệp đầu vào](docs/INPUT_MANIFEST.json) ghi đường dẫn tương đối, kích thước và SHA-256 của các tệp gốc. Để kiểm tra cả bảy tệp hoặc chạy lại các thí nghiệm, đặt `A2_PROJECT_ROOT` trỏ đến **thư mục gói đầy đủ** có `INPUT_MANIFEST.json`, `data`, `text_assets`, `results_reference` và `results_final`. Thay đường dẫn ví dụ bên dưới bằng thư mục trên máy.

~~~powershell
$env:A2_PROJECT_ROOT = 'D:\DuLieuNoiBo\A2_Bluesky'
python code/main.py check
python code/main.py demo --source 6 --seed 42 --top-k 10
~~~

Riêng lệnh `train` có thể dùng bộ bảy đầu vào trong `data` và `text_assets` theo danh mục. Chọn các đường dẫn đầu ra mới cho từng lần chạy.

~~~powershell
.\.venv\Scripts\python.exe code/main.py train --out ../a2_train --seeds 42 43 44 --jobs 4
.\.venv\Scripts\python.exe code/main.py benchmark --out ../a2_bench
.\.venv\Scripts\python.exe code/main.py top-k --out ../a2_topk
.\.venv\Scripts\python.exe code/main.py prepare --work ../a2_enc
.\.venv\Scripts\python.exe code/main.py hard-ranking --work ../a2_enc --out ../a2_hard
.\.venv\Scripts\python.exe code/main.py report ../BaoCao_moi.pdf
~~~

| Lệnh | Tác vụ |
|---|---|
| train | Dựng đồ thị từ CSV và SBERT đã lưu. Huấn luyện, kiểm định và xuất thống kê theo tám bước. |
| benchmark | Kiểm tra mốc thời gian, chạy Directed SVD và đánh giá danh sách ngắn trên các tập chia tham chiếu. |
| top-k | Chạy GAE và XGBoost, kiểm tra lại điểm SVD, xếp hạng 1:10 và 1:100. Giữ riêng dyad của ứng viên khi lấy âm cho GAE. |
| prepare | Tạo trọng số và vector ở thư mục làm việc mới dành cho bước hard-ranking. |
| hard-ranking | Dùng đúng thư mục làm việc vừa tạo. Giữ cố định mô hình, đích đúng và số ứng viên khi thay âm. |
| report | Xuất PDF từ số liệu lưu kèm. Dùng ReportLab và phông Segoe UI của Windows. Phần nhận định viết theo những kết quả này. |

Các lệnh benchmark, top-k và prepare sử dụng bộ chia, vector và kết quả tham chiếu đóng gói. Chúng không tự lấy đầu ra mới của lệnh train. Lệnh report và demo cũng đọc kết quả lưu kèm. Nếu thay dữ liệu hoặc seed, cần tạo và kiểm chứng lại các đầu vào liên quan trước khi diễn giải số mới.

## Tìm từng phần trong code/

| Công việc | Tệp |
|---|---|
| Chọn lệnh và điều phối | [main.py](code/main.py), [run_training.py](code/run_training.py), [run_benchmarks.py](code/run_benchmarks.py) |
| Dữ liệu | [preprocess_bluesky_posts.py](code/preprocess_bluesky_posts.py), [audit_temporal_scope.py](code/audit_temporal_scope.py) |
| Đặc trưng và mô hình | [run_pipeline.py](code/run_pipeline.py), [embedding_models.py](code/embedding_models.py), [run_directed_svd.py](code/run_directed_svd.py), [run_xgb_gae.py](code/run_xgb_gae.py) |
| Xếp hạng | [paired_candidate_ranking.py](code/paired_candidate_ranking.py), [ranking_xgb_gae.py](code/ranking_xgb_gae.py), [prepare_hard_ranking.py](code/prepare_hard_ranking.py), [run_hard_ranking.py](code/run_hard_ranking.py) |
| Đánh giá | [summarize_results.py](code/summarize_results.py), [verify_results.py](code/verify_results.py), [check_results.py](code/check_results.py), [test_pipeline.py](code/test_pipeline.py) |

## Thu thập dữ liệu riêng khi cần

Không cần chạy hai lệnh này để xem demo hay tái lập thí nghiệm với bộ dữ liệu đã có. Lệnh đầu gọi dịch vụ trực tuyến và có thể mất nhiều giờ. Bộ thu thập lấy cửa sổ hai năm trước mốc ghi nhận từng tài khoản. Khi tiếp tục với cùng thư mục, các tài khoản đã hoàn thành được bỏ qua.

~~~powershell
python data_collection/collect_bluesky_posts.py --input data/BlueSky_dataset.csv --out-dir ../a2_raw
python code/preprocess_bluesky_posts.py --input ../a2_raw/posts_raw.jsonl --out-dir ../a2_clean
~~~

Tệp users_text.csv mới có thể khác cohort 4.506 tài khoản và không được tự động thay cho users_text_4506.csv. Không ghép vector cũ với dữ liệu mới nếu chưa kiểm tra ID và nội dung.
