# G05 · A.2 | Bản cuối kỳ Bluesky

**[Đọc giải thích code và công thức](docs/HUONG_DAN_CODE_LOGIC.md)** · [Mở main.py](main.py) · [Đọc báo cáo](BaoCao.pdf) · [Tra cứu code và mô hình](A2_Tra_cuu_code_va_mo_hinh.html) · [Kiểm thử](logs/run_check/tests.log)

## Bắt đầu từ đâu?

Mở [main.py](main.py) để xem lệnh gọi từng bước. [run_training.py](pipeline/run_training.py) điều phối huấn luyện. [run_pipeline.py](models/run_pipeline.py) chia dữ liệu và tạo đặc trưng. [Directed SVD](models/run_directed_svd.py), [GAE và XGBoost](models/run_xgb_gae.py) cùng [xếp hạng âm khó](ranking/run_hard_ranking.py) nằm trong cùng dự án.

Trên GitHub, đọc [hướng dẫn chi tiết](docs/HUONG_DAN_CODE_LOGIC.md) trực tiếp. Muốn tìm một mô hình trong bảng tương tác, mở A2_Tra_cuu_code_va_mo_hinh.html bằng trình duyệt trên máy, giữ tệp cạnh main.py.

## Đọc kết quả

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
.\.venv\Scripts\python.exe main.py test
~~~

## Chạy với dữ liệu nội bộ

Kho chỉ chứa các bảng tổng hợp. Các tệp CSV gốc, văn bản người dùng, vector, điểm từng cặp và tập chia chi tiết được giữ riêng. [Danh mục bảy tệp đầu vào](docs/INPUT_MANIFEST.json) ghi đường dẫn tương đối, kích thước và SHA-256.

Để chạy demo, kiểm tra kết quả hoặc tái tạo PDF, đặt `A2_PROJECT_ROOT` trỏ đến **thư mục gói đầy đủ** có `INPUT_MANIFEST.json`, `data`, `text_assets`, `results_reference` và `results_final`. Thay đường dẫn ví dụ bên dưới bằng thư mục trên máy.

~~~powershell
$env:A2_PROJECT_ROOT = 'D:\DuLieuNoiBo\A2_Bluesky'
python main.py check
python main.py demo --source 6 --seed 42 --top-k 10
~~~

Riêng lệnh `train` có thể dùng bộ bảy đầu vào trong `data` và `text_assets` theo danh mục. Chọn các đường dẫn đầu ra mới cho từng lần chạy.

~~~powershell
.\.venv\Scripts\python.exe main.py train --out ../a2_train --seeds 42 43 44 --jobs 4
.\.venv\Scripts\python.exe main.py benchmark --out ../a2_bench
.\.venv\Scripts\python.exe main.py top-k --out ../a2_topk
.\.venv\Scripts\python.exe main.py prepare --work ../a2_enc
.\.venv\Scripts\python.exe main.py hard-ranking --work ../a2_enc --out ../a2_hard
.\.venv\Scripts\python.exe main.py report ../BaoCao_moi.pdf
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

## Chức năng các thư mục

| Thư mục | Vai trò |
|---|---|
| data_collection | Thu thập bài đăng bằng Bluesky API. Chạy riêng khi cần cập nhật, không tự gọi từ main.py. |
| data_preparation | Làm sạch văn bản và kiểm tra cột FechaHora. |
| models | Cấu trúc, DirectedWalk, GraphSAGE, SVD, GAE, RF và XGBoost. |
| ranking | Xây dựng danh sách ứng viên, đánh giá Top-K và âm khó. |
| evaluation | Tổng hợp, kiểm chứng kết quả và kiểm thử. |
| pipeline | Điều phối huấn luyện và các thí nghiệm. |
| tools | Demo, xuất báo cáo PDF và bảng tham chiếu. |
| data, text_assets | Nằm trong gói riêng, gồm hai CSV và năm tệp phục vụ sử dụng lại SBERT. |
| results_reference, results_final | Bản GitHub gồm các bảng tổng hợp. Tập chia và dự đoán chi tiết nằm trong gói riêng. |
| logs | Nhật ký 58 kiểm thử trong run_check. |

## Thu thập dữ liệu riêng khi cần

Không cần chạy hai lệnh này để xem demo hay tái lập thí nghiệm với bộ dữ liệu đã có. Lệnh đầu gọi dịch vụ trực tuyến và có thể mất nhiều giờ. Bộ thu thập lấy cửa sổ hai năm trước mốc ghi nhận từng tài khoản. Khi tiếp tục với cùng thư mục, các tài khoản đã hoàn thành được bỏ qua.

~~~powershell
python data_collection/collect_bluesky_posts.py --input data/BlueSky_dataset.csv --out-dir ../a2_raw
python data_preparation/preprocess_bluesky_posts.py --input ../a2_raw/posts_raw.jsonl --out-dir ../a2_clean
~~~

Tệp users_text.csv mới có thể khác cohort 4.506 tài khoản và không được tự động thay cho users_text_4506.csv. Không ghép vector cũ với dữ liệu mới nếu chưa kiểm tra ID và nội dung.
