> Mã nguồn được đăng trực tiếp, không có ZIP/dữ liệu/vector kèm theo. Bổ sung đầu vào theo [data/README.md](data/README.md), [text_assets/README.md](text_assets/README.md) và [INPUT_MANIFEST.json](INPUT_MANIFEST.json) trước khi chạy.

# G05 – A.2 | Code nộp: chú thích chủ chốt

Đây là bản code ngắn về phần giải thích. Các lệnh tính toán, cấu hình và đầu vào giống bản gửi nhóm; chú thích tập trung vào các bước chính. Kho chứa mã nguồn; cần bổ sung dữ liệu và vector theo INPUT_MANIFEST.json trước khi chạy. Báo cáo PDF và logs của thí nghiệm đã thực hiện cần đính kèm riêng theo yêu cầu môn học.

Tìm `[GIỮA KỲ - CODE CŨ]` để xem các đoạn code cũ chủ chốt được lưu bằng `#` ngay cạnh phần đã sửa.

## Bài toán và phương pháp

Khôi phục quan hệ follow bị ẩn trong một snapshot Bluesky **có hướng**: người theo dõi → người được theo dõi. Chỉ xét cohort 4.506 tài khoản; dữ liệu sau lọc có 28.509 cạnh có hướng, tương ứng 17.833 dyad. Đây chưa phải đánh giá dự đoán quan hệ tương lai.

Chia theo dyad để hai hướng của cùng cặp nằm chung một phần. Chỉ đồ thị context được dùng tính cấu trúc, học DirectedWalk và truyền thông tin GNN. Train học tham số; validation chọn cấu hình và ngưỡng; test đánh giá mô hình đã cố định. Mô hình chính Fusion RF ghép 7 đặc trưng cấu trúc + 64 đặc trưng DirectedWalk + 3 đặc trưng text. Có baseline cấu trúc, SBERT, LR/RF, Directed GraphSAGE và ba ablation.

## Code cần xem

| File | Chức năng |
|---|---|
| [run_midterm.py](code/run_midterm.py) | Điều phối tám bước, ghi log và trạng thái |
| [run_pipeline.py](code/run_pipeline.py) | Đọc dữ liệu, chia cạnh, lấy mẫu, huấn luyện, đánh giá |
| [embedding_models.py](code/embedding_models.py) | DirectedWalk và baseline GNN có hướng |
| [summarize_results.py](code/summarize_results.py) | Phân nhóm độ khó, phân tích ngưỡng, tổng hợp bằng chứng |
| [verify_results.py](code/verify_results.py) | Kiểm tra split, nhãn, điểm dự đoán và số liệu đã lưu |
| [test_pipeline.py](code/test_pipeline.py) | Các tình huống kiểm thử logic riêng |
| `code/data_preparation/` | Hai script thu thập và làm sạch; không cần chạy lại khi đã chuẩn bị đủ đầu vào |
| [export_report_assets.py](tools/export_report_assets.py) | Xuất bảng CSV và biểu đồ từ một lần chạy đã hoàn tất |

`data/` cần có hai CSV đầu vào; `text_assets/` cần có SBERT đóng băng cùng mapping và metadata. Bổ sung đúng các file theo [INPUT_MANIFEST.json](INPUT_MANIFEST.json).

## Chạy

Sau khi bổ sung đầu vào, mở PowerShell tại thư mục chứa README này:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -u .\code\run_midterm.py --out-dir .\run_output --seeds 42 43 44 --jobs 4
```

`run_output` phải là thư mục mới hoặc rỗng. Chương trình chỉ báo hoàn tất sau đủ tám bước. Nếu chạy lại, chọn tên mới, ví dụ `--out-dir .\run_output_02`.

## Xem kết quả sau khi chạy

- `run_output/run_status.json`: kiểm tra `completed: true` và đủ tám bước.
- `run_output/results/metrics_summary.csv`: AP, AUC, F1 trung bình và độ lệch chuẩn theo seed; đọc `profile` cùng `model`.
- `run_output/results/ranking_summary.csv`: MRR, Precision/Recall/nDCG@10,20 trên tập ứng viên lấy mẫu.
- `run_output/positive_audit_results/`: độ khó cả dương và âm ghép cặp.
- `run_output/threshold_audit_results/`: so ngưỡng F1, balanced accuracy và FPR10 chọn trên validation.
- `run_output/proposal_evidence/`: experimental plan, importance, ví dụ lỗi và đối chiếu giả thuyết.
- `run_output/logs/`: nhật ký tám bước. File Markdown tự sinh chỉ là bản tóm tắt số liệu, chưa phải báo cáo PDF hoàn chỉnh.

Xuất bảng và hình để đưa vào báo cáo, sau khi chạy hoàn tất:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe .\tools\export_report_assets.py --results-dir .\run_output --out-dir .\report_assets
```

Kết quả ở `report_assets/tables/` và `report_assets/figures/`; công cụ không sửa Word/PDF báo cáo.

## Kiểm chứng và giới hạn

Lần chuẩn bị mã nguồn này đã đối chiếu cấu trúc lệnh Python của cả 9 file giữa hai bản, kiểm tra cú pháp, hash bảy đầu vào và tính toàn vẹn các gói nguồn tham chiếu. Chỉ phần giải thích khác nhau; chưa chạy lại mô hình hoặc bộ kiểm thử. Muốn chạy kiểm thử riêng:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s code -p test_pipeline.py -v
```

Chú thích làm đổi hash code. Giữ bằng chứng Rev2 cũ làm tham chiếu riêng; chạy bản này vào output mới để tạo provenance tương ứng. Không sửa hash bằng chứng cũ cho khớp. Kiểm tra cấu trúc không giải quyết được timestamp văn bản chưa xác minh, hội tụ GNN hoặc việc ranking mới dùng ứng viên lấy mẫu. AP không phải accuracy; nonedge nghĩa là chưa quan sát cạnh trong snapshot.
