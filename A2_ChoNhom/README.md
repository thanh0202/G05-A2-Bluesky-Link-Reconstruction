# G05 · A.2 | Tài liệu dành cho nhóm

## Bản cuối kỳ

**[Mở mã nguồn cuối kỳ](A2_Bluesky/)** · [Hướng dẫn chạy](A2_Bluesky/README.md) · [Báo cáo PDF](A2_Bluesky/BaoCao.pdf) · [Tra cứu mã nguồn và 24 phương án](A2_Tra_cuu_code_va_mo_hinh.html)

Vào thư mục `A2_Bluesky` để dùng bản mới. Mở [models](A2_Bluesky/models/) để xem các mô hình, [ranking](A2_Bluesky/ranking/) để xem cách đánh giá Top-K và [results_final](A2_Bluesky/results_final/) để đối chiếu kết quả. Khi đọc trên máy, giữ tệp HTML cạnh thư mục `A2_Bluesky` để các liên kết hoạt động.

## Bản giữa kỳ 2

Phần hướng dẫn bên dưới dành cho mã nguồn cũ trong [code](code/). Các đường dẫn được tính từ thư mục `A2_ChoNhom`.

> Mã nguồn được đăng trực tiếp, không có ZIP/dữ liệu/vector kèm theo. Bổ sung đầu vào theo [data/README.md](data/README.md), [text_assets/README.md](text_assets/README.md) và [INPUT_MANIFEST.json](INPUT_MANIFEST.json) trước khi chạy.

## Tài liệu giữa kỳ 2

Các câu lệnh thực thi, dữ liệu và cấu hình giống bản nộp. Bản này thêm chú thích logic ngay trong code và một hướng dẫn đọc dành cho người chưa quen đồ án.

**Bắt đầu ở [HUONG_DAN_CODE_LOGIC.md](docs/HUONG_DAN_CODE_LOGIC.md).** Tài liệu giải thích bài toán, luồng chạy, từng file, các biến, đặc trưng và công thức, cách học mô hình, cách đọc kết quả và nguồn xuất bảng/hình.

Trong code, tìm `[LOGIC]` và `BƯỚC` để xem đầu vào → xử lý → lý do → đầu ra. File embedding cũng có diễn giải trực tiếp tại các đoạn lấy mẫu, loss, incoming/outgoing và checkpoint.

Tìm `[GIỮA KỲ - CODE CŨ]` để đọc các dòng trích từ Midterm 1. Đọc tiếp `[SAU GÓP Ý]` và đoạn đang chạy ngay bên cạnh để so sánh. Nhãn `[BỔ SUNG SAU GÓP Ý]` chỉ những phần được viết thêm.

## Chạy sau khi bổ sung đầu vào

Sau khi bổ sung đầu vào, mở PowerShell tại thư mục chứa README này:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -u .\code\run_midterm.py --out-dir .\run_output --seeds 42 43 44 --jobs 4
```

`run_output` phải là thư mục mới hoặc rỗng. Chương trình chỉ báo hoàn tất sau đủ tám bước. Nếu chạy lại, chọn tên mới, ví dụ `--out-dir .\run_output_02`.

Không cần thu thập lại bài đăng hoặc tải lại mô hình SBERT nếu bạn đã có đúng tài sản text: đặt năm file theo [text_assets/README.md](text_assets/README.md). Vẫn phải cài các thư viện trong requirements để huấn luyện RF/LR/DirectedWalk/GNN.

Kiểm thử logic riêng:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s code -p test_pipeline.py -v
```

Xuất bảng/hình sau khi đã chạy đầy đủ:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe .\tools\export_report_assets.py --results-dir .\run_output --out-dir .\report_assets
```

## Hai bản khác nhau ở đâu?

| Nội dung | Bản nộp | Bản gửi nhóm |
|---|---|---|
| Thuật toán, cấu hình, đầu vào | Giống nhau | Giống nhau |
| Chú thích trong code | Ý chủ chốt | Giải thích thêm logic và cách đọc biến |
| Hướng dẫn | README ngắn | README + tài liệu chi tiết |
| Kết quả và báo cáo cũ | Không đóng kèm | Không đóng kèm |

Hai bản đã được kiểm tra 9/9 file có cùng cấu trúc lệnh Python, kể cả docstring, bỏ qua vị trí dòng. Cú pháp và hash đầu vào trong các gói nguồn tham chiếu đã được kiểm tra. Đây là kiểm tra cho lần đóng gói; chưa chạy lại mô hình hoặc 56 tình huống kiểm thử. Bảy đầu vào được ghi trong [INPUT_MANIFEST.json](INPUT_MANIFEST.json).

Thêm chú thích làm đổi hash code. Bằng chứng Rev2 cũ cần giữ riêng; chạy bản nào vào một thư mục output mới để tạo provenance của bản đó. Không sửa hash cũ để vượt kiểm tra. Kho này chứa mã nguồn/tài liệu để học và tái chạy sau khi bổ sung đầu vào; bài nộp môn học vẫn cần báo cáo PDF và logs phù hợp.
