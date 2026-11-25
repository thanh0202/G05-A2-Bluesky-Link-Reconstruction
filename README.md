# G05 – A.2 | Bluesky Directed Link Reconstruction

Hai bản mã nguồn được đăng trực tiếp để xem và đọc trên GitHub:

| Phiên bản | Mở thư mục | Mục đích |
|---|---|---|
| **Bản nộp** | [A2_Nop](A2_Nop/README.md) | Chú thích ngắn, giữ các ý chủ chốt và hướng dẫn chạy |
| **Bản gửi nhóm** | [A2_ChoNhom](A2_ChoNhom/README.md) | Thêm chú thích logic trong code và tài liệu chi tiết |

**[Đọc giải thích code, công thức và sơ đồ hoạt động](A2_ChoNhom/docs/HUONG_DAN_CODE_LOGIC.md).**

Tìm `[GIỮA KỲ - CODE CŨ]` trong file Python để xem đoạn trích từ bản Midterm 1, đặt ngay cạnh phần đã sửa. Dòng `[SAU GÓP Ý]` giải thích thay đổi, còn `[BỔ SUNG SAU GÓP Ý]` đánh dấu phần viết thêm. Các đoạn trích dùng `#` để Python bỏ qua khi chạy.

## Bài toán và phương pháp

Khôi phục cạnh follow bị che trong một snapshot Bluesky có hướng: người theo dõi → người được theo dõi. Chưa đánh giá quan hệ tương lai. Cohort 4.506 tài khoản; sau lọc có 28.509 cạnh có hướng và 17.833 dyad.

Các hướng của một dyad cùng phần chia; chỉ context được dùng tính đặc trưng đồ thị, DirectedWalk và truyền thông tin GNN. Train để học, validation để chọn cấu hình/ngưỡng, test đánh giá sau khi cố định. Fusion RF ghép 7 đặc trưng cấu trúc + 64 DirectedWalk + 3 text; có baseline, ablation, GNN, âm khó, phân tích độ khó dương/âm, ranking và ngưỡng.

## Cây thư mục

```text
A2_Nop/                         # bản chú thích ngắn
  code/                         # 6 module chính + 2 script chuẩn bị dữ liệu
  tools/export_report_assets.py # xuất bảng/hình từ kết quả đã chạy
  data/README.md                # đầu vào CSV cần bổ sung
  text_assets/README.md         # vector SBERT và metadata cần bổ sung
  INPUT_MANIFEST.json           # tên, kích thước và SHA256 của 7 đầu vào
  requirements*.txt
  README.md
A2_ChoNhom/                      # cùng lệnh thực thi, thêm giải thích
  code/, tools/, data/, text_assets/
  docs/HUONG_DAN_CODE_LOGIC.md
  INPUT_MANIFEST.json
  requirements*.txt
  README.md
SHA256SUMS.txt                  # hash các file nguồn/tài liệu
package_validation.json         # phạm vi kiểm chứng
```

## Chạy

Kho này chứa mã nguồn và tài liệu; **không chứa ZIP, CSV dữ liệu gốc, vector SBERT, kết quả hoặc logs cũ**. Chọn một bản, bổ sung bảy đầu vào theo `INPUT_MANIFEST.json`, rồi làm theo README của bản đó. Hai bản yêu cầu cùng dữ liệu; chỉ khác phần giải thích.

Đọc [CSV cần đặt ở đâu](A2_Nop/data/README.md) và [tài sản text cần đặt ở đâu](A2_Nop/text_assets/README.md). Không dùng tên `seed42` trong tài sản text để suy ra bộ cạnh chia cũ được tái dùng: thí nghiệm mới chia lại cạnh theo các seed đã chọn.

## Kiểm chứng

18 file Python của hai bản đã được kiểm tra cú pháp; 9 cặp file có cùng cấu trúc lệnh Python, kể cả docstring, bỏ qua vị trí dòng. Chỉ chú thích và hướng dẫn khác nhau. [package_validation.json](package_validation.json) và [SHA256SUMS.txt](SHA256SUMS.txt) ghi kết quả kiểm tra/đối chiếu.

Lần đăng GitHub này không huấn luyện lại mô hình, không chạy lại bộ 56 kiểm thử và không sinh kết quả mới. Khi chạy, chọn output mới; giữ bằng chứng Rev2 cũ riêng vì thêm chú thích làm đổi hash code. Bài nộp môn học vẫn cần báo cáo PDF và logs phù hợp.
