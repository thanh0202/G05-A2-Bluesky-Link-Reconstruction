# G05 · A.2 | Khôi phục liên kết có hướng trên Bluesky

Nhóm che một số cạnh follow trong một lần quan sát mạng rồi đánh giá khả năng tìm lại chúng. Dữ liệu có 4.506 tài khoản, 28.509 cạnh có hướng và 17.833 cặp tài khoản khi gộp hai chiều. Hai hướng của cùng một cặp luôn nằm trong cùng phần chia. Kết quả chưa đánh giá dự báo theo thời gian.

## Bản cuối kỳ trong [A2_ChoNhom](A2_ChoNhom/)

[Hướng dẫn chi tiết từng bước và công thức](A2_ChoNhom/docs/HUONG_DAN_CODE_LOGIC.md) · [Bắt đầu từ main.py](A2_ChoNhom/code/main.py)

- [Mã nguồn và hướng dẫn chạy](A2_ChoNhom/README.md) gồm [17 tệp chính](A2_ChoNhom/code/), [1 tệp thu thập](A2_ChoNhom/data_collection/) và [3 công cụ](A2_ChoNhom/tools/).
- [Báo cáo PDF 15 trang](A2_ChoNhom/BaoCao.pdf) trình bày phương pháp, đối chứng, ablation, phân tích âm khó và giới hạn.
- [Tra cứu 24 phương án và các đoạn code](A2_ChoNhom/A2_Tra_cuu_code_va_mo_hinh.html) có ô tìm kiếm khi mở bằng trình duyệt trên máy. Sau khi clone kho, mở tệp HTML trong thư mục `A2_ChoNhom` để dùng các liên kết tương đối.
- [Kết quả xếp hạng âm khó](A2_ChoNhom/results_final/hard_ranking/comparison.csv) gồm 13 phương án với hai tỷ lệ ứng viên.

| Phép đánh giá | Phương án đứng đầu | Trung bình ba seed |
|---|---|---:|
| AP phân loại trên bộ âm ghép | SVD Fusion RF | 0,6309 |
| ROC-AUC phân loại trên bộ âm ghép | Structure DirectedSVD RF | 0,6660 |
| F1 phân loại trên bộ âm ghép | Directed GraphSAGE | 0,6331 |
| P@10 với âm ghép 1:10 | LR_AA_in | 0,1453 |
| P@10 với âm ghép 1:100 | Structural LR | 0,0835 |

AP gộp điểm của các cặp trên tập đánh giá. P@10 xem mười gợi ý đầu cho từng tài khoản nguồn. Hai phép thử dùng tập ứng viên khác nhau. Mức chênh AP giữa SVD Fusion RF và biến thể bỏ văn bản chỉ là 0,0002.

[Kết quả từng seed](A2_ChoNhom/results_reference/results/) · [Thí nghiệm mở rộng](A2_ChoNhom/results_final/) · [Nhật ký](A2_ChoNhom/logs/)

Từ thư mục `A2_ChoNhom`, chạy `python code/main.py` để kiểm tra kết quả và xem demo ngoại tuyến với điểm có sẵn. Đọc [hướng dẫn](A2_ChoNhom/README.md) để mở dự đoán theo cặp và kiểm tra từng seed. Huấn luyện lại cần dữ liệu gốc.

## Tài liệu lưu trữ

[A2_Nop](A2_Nop/README.md) giữ bản nộp giữa kỳ 2. [Đối chiếu hai bản giữa kỳ](package_validation.json) là kết quả kiểm tra tại thời điểm đóng gói giữa kỳ. [SHA256SUMS.txt](SHA256SUMS.txt) liệt kê mã kiểm tra các tệp hiện tại trong kho.
