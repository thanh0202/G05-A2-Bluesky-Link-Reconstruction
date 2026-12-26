# Bằng chứng chạy thử bản tích hợp

Thư mục run_check chứa nhật ký của gói có main.py. Bộ kiểm thử hiện có 58 trường hợp, gồm hai kiểm thử mới cho đường đi từ thu thập tới làm sạch trên dữ liệu giả và tính cosine theo lô. Lệnh quick đối chiếu dữ liệu và chạy demo từ điểm đã lưu.

Đã chạy ba seed cho kiểm tra thời gian, Directed SVD, danh sách ngắn, GAE, XGBoost và Top-K. Thử nghiệm Top-K ban đầu hết bộ nhớ ở seed 42. Bản này lưu cột điểm vào vùng nhớ riêng, giới hạn tính cosine theo lô 1.024 cặp và giải phóng các dyad dành riêng sau khi tạo âm huấn luyện. Bản chạy lại hoàn tất cả ba seed.

Tệp run_check/comparison.csv so sánh 31 CSV mới chạy với các tệp đóng gói. Sai lệch tuyệt đối lớn nhất khoảng 0,000001012 ở AP validation khi dò cấu hình SVD. Các bảng tổng hợp phân loại và xếp hạng khớp. Phần âm khó kiểm tra lại từ từng truy vấn đã lưu. Chưa huấn luyện lại toàn bộ tám bước tham chiếu hoặc tạo lại các encoder cho âm khó trong lượt chạy thử này.

## Lịch sử kiểm tra trước khi gom thư mục


Các log 01–08 thuộc lần chạy giữa kỳ 2. unit_tests.log ghi 56 kiểm thử của bộ gốc. demo_final.log minh họa hai mô hình trên tập test phân loại.

replay_ck123.log ghi lần chạy kiểm toán timestamp, Directed SVD và danh sách ngắn. Với số luồng mặc định, AP của SVD Fusion RF trên âm ghép là 0,6320. Để đồng nhất với CK4 và CK5, mã cuối khóa cố định 2 luồng BLAS. replay_svd_2threads.log ghi lần chạy lại SVD sau thay đổi. replay_ck4.log ghi lần chạy lại GAE, XGBoost và xếp hạng.

reproduction.csv đối chiếu 31 CSV theo hàng và cột. CK2 dùng lần chạy 2 luồng. CK3 và CK4 dùng kết quả mới chạy. Bảng tổng hợp trùng khớp. Sai số nhỏ nhất ở giới hạn tính toán số thực có thể khác theo máy. Sai lệch lớn nhất của các tệp trong lần kiểm tra này dưới 0,00000005.

check_final.log ghi kiểm tra nhãn, dyad, mã băm và thống kê. Với CK5, nhóm dùng điểm theo nguồn đã lưu để tính lại các chỉ số và phân nhóm. Các log huấn luyện và ghép âm CK5 gốc nằm trong results_final/hard_ranking. Lần kiểm tra này không huấn luyện lại toàn bộ giữa kỳ và CK5.
