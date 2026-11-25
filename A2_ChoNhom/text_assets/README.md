# Tài sản SBERT đóng băng cần bổ sung

Giữ đúng cấu trúc của năm file đã dùng trong đồ án:

```text
text_assets/results/seed42/
  split_manifest.json
  prepared/nodes.csv
  prepared/users_text.csv
  models/embedding_metadata.json
  models/text_embeddings.npy
```

Đây là vector văn bản cùng mapping/hash/metadata để kiểm tra thứ tự tài khoản và tài liệu. Code học lại graph embedding/GNN trên context mới; không dùng cạnh chia cũ làm context.

Các file này chưa được đăng kèm trong kho GitHub. Đối chiếu [INPUT_MANIFEST.json](../INPUT_MANIFEST.json), rồi chạy theo [README](../README.md). Không tạo file giả hoặc đổi hash để vượt kiểm tra.
