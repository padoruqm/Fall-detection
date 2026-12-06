# Trọng số mô hình

| File trong `weights/` | Mô hình | Chép từ |
|---|---|---|
| `yolo_best.pt` | M1 – YOLO11s | `M1_ YOLO11/output/runs/yolo11s_fall/weights/best.pt` |
| `cnn_lstm_E1.pth` | M2 – E1 (CNN đóng băng) | `M2_ CNN +LSTM/output/no_pca/E1_frozen/best_checkpoint.pth` |
| `cnn_lstm_E2.pth` | M2 – E2 (CNN tinh chỉnh) | `M2_ CNN +LSTM/output/no_pca/E2_finetune/best_checkpoint.pth` |

Lưu ý: `output/yolo11s.pt` là trọng số COCO gốc, **không phải** mô hình phát hiện té ngã.

File trọng số không được đưa lên GitHub. Máy khác muốn chạy cần chép riêng 3 file này vào đây.
Thiếu file nào thì ứng dụng tự ẩn phương pháp / phiên bản tương ứng.
