# Phát hiện té ngã trong video giám sát – Nhóm 05

Ứng dụng web demo cho đề tài MAT3563: tải video lên, chọn phương pháp, xem cảnh báo té ngã, video đã vẽ khung bao và biểu đồ theo thời gian.

- **M1 – YOLO11 + luật thời gian:** phát hiện từng người kèm trạng thái `fallen` / `not_fallen`; cảnh báo khi có người `fallen` liên tục ≥ τ giây.
- **M2 – CNN + LSTM:** MobileNetV4-Conv-Small + LSTM phân loại clip 16 khung (3,2 s) bằng cửa sổ trượt trên video; chọn được bản E1 hoặc E2.

Thẻ **Kết quả thực nghiệm** hiện bảng và biểu đồ so sánh trên tập test (đọc từ `results/`).

## Chạy ứng dụng

**Cách nhanh (không cần gõ lệnh):**
- macOS: nhấp đúp `run_mac.command`
- Windows: nhấp đúp `run_windows.bat`

Lần đầu sẽ tự cài thư viện (cần Python 3.10+). Trình duyệt tự mở tại `http://localhost:8501`.

**Cách thủ công:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Chuẩn bị
1. Đặt trọng số vào `weights/` (xem `weights/README.md`).
2. Kiểm tra `config.yaml`: tên lớp YOLO và các ngưỡng (mặc định là ngưỡng chọn trên tập val).
3. (Tuỳ chọn) đặt vài video `.mp4` vào `samples/` để người dùng thử ngay.

Ứng dụng tự dùng GPU nếu có (`cuda` cho NVIDIA, `mps` cho Mac chip Apple), không có thì chạy CPU.

## Cấu trúc
```
app.py                 giao diện Streamlit
config.yaml            đường dẫn trọng số, ngưỡng, kiến trúc
fall_detect/
  video.py             đọc video, lấy mẫu, letterbox, ghi mp4 H.264
  models.py            nạp và chạy YOLO11, CNN+LSTM
  events.py            luật thời gian, gộp sự kiện
  render.py            vẽ kết quả lên video
results/               bảng kết quả test xuất từ hai notebook
weights/               trọng số (không đưa lên GitHub)
samples/               video mẫu
```
# demo-advance-cv
