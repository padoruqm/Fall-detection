# Đưa bản demo lên Hugging Face Spaces (ZeroGPU)

Thư mục `hf_space/` là bản sẵn để đăng: giao diện Gradio (`hf_space/app.py`) + mô hình, trọng số, bảng kết quả.
Bản Streamlit (`app.py` ở ngoài) vẫn dùng để chạy trên máy như cũ.

## Điều kiện
Tài khoản miễn phí phải đã xác minh email và tạo được hơn 30 ngày (hoặc có gói PRO).
https://huggingface.co/docs/hub/en/spaces-zerogpu

## Các bước (chạy trên máy của bạn)
1. Vào https://huggingface.co/new-space : đặt tên (vd. `fall-detection-nhom05`), SDK **Gradio**,
   phần cứng **ZeroGPU**, chọn Public.
2. Tạo access token quyền **Write**: https://huggingface.co/settings/tokens
3. Trong Terminal, đứng ở thư mục `web`:

       source .venv/bin/activate
       pip install -U huggingface_hub
       hf auth login            # dán token vào đây, không gửi token cho ai
       hf upload TEN_TAI_KHOAN/fall-detection-nhom05 hf_space . --repo-type=space

4. Mở trang Space, chờ build xong (xem tab Logs nếu lỗi).

## Lưu ý
- Space public thì ai cũng xem và tải được code **và trọng số**. Hỏi nhóm trước khi đăng.
- Hạn mức GPU tính theo người xem mỗi ngày: chưa đăng nhập 2 phút, đăng nhập tài khoản miễn phí 5 phút.
- Video tối đa 100 MB, chỉ phân tích 60 giây đầu.
- Mới thử trên CPU; chưa thử trên ZeroGPU thật. Hãy chạy thử ít nhất một ngày trước buổi demo.
- Nếu sửa `fall_detect/`, `config.yaml` hoặc trọng số, chép lại vào `hf_space/` rồi upload lại.
