#!/bin/bash
# Nhấp đúp để chạy ứng dụng trên macOS
cd "$(dirname "$0")" || exit 1
if [ ! -d .venv ]; then
  PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
  "$PY" -m venv .venv || exit 1
fi
# Cài (hoặc cài bổ sung) thư viện khi requirements.txt thay đổi
if ! cmp -s requirements.txt .venv/requirements.installed; then
  echo "Đang cài thư viện (lần đầu mất vài phút)..."
  ./.venv/bin/python -m pip install -q -r requirements.txt && cp requirements.txt .venv/requirements.installed || exit 1
fi
# Lưu toàn bộ thông báo vào run.log để tìm lỗi khi ứng dụng dừng
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
./.venv/bin/python -m streamlit run app.py 2>&1 | tee run.log
echo "Streamlit đã dừng (mã ${PIPESTATUS[0]})." | tee -a run.log
