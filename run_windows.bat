@echo off
REM Nhap dup de chay ung dung tren Windows
cd /d "%~dp0"
if not exist .venv python -m venv .venv
REM Cai (hoac cai bo sung) thu vien khi requirements.txt thay doi
fc /b requirements.txt .venv\requirements.installed >nul 2>&1
if errorlevel 1 (
  echo Dang cai thu vien, lan dau mat vai phut...
  .venv\Scripts\python -m pip install -q -r requirements.txt && copy /y requirements.txt .venv\requirements.installed >nul
)
.venv\Scripts\python -m streamlit run app.py
