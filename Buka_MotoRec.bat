@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MotoRec - IndoBERT + Hybrid CBF

set "VENV_PY=.venv\Scripts\python.exe"
set "VENV_PIP=.venv\Scripts\pip.exe"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "NUMEXPR_NUM_THREADS=1"
set "TOKENIZERS_PARALLELISM=false"

rem Cek apakah .venv sudah ada dan benar-benar bisa dijalankan di laptop ini
if not exist "%VENV_PY%" goto :SETUP_VENV

"%VENV_PY%" --version >nul 2>&1
if errorlevel 1 (
    echo [WARN] Folder .venv berasal dari laptop lain atau tidak cocok dengan Python di laptop ini.
    echo [INFO] Menghapus .venv lama dan membuat ulang otomatis...
    rmdir /s /q ".venv" >nul 2>&1
    goto :SETUP_VENV
)

"%VENV_PY%" -c "import importlib.util as u; assert all(u.find_spec(m) for m in ('fastapi','uvicorn','sklearn','transformers','torch'))" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Dependensi di .venv belum lengkap. Melanjutkan instalasi...
    goto :INSTALL_DEPS
)

goto :RUN_APP

:SETUP_VENV
set "SYS_PY="
python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"

if not defined SYS_PY (
    py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if not errorlevel 1 set "SYS_PY=py -3"
)

if not defined SYS_PY (
    echo.
    echo [ERROR] Python 3.10+ belum ditemukan di laptop ini.
    echo         Silakan unduh Python di: https://www.python.org/downloads/
    echo         PENTING: Saat instalasi, centang "Add python.exe to PATH".
    echo         Setelah selesai instal Python, klik dua kali Buka_MotoRec.bat lagi.
    echo.
    pause
    exit /b 1
)

echo [INFO] Membuat virtual environment (.venv) menggunakan %SYS_PY%...
%SYS_PY% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Gagal membuat .venv. Pastikan Python terpasang dengan benar.
    pause
    exit /b 1
)

:INSTALL_DEPS
echo [INFO] Menginstal dependensi MotoRec (hanya sekali saat pertama kali dibuka)...
"%VENV_PIP%" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Instalasi requirements.txt gagal. Pastikan laptop terhubung ke internet.
    pause
    exit /b 1
)

echo [INFO] Menginstal PyTorch CPU...
"%VENV_PIP%" install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [WARN] Mencoba instalasi PyTorch dari sumber standar...
    "%VENV_PIP%" install torch
    if errorlevel 1 (
        echo [ERROR] Instalasi PyTorch gagal. Pastikan koneksi internet stabil.
        pause
        exit /b 1
    )
)

:RUN_APP
echo [INFO] Menjalankan MotoRec...
"%VENV_PY%" run.py %*
if errorlevel 1 (
    echo [ERROR] Server berhenti dengan kode error %errorlevel%.
    pause
)
endlocal
