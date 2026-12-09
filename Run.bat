@echo off
title Klasifikasi Daun Pohon Buah - Kelompok 3
cd /d "%~dp0"

:: Cek apakah Python terinstall
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python tidak ditemukan di komputer ini!
    echo Silakan install Python terlebih dahulu dan centang "Add Python to PATH".
    pause
    exit /b
)

:: Cek apakah library utama sudah terinstall, jika belum otomatis install
python -c "import cv2, sklearn, skimage, joblib" >nul 2>&1
if %errorlevel% neq 0 (
    echo ===================================================
    echo   Menginstall library yang dibutuhkan pertama kali...
    echo ===================================================
    pip install -r requirements.txt
    echo.
)

:: Cek apakah file model sudah ada, jika belum otomatis latih dulu
if not exist "model\model_daun.joblib" (
    echo [INFO] File model belum ditemukan, memulai pelatihan awal...
    python latih.py
    echo.
)

echo ===================================================
echo   Menjalankan Aplikasi Klasifikasi Daun...
echo ===================================================
python aplikasi_gui.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Terjadi kesalahan saat menjalankan aplikasi.
    pause
)