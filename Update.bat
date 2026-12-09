@echo off
title Latih Ulang Model - Klasifikasi Daun
cd /d "%~dp0"

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python tidak ditemukan di komputer ini!
    pause
    exit /b
)

echo ===================================================
echo   Melatih Ulang Model dengan Dataset Terbaru...
echo ===================================================
python latih.py

echo.
if %errorlevel% equ 0 (
    echo [SUKSES] Model berhasil diperbarui!
) else (
    echo [ERROR] Proses pelatihan gagal. Periksa pesan error di atas.
)
pause