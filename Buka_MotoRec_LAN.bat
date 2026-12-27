@echo off
cd /d "%~dp0"
echo [INFO] Menyalakan MotoRec dalam Mode Wi-Fi LAN (bisa dibuka dari HP responden UAT)...
call "%~dp0Buka_MotoRec.bat" --lan %*
