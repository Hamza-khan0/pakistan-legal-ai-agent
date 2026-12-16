@echo off
cd /d "%~dp0"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
start "Daftar host" ".venv\Scripts\pythonw.exe" -m legal_ai.pilot_host
