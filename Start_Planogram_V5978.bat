@echo off
cd /d "%~dp0"
python -m streamlit run Planogram_V5978_AutoSync.py
if errorlevel 1 (
  echo.
  echo Could not start Planogram V5.9.78. Check Python, Streamlit and the files in this folder.
  pause
)
