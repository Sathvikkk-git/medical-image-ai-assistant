@echo off
REM Windows shortcut: starts the web app using the virtual environment in this folder.
REM First-time setup:  py -3.12 -m venv .venv  and  .venv\Scripts\pip install -r requirements.txt
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. See README.md - Quick start.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
