@echo off
rem Double click to start the app
cd /d "%~dp0"
".venv\Scripts\streamlit.exe" run app/main.py
pause
