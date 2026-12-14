@echo off
setlocal
cd /d "%~dp0"
if not exist model\xlmr_config.json (
  echo ERROR: model\xlmr_config.json not found.
  echo Copy the model folder from your extracted KenarAge_Streamlit_xlmr package.
  pause
  exit /b 1
)
if not exist .venv (
  py -3.11 -m venv .venv
  if errorlevel 1 py -3.12 -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo ERROR: Python 3.11 or 3.12 is required.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Read the error above.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
pause
