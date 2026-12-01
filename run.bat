@echo off
setlocal
cd /d "%~dp0" || exit /b 1

set "UV_UNMANAGED_INSTALL=%~dp0.runtime"
set "UV_PYTHON_INSTALL_DIR=%~dp0.runtime\python"
set "UV_CACHE_DIR=%~dp0.runtime\cache"
set "UV_EXE=uv"
uv --version >nul 2>&1
if not errorlevel 1 goto environment
set "UV_EXE=%~dp0.runtime\uv.exe"
if exist "%UV_EXE%" goto environment

echo Downloading the missing setup tool. Internet access is required.
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-RestMethod 'https://astral.sh/uv/install.ps1' | Invoke-Expression"
if errorlevel 1 goto failed
if not exist "%UV_EXE%" goto failed

:environment
set "APP_PYTHON=%~dp0.venv\Scripts\python.exe"
"%APP_PYTHON%" -c "import sys; assert (3, 11) <= sys.version_info[:2] < (3, 13)" >nul 2>&1
if not errorlevel 1 goto dependencies

set "APP_PYTHON=%~dp0.runtime\venv\Scripts\python.exe"
"%APP_PYTHON%" -c "import sys; assert (3, 11) <= sys.version_info[:2] < (3, 13)" >nul 2>&1
if not errorlevel 1 goto dependencies
echo Preparing a Python environment. Existing compatible Python will be reused.
"%UV_EXE%" venv --python ">=3.11,<3.13" ".runtime\venv"
if errorlevel 1 goto failed

:dependencies
echo Checking requirements.txt and installing only missing or incompatible packages...
"%UV_EXE%" pip install --python "%APP_PYTHON%" -r requirements.txt
if errorlevel 1 (
    echo Package sync failed ^(possibly offline^). Checking if required packages are already installed...
    "%APP_PYTHON%" -c "import streamlit, pandas, numpy, scipy, sklearn, matplotlib, plotly, yfinance, openai, httpx" >nul 2>&1
    if errorlevel 1 goto failed
    echo Existing packages are available; continuing offline.
)

if not exist "%~dp0data\train_prices_2020_2024.json" (
    echo [Note] Locked dataset data\train_prices_2020_2024.json not found. Run "%APP_PYTHON%" download_data.py if needed.
)

echo Opening the dashboard. Keep this window open. Press Ctrl+C to stop.
"%APP_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Startup failed. Check the error above.
pause
exit /b 1
