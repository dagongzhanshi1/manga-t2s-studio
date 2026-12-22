@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PORT=8765

if not exist ".venv\Scripts\uvicorn.exe" (
  echo ==============================================
  echo   首次运行：正在创建本地 Python 环境并安装依赖...
  echo ==============================================
  where python >nul 2>nul
  if errorlevel 1 (
    echo [错误] 未检测到 Python，请先前往 https://www.python.org/downloads/ 安装 Python 3.10+（安装时请勾选 Add Python to PATH）
    pause
    exit /b 1
  )
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\pip.exe install -r requirements.txt
)

echo [启动] 漫画繁转简工作台：http://127.0.0.1:%PORT%
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%PORT%"
.venv\Scripts\uvicorn.exe server:app --host 127.0.0.1 --port %PORT%
pause
