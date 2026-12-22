#!/bin/zsh
set -e
cd "$(dirname "$0")"
PORT=8765

if [ ! -x ".venv/bin/uvicorn" ]; then
  echo "=============================================="
  echo "  首次运行：正在创建本地 Python 环境并安装依赖..."
  echo "=============================================="
  if ! command -v python3 >/dev/null 2>&1; then
    echo "❌ 未检测到 Python 3，请先前往 https://www.python.org/downloads/ 安装 Python 3.10+"
    read -k 1 "?按任意键退出..."
    exit 1
  fi
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "✅ 启动漫画繁转简工作台：http://127.0.0.1:${PORT}"
(sleep 1.5 && open "http://127.0.0.1:${PORT}") &
exec .venv/bin/uvicorn server:app --host 127.0.0.1 --port ${PORT}
