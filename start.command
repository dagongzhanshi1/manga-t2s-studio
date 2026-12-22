#!/bin/zsh
cd "$(dirname "$0")"
PORT=8765
# Open browser shortly after server starts
(sleep 1.5 && open "http://127.0.0.1:${PORT}") &
exec .venv/bin/uvicorn server:app --host 127.0.0.1 --port ${PORT}
