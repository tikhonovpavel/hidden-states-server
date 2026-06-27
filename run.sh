#!/usr/bin/env bash
# Launch the resident server in a tmux session named 'hss'. The 72B load is slow
# (~40 min cold); keep it running and reuse across requests/projects.
#   ./run.sh            # start in tmux
#   tmux attach -t hss  # watch load progress
#   curl localhost:8077/health
set -e
cd "$(dirname "$0")"
# optional local, gitignored overrides (e.g. HSS_HF_CACHE for non-default weights)
[ -f .env ] && { set -a; . ./.env; set +a; }
SESS=${HSS_TMUX:-hss}
PORT=${HSS_PORT:-8077}
tmux has-session -t "$SESS" 2>/dev/null && { echo "session '$SESS' already running"; exit 0; }
tmux new-session -d -s "$SESS" \
  "python3 -m uvicorn hidden_states_server.server:app --host 127.0.0.1 --port $PORT"
echo "started tmux '$SESS' on :$PORT  (model loading ~40min; check: curl localhost:$PORT/health)"
