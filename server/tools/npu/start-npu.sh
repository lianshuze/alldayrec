#!/bin/sh
# The voiceprint service without systemd (a first run, or when the unit is not installed): it is a long-running
# foreground process, so start it in its own session and keep the log next to it. With the unit installed, use
#   systemctl enable --now alldayrec-npu
# instead: Restart=always is what keeps it up across crashes and reboots.
set -eu
cd "$(dirname "$0")"
pkill -f "npu_embed_server.py" 2>/dev/null || true
sleep 1
setsid nohup ./venv/bin/python npu_embed_server.py >> npu_embed.log 2>&1 < /dev/null &
sleep 6
curl -fsS "http://127.0.0.1:${NPU_EMBED_PORT:-8799}/health"
echo
