#!/bin/sh
# Start a virtual display for FashionCraft's window, then run the command
# (by default, stay up so runs can be started with docker exec).
set -e
mkdir -p "$XDG_RUNTIME_DIR" && chmod 700 "$XDG_RUNTIME_DIR"
# Its startup warnings (keyboard maps, /tmp/.X11-unix as non-root) are harmless: keep them in a log
Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
sleep 2
exec "$@"
