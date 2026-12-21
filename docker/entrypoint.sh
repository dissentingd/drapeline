#!/bin/sh
# Start a virtual display for FashionCraft's window, then run the command
# (by default, stay up so runs can be started with docker exec).
set -e
mkdir -p "$XDG_RUNTIME_DIR" && chmod 700 "$XDG_RUNTIME_DIR"
Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp &
sleep 2
exec "$@"
