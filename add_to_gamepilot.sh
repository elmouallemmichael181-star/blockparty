#!/bin/sh
# Adds Block Party to GamePilot (all versions share ~/GamePilotData), then opens GamePilot.
set -e
cd "$(dirname "$0")"; HERE="$(pwd)"
[ -x .venv/bin/python ] || ./install.sh
.venv/bin/python -c "from blockparty import native"        # compiles the solver if it changed
D="${GAMEPILOT_DATA:-$HOME/GamePilotData}"
mkdir -p "$D/plugins/block_party" "$D/games/block_party"
cat > "$D/plugins/block_party/__init__.py" <<PY
# Written by $HERE/add_to_gamepilot.sh. The game code stays in that folder; "git pull" there updates it.
import sys
if "$HERE" not in sys.path:
    sys.path.append("$HERE")
from blockparty.gamepilot_plugin import Plugin
PY
cp gamepilot_profile/profile.json "$D/games/block_party/profile.json"
echo "Block Party added to GamePilot."
[ "${1:-}" = --no-open ] && exit 0
URL=http://127.0.0.1:8765/
if curl -s -o /dev/null -m 2 "$URL"; then
  echo "Something is already running at $URL (GamePilot, or this bot's own panel)."
  echo "Press Control-C in its Terminal window (or close that window), then run this again."
  exit 1
fi
# newest GamePilot that can drag (it has brick_breaker); unpack a downloaded ZIP if there is no folder yet
look() {
  find "$HOME" -maxdepth 5 \( -path "$HOME/Library" -o -path "$HOME/.Trash" -o -name .venv -o -name node_modules \) -prune \
    -o -type f -name GamePilot.command -print 2>/dev/null | while IFS= read -r f; do
    d="$(dirname "$f")"; [ -d "$d/gamepilot/games/brick_breaker" ] && printf '%s\n' "$d"
  done | while IFS= read -r d; do
    printf '%s\t%s\n' "$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$d/gamepilot/__init__.py")" "$d"
  done | sort -t. -k1,1n -k2,2n -k3,3n | tail -1 | cut -f2-
}
echo "Looking for GamePilot..."
G="$(look)"
if [ -z "$G" ]; then
  Z="$(ls -t "$HOME"/Downloads/GamePilotAI-*.zip 2>/dev/null | head -1 || true)"
  if [ -n "$Z" ]; then echo "Unpacking $Z"; unzip -nq "$Z" -d "$HOME/Downloads"; G="$(look)"; fi
fi
if [ -z "$G" ]; then
  echo "Could not find a GamePilot folder with Brick Breaker in it on this Mac."; exit 1
fi
echo "Starting GamePilot from $G"
echo "It opens in your browser at $URL - keep this window open while you play."
cd "$G" && exec bash GamePilot.command
