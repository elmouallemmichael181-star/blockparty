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
[ "$(uname)" = Darwin ] || exit 0
if curl -s -o /dev/null -m 2 http://127.0.0.1:8765/; then
  echo "GamePilot (or another bot panel) is already running. Close its Terminal window, then run this again."; exit 0
fi
L="$HOME/Desktop/GamePilot.command"
if [ -f "$L" ]; then echo "Opening GamePilot..."; open "$L"
else echo "Now start GamePilot the way you usually do (double-click GamePilot.command)."; fi
