#!/bin/sh
# Copy Block Party into a GamePilot source tree: for_gamepilot/sync.sh /path/to/gamepilot-repo
set -e
cd "$(dirname "$0")/.."; D="$1/gamepilot/games/block_party"
[ -d "$1/gamepilot/games/brick_breaker" ] || { echo "usage: sync.sh <GamePilot source folder>"; exit 1; }
rm -rf "$D/blockparty"; mkdir -p "$D/blockparty" "$D/engine" "$D/data/strategies"
cp for_gamepilot/__init__.py for_gamepilot/profile.json "$D/"
for m in __init__ paths rules shapes native strategies bench train vision drag device bot recorder analyze learner gamepilot_plugin; do
  cp "blockparty/$m.py" "$D/blockparty/"; done
cp engine/bp.cpp "$D/engine/"; cp data/digits.npz data/champion.json data/piece_observations.json data/scoring_evidence.json data/learned_sources.json "$D/data/"
cp data/strategies/* "$D/data/strategies/"
cp for_gamepilot/test_block_party.py "$1/tests/"
