# Block Party bot

Solver-first bot for private, authorised practice of an 8x8 block puzzle through iPhone Mirroring.

    ./install.sh          # macOS or Linux: virtualenv, compile solver, run all tests
    ./bp                  # control panel
    ./bp panel --sim      # the same on a simulated phone

| Command | Purpose |
|---|---|
| `./bp doctor` | permissions, window, capture speed, recognition (writes `runs/doctor.png`) |
| `./bp calibrate --moves 100` | real placements; reports measured drag accuracy |
| `./bp play` (`--observe`, `--sim`) | one game; `--observe` only gives advice |
| `./bp coach` | watch you play and learn from it |
| `./bp replay FILE.mov` (`--annotate out.mp4`, `--learn`) | reconstruct the moves in a video |
| `./bp analyze` | learn scoring and piece statistics from recorded sessions |
| `./bp train --minutes 15` | offline self-play, then a champion challenge |
| `./bp bench --games 1000` | all strategies on held-out games |
| `./bp versions` (`--rollback`) | strategy history |
| `./bp export` | Claude Review ZIP |

**Emergency stop:** Esc, pointer into the top-left screen corner, or the panel's red button.


## Play it from GamePilot

```sh
./add_to_gamepilot.sh
```

Run once (and again after an update that changes the profile). It adds Block Party to `~/GamePilotData`, where every
GamePilot version finds it, then finds GamePilot on this Mac and starts it (`--no-open` skips that). Pick **Block Party** in the game list, open a
game in iPhone Mirroring, press **Calibrate**, then **Start**. GamePilot provides capture, recording, emergency stop and the safety
guard that checks every mouse event; `blockparty/gamepilot_plugin.py` provides the vision and the moves. It needs the
GamePilot from the `brickbreaker` project (the version with drag support).

Tests against the real GamePilot engine: `GAMEPILOT_SRC=/path/to/brickbreaker python -m pytest tests/test_gamepilot.py`
(using GamePilot's Python environment). They use the practice simulator, not a phone.

## First run on the Mac

1. `./install.sh`, open iPhone Mirroring, start a game, `./bp doctor`. Grant Screen Recording and
   Accessibility to your terminal when asked, then restart the terminal.
2. `./bp play --observe`: check that the advice and recognised board are right.
3. `./bp calibrate`, then `./bp calibrate --moves 100` across games before trusting it unattended.

## Status

`docs/MECHANICS.md` lists what is known about the game; `docs/RESULTS.md` has the measurements.
Offline results are **simulated games under an assumed line bonus**. The macOS layer (`blockparty/mac.py`)
was written without access to a Mac and is untested on real hardware.

## How it works

* `engine/bp.cpp`: 64-bit bitboards; exhaustive search over every order and placement of the tray with
  transposition tables; evaluation by linear features or a learned value network; look-ahead over
  sampled future trays; simulator; self-play learning. `blockparty/rules.py` is an independent Python
  version that the tests compare it with, and that re-checks every live move.
* `blockparty/vision.py`: OpenCV recognition relative to the detected board. A reading is used only if
  every cell is settled, grey pieces agree with the rules, and three frames in a row are identical.
* `blockparty/drag.py`: the offset between pointer and piece is measured during the drag. The piece is
  released only when it hovers within 0.22 cells of the target, otherwise it is returned to the tray.
* `blockparty/bot.py`: one placement at a time, verified against the prediction, then replanned.
* `data/strategies`, `data/champion.json`: every version with its training setup and statistics. A
  challenger is promoted only if the 95% interval of its paired gain on fresh games is above zero.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `window not found` | open iPhone Mirroring, keep it on the current Space |
| capture is black or fails | Screen Recording permission, then restart the terminal |
| pointer does not move or drag | Accessibility permission, then restart the terminal |
| `another window covers the phone` | uncover the mirrored window |
| `perception unreliable` | see `runs/<session>/frames`; send `./bp export` for review |
| `solver` compile error | `xcode-select --install`, then `./install.sh` |
| new strategy plays worse | `./bp versions --rollback` |
