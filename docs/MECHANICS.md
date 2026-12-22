# Observed mechanics

Source: `ScreenRecording_12-22-2026_07-47-51` (28 s, 1690 frames, one game, 14 placements), every frame
machine-read and the state sequence checked by hand. The four tutorial screenshots are illustrations:
two of them show 10-column boards, so they are **not** used for dimensions or scoring.

## Confirmed by the recording

| Mechanic | Evidence |
|---|---|
| Board is 8x8 | grid lines, 14 placements |
| Three pieces per tray; a new tray appears only after all three are used | 4 refills |
| +1 point per cell placed | 14 of 14 placements, 38 cells = final score 38 |
| Score counts up over several frames after a drop | e.g. frames 1531-1549: 36, 37, 38 |
| Piece snaps to the nearest cell | released up to 0.46 cell off and still landed on target |
| Coloured outline previews the landing cells | visible whenever the hover position is legal |
| Illegal drop returns the piece to the tray, no score change | frames 1407-1433 |
| Grey piece = cannot be placed on the current board | grey exactly when no placement exists, all settled frames |
| Game over when no remaining piece fits, clock still at 4:31 | final frames |
| Clock runs down one second per second | 4:57 to 4:31 |
| Trays are not guaranteed to fit | the last tray contained an unplaceable 5-cell L |

## NOT confirmed

| Question | Status in the code |
|---|---|
| **Points for clearing lines** | **No line is cleared anywhere in the recording.** Assumed 10, 30, 60, 100... for 1, 2, 3, 4 lines |
| Streak / combo rules | Unknown, not modelled. The tutorial shows "x2" and says multi-line clears give extra points |
| That full rows and columns clear together | From the tutorial text and picture only |
| Clear animation and its duration | Never seen. The bot waits for a settled board, whatever the animation is |
| Clock starts at 5:00; what happens at 0:00 | First visible value is 4:57 |
| Full list of shapes | 10 seen in play; the other 27 in the simulator are a prior |
| Piece probabilities | 15 pieces seen: far too few. The simulator randomises them per game |
| Whether piece choice depends on the board | Not testable with 5 trays |
| Whether pieces can be rotated | Never seen; never assumed |

## First live game (2026-12-22, iPhone Mirroring, 2 minutes)

| Finding | Evidence |
|---|---|
| Clearing n lines at once pays 10 x n x n | 1 line: +10; 3 lines: "COMBO x3 +90". One observation each; other sizes extrapolated |
| The held piece follows the cursor 1:1, bottom edge 1.17 cells above it, centre 0.1 cell right | all drags that could be measured, within 0.06 cell |
| Lines a drop would clear light up in the piece's colour while hovering | seen for the 3-line clear |
| XX/X. is drawn half a cell off-centre, XXX/X../X.. a full cell, in the tray | 2 and 1 observations |
| New tray readable about 0.4 s after a drop; combo animation covers the board for up to 1.4 s | frame timing |

## Closing the gaps

GamePilot does this by itself after each game (`blockparty/learner.py`). By hand: `./bp replay game.mov --learn`, `./bp analyze`,
`./bp train`. A bonus counts as confirmed after three observations that agree (at least 80% of all). Until then the bot waits
for the score to stop counting after a clear, so that it can read the bonus exactly.
