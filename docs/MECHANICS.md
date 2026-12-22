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

## Closing the gaps

Record a few games that clear one, two and three lines (or use `./bp coach` while you play), then

    ./bp replay game.mov --learn     # or: ./bp analyze   for the bot's own sessions
    ./bp train

A bonus is marked confirmed only after three observations that all agree. Disagreement for the same
number of lines is evidence of a streak rule and is printed as such.
