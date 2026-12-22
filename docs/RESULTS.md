> The tables below predate the first live game and use the earlier assumed bonus. The live scoring is 10 x n x n
> (docs/MECHANICS.md). Latest champion comparison under it: `data/champion.json`, last history entry.

# Measured results

**All scores are simulated**, with an assumed line bonus (10, 30, 60, 100... for 1, 2, 3, 4 lines) and
piece mixes randomised per game. They rank strategies; they do not predict real scores.
A game ends when the board locks or after 200 placements, the assumed limit for the clock.

## 1,000 held-out games, identical for every strategy

| strategy | mean | median | p10 | high | pieces | lines | multi_clears | board_locked_rate | decision_ms_mean | decision_ms_max |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 59 | 49 | 32 | 256 | 12 | 1.15 | 0.10 | 1.00 | 0.00 | 0.11 |
| first-fit | 130 | 116 | 57 | 463 | 20 | 4.79 | 0.44 | 1.00 | 0.00 | 0.05 |
| greedy-lines | 274 | 233 | 115 | 1061 | 36 | 13 | 0.50 | 1.00 | 0.00 | 0.04 |
| basic-heuristic | 560 | 409 | 150 | 1876 | 67 | 28 | 1.73 | 0.93 | 0.04 | 4.15 |
| greedy-tray | 619 | 483 | 196 | 2015 | 69 | 30 | 4.89 | 0.96 | 0.43 | 22 |
| survival-first | 1512 | 1782 | 492 | 2506 | 153 | 74 | 15 | 0.40 | 3.40 | 100 |
| combo-focused | 1425 | 1722 | 414 | 2456 | 145 | 69 | 15 | 0.47 | 2.74 | 71 |
| balanced | 1458 | 1768 | 410 | 2808 | 148 | 71 | 15 | 0.43 | 2.77 | 74 |
| balanced-cem | 1624 | 1884 | 570 | 2753 | 158 | 76 | 19 | 0.37 | 2.50 | 83 |
| value-net | 2027 | 2104 | 1386 | 3071 | 182 | 91 | 22 | 0.19 | 1.03 | 31 |
| value-net-timeaware | 1980 | 2061 | 1294 | 2971 | 182 | 92 | 22 | 0.20 | 1.36 | 36 |
| value-lookahead | 2134 | 2180 | 1655 | 3134 | 185 | 94 | 26 | 0.17 | 26 | 131 |

Decision times are for a whole tray on a 4-core Linux container, not on a Mac.

Champion `value-lookahead` against each of the others, same games:
mean gain +510 (95% interval 467 to 554) over the best tuned heuristic, winning 93% of games;
+154 (118 to 191) over the same network without look-ahead; +1,574 over the basic heuristic.

**What did not help:** time-aware scaling alone scored 1980 against 2027 for the plain network trained
last. Those two use the same weights, so scaling by remaining time gave no benefit here. The champion
still has it switched on; look-ahead without it has not been tested.

## Other piece mixes (300 games, no look-ahead)

| mix | strategy | mean | median | board locked |
|---|---|---|---|---|
| belief | basic-heuristic | 601 | 484 | 97% |
| belief | balanced | 1795 | 1956 | 18% |
| belief | balanced-cem | 1937 | 2025 | 10% |
| belief | value-net | 2132 | 2128 | 0% |
| uniform | basic-heuristic | 487 | 392 | 99% |
| uniform | balanced | 1855 | 2074 | 26% |
| uniform | balanced-cem | 1963 | 2142 | 18% |
| uniform | value-net | 2146 | 2168 | 3% |
| large | basic-heuristic | 271 | 237 | 100% |
| large | balanced | 713 | 598 | 100% |
| large | balanced-cem | 896 | 749 | 99% |
| large | value-net | 1874 | 2008 | 69% |

`belief` = seen in the recording plus a prior; `large` = mostly big pieces. With mostly big pieces the
board still locks in most games.

## If the line bonus is different (300 games, no retraining)

| bonus rule | strategy | mean | median | board locked |
|---|---|---|---|---|
| triangular | greedy-lines | 256 | 228 | 100% |
| triangular | basic-heuristic | 485 | 360 | 99% |
| triangular | balanced | 1275 | 1184 | 64% |
| triangular | balanced-cem | 1470 | 1718 | 56% |
| triangular | value-net | 1968 | 2159 | 30% |
| flat | greedy-lines | 249 | 220 | 100% |
| flat | basic-heuristic | 465 | 350 | 99% |
| flat | balanced | 1149 | 1145 | 63% |
| flat | balanced-cem | 1331 | 1705 | 47% |
| flat | value-net | 1613 | 1820 | 30% |
| quadratic | greedy-lines | 263 | 237 | 100% |
| quadratic | basic-heuristic | 504 | 378 | 99% |
| quadratic | balanced | 1405 | 1232 | 67% |
| quadratic | balanced-cem | 1657 | 1796 | 59% |
| quadratic | value-net | 2290 | 2515 | 32% |
| cells_only | greedy-lines | 79 | 75 | 100% |
| cells_only | basic-heuristic | 226 | 174 | 99% |
| cells_only | balanced | 570 | 678 | 56% |
| cells_only | balanced-cem | 437 | 384 | 79% |
| cells_only | value-net | 696 | 805 | 34% |

The ranking of the learned network is the same under all four rules.

## Recognition (the supplied recording)

* 1,690 frames: 577 settled readings accepted, 0 wrong after the three-identical-frames rule. One single
  frame (1290) looked settled while a piece was held exactly on the grid; the rule rejects it.
* All 14 resting states recognised in order; 13 of 13 visible moves and scores reconstructed.
* One recording from one phone. Other games, themes and the line-clear animation are untested.

## Control

* Simulated phone: 120 of 120 drops correct over 12 combinations of unknown offset, gain, lag and size.
* **Real iPhone Mirroring: not tested.** The 99-of-100 target is open until `./bp calibrate --moves 100` is run.
