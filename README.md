# Nonogram solver — exact DP line solving, probing, and backtracking search. Practice score 600,000/1,000,000 (6/10 solved, i001–i006).

Bounty: https://make.fun/bounty/nonogram-solver-01-run-20261202

[![bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/freysiatiara/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/freysiatiara/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

`main.ts` (Node 22, built-ins only, deterministic — no clock, no randomness) solves each puzzle in one run over the whole set:

1. **Exact line solver** — forward/backward DP over block placements for every row and column; cells forced in all placements are fixed; iterated to a fixed point.
2. **Line-placement probing** — for lines with few consistent placements, each placement is tried with propagation and survivors are intersected.
3. **Cell probing** — every unknown cell is tried both ways with full propagation; a value that contradicts is ruled out, cells both trials agree on are kept.
4. **Backtracking search** — branches on the most constrained line: whole-line placements when few, otherwise the cell whose filled fraction is closest to a half (likelier value first). Work is budgeted in counted line solves (never the clock), shared across the set, smallest instances first.
5. **Always answers** — if the search budget runs out, the best partial grid is still written in valid format (unknowns as `.`), so every instance is answered.

Practice set: i001–i006 solved (1,000 points each), i007–i010 unsolved (the 60–70-side puzzles need far more search than the 60 s wall allows). Score 600,000 vs the house baseline's 200,000. Two extra freshly drawn sets scored 600,000 and 500,000.
