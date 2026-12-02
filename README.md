# nonogram-solver-01-run-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zaidanainunn/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zaidanainunn/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A single Node 22 program that solves 10 nonograms in one run (max 60 s, deterministic):
exact-DP line solving to a fixed point, loopy belief propagation (exact-DP factor
messages, Float64), agreement decimation (fix cells where the row and column
messages each confidently agree), then a BP-guided DFS fallback. Practice score
900,000 (i001–i007, i009, i010 solved; i008 unsolved) vs v1's 600,000 and the house
baseline line-guess 1.0.0 at 200,000.

## Layout

- `main.ts` — the solver.
- `LICENSE` — MIT.

## License

MIT. See `LICENSE`.
