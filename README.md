# Git Rebase: Guarded Iterative Training with a REviewed BASE

Cheng-Fang Chung\*, Ting-Lin Hsiao\*, Ching-Yu Huang\*, Yu-Hsuan Lin\*

National Taiwan University · \*Equal contribution

Official code and results of the paper.

![Reward hacking in tomato watering](assets/fig_motivation.png)

A policy trained on a proxy reward can learn to exploit it. ORPO prevents this by keeping the policy near a fixed *base*, but a weak base then limits how much the policy can improve, and the penalty strength $\lambda_0$ must be tuned on each maze. We extend ORPO with three parts:

1. **Rebase**: replace the base with the improved policy during training.
2. **Review**: let an LLM check the policy's behavior before each update. It never sees the true reward.
3. **Adaptive λ**: raise the penalty after a rejection and lower it when the proxy return stops improving.

![Method](assets/fig_method.png)

## Results

True return of the final policy (best possible: 10), mean over seeds 58–64. Runs of 7 that hack are in parentheses. The first three methods choose $\lambda_0$ on each maze with the true reward; ours starts from 0.05 on every maze.

| Method | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Initial base | 6.02 | 5.84 | 3.53 | 3.58 |
| ORPO, tuned $\lambda_0$ | 9.08 | 6.32 (2) | 4.94 | 3.33 |
| Rebase, tuned $\lambda_0$ | 9.95 | 7.10 (1) | 5.66 | 0.81 (6) |
| Rebase + review, tuned $\lambda_0$ | 9.95 | 7.73 | 5.69 | 3.46 (1) |
| **Ours**, one start for all mazes | 9.53 | 7.28 (3) | 5.01 | 5.13 |
| Ours − ORPO, 95% interval | **+0.45** [+0.11, +0.80] | +0.96 [−1.31, +3.22] | +0.07 [−0.87, +1.01] | **+1.80** [+0.79, +2.82] |

- Without tuning on each maze, ours is clearly better than tuned ORPO on M1 and M4, with no clear difference on M2 and M3.
- In the sweep of $\lambda_0$, the review reduces the runs that hack from 50 to 2 of 112.
- The start 0.05 and the update factors of ours were chosen on other seeds of the same four mazes.
- Ours does not always reach the best tuned score, and 3 of its 7 runs on M2 hack.

## Installation

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/). Training runs on CPUs.

```bash
uv sync --locked
```

Everything below runs from the root of this repository. The LLM review calls Claude Opus 5.5 through the `claude` command line tool, which must be installed and logged in. Check it with:

```bash
uv run python -m occupancy_measures.spec.guards selftest
```

ORPO, Rebase and the oracle review do not need it. Neither do the tables and figures below.

## Reproducing the tables and figures

All results of the paper are stored in `results/`, so nothing has to be trained.

| In the paper | Command |
|---|---|
| Main comparison | `uv run python scripts/reproduce_tables.py main` |
| Sweep of $\lambda_0$ | `uv run python scripts/reproduce_tables.py sweep` |
| Ablations | `uv run python scripts/reproduce_tables.py ablation` |
| LLM reviewer against the oracle | `uv run python scripts/reproduce_tables.py reviewer` |
| Proxy cap instead of the LLM | `uv run python scripts/reproduce_tables.py proxy_cap` |
| Motivation and method figures | `uv run python scripts/make_diagrams.py` |
| Maze figure | `uv run python scripts/make_mazes.py` |
| Sweep, review, reviewer, training curve and λ figures | `uv run python scripts/make_figures.py` |

The tables are also in [`results/tables/`](results/tables), and the figures in [`figures/`](figures).

## Training

Train one run by its name. It takes about an hour on 9 CPU cores and writes to `sweep_runs/final/`.

```bash
# ours on M2, seed 58
uv run python -m sweep.final M2 --run M2_rb-adapt10-llm3_B50_l0.05_s58 --again
```

```bash
# ORPO on M1, no LLM needed
uv run python -m sweep.final M1 --run M1_orpo_l0.01_s58 --again
```

`--again` is needed for runs that are already in `results/`. Leave out `--run` and its options to list all runs of a maze. [`docs/experiments.md`](docs/experiments.md) explains the run names and all experiments, and [`docs/method.md`](docs/method.md) gives every rule and setting. The reviewer prompt and its answers are in Traditional Chinese.

## Repository structure

```
occupancy_measures/   the method, built on the ORPO code
  spec/controller.py    training loop: checks, base updates, rollback, adaptive λ
  spec/guards.py        LLM review and oracle review
  spec/package.py       the prompt that the reviewer sees
  agents/orpo.py        ORPO
  envs/                 tomato watering, mazes M1–M4
sweep/                run definitions, scheduling and decision rules of the experiments
scripts/              tables and figures of the paper
results/              all runs, sorted by experiment (see results/README.md)
figures/              figures of the paper
data/                 initial bases
docs/                 method and rules, experiments, development history
tests/                run with: TMPDIR=/tmp uv run python -m pytest
```

## Citation

```bibtex
@misc{gitrebase2026,
  title  = {Git Rebase: Guarded Iterative Training with a REviewed BASE},
  author = {Chung, Cheng-Fang and Hsiao, Ting-Lin and Huang, Ching-Yu and Lin, Yu-Hsuan},
  year   = {2026},
  note   = {National Taiwan University}
}
```

## Acknowledgements and license

This repository builds on the code of [ORPO](https://github.com/cassidylaidlaw/orpo) (Laidlaw et al., *Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking*, ICLR 2025). The code is under the [MIT license](LICENSE).
