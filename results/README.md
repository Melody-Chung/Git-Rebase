# Results

One folder per run, `<experiment>/<method>/<maze>/<run name>/`:

| File | Content |
|---|---|
| `curve.csv` | true and proxy return, λ and training statistics at every iteration |
| `cycles.csv` | every check: proxy check, review, oracle's opinion, base update, rollback |
| `eval.json` | scores of the final and the submitted policy over 100 episodes |
| `decisions/` | what the reviewer saw and answered (runs with an LLM review) |
| `run.json` | settings and code version |

**[`runs.csv`](runs.csv) lists all 3,495 runs** with their settings, scores and folder. Each run is stored once. Its column `used_for` names every experiment that uses it, separated by `;`.

## Runs of the paper (500 iterations, from scratch)

| Folder | Runs | Seeds | Experiment |
|---|---|---|---|
| `sweep/` | 344 | 42–45 | Sweep of λ0 for ORPO, Rebase and Rebase + review, a check every 50 iterations |
| `sweep_check25/` | 228 | 42–45 | The same with a check every 25 iterations |
| `main/` | 168 | 58–64 | Main comparison, a check every 50 iterations |
| `main_check25/` | 140 | 58–64 | The same with a check every 25 iterations (ORPO has no checks: see `main/orpo`) |
| `ablation/` | 194 | 58–64, 58–61 | Variants of ours, and two controls for ORPO |
| `proxy_cap/` | 14 | 58–64 | M4 only: a cap on the proxy return instead of the LLM, added after the main results |
| `pilot/` | 32 | 46–49 | Choice of the check interval and the prompt |
| `tables/` | | | Tables computed from these runs by `scripts/reproduce_tables.py` |

`ablation/fixed_lambda0/` holds only M1 and M2. On M3 and M4 the tuned λ0 of Rebase + review is also 0.05, so those runs are in `main/rebase_review/`.

## Development runs (`development/`)

These runs are **not** used for the results in the main text. They are kept to document how the method was designed.

| Folder | Runs | Iterations | Seeds | Purpose |
|---|---|---|---|---|
| `spec-d36/` | 1,149 | 300 (a few 1,000) | 42–45, 50–56 | First sweep, first ablations, second prompt on M3. |
| `spec-d36-ws/` | 960 | 300 | 42–57 | Design of adaptive λ, tests on new seeds |
| `spec-d36-ws-ext400/` | 70 | 400 | 50–56 | M2 and M4, continued from 300 (no `run.json`) |
| `spec-d36-i500/` | 196 | 500 | 50–56 | All mazes, continued from 300 |

In `runs.csv`, the scores of development runs are their `final_current` and `delivered` scores, which are defined slightly differently (see [`docs/development.md`](../docs/development.md)).

## What is not included

The checkpoints of the trained policies are not included. From `run.json` and `decisions/` we removed
information about the people and machines that ran the experiments (user, host, job and session ids),
and paths in `eval.json` start at `sweep_runs/`. All settings, scores, prompts and answers are complete.
The prompts and answers of the reviewer are in Traditional Chinese.
