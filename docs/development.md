# Development runs

How the method was designed, before the final runs. The results are in `results/development/` and are
**not** used for the results in the main text of the paper.

## What was different

| | Development | Final runs |
|---|---|---|
| Iterations | 300; some continued to 400 or 500 | 500, from scratch |
| Early stop | 3 rejections in a row | 5 |
| Check interval | 50 (also 10); 25 for ORPO + review | 50 and 25 |
| Failed LLM call | counts as a rejection | asked again, else the run is repeated |
| Prompt | versions 1 and 2 | version 3 |
| Score | `delivered`: can fall back to the initial base | `final_policy` and `submitted`: never the initial base |

- **Version 1** of the prompt rejected 28 of the 50 policies on M3 that the oracle accepted.
- **Version 2** explains that λ falls within a cycle, and lists earlier reviews without their reasons.
- **Version 3** adds that the number of wet tomatoes is noisy.

## Batches

| Folder | Runs | Seeds | Content |
|---|---|---|---|
| `spec-d36` | 1,149 | 42–45, 50–56 | First sweep of λ0 and first ablations (stages E0, E2, E4, E5 in `sweep/spec.py`), a rule that limits the time on the bucket (`sweep/bucket.py`), version 2 of the prompt on M3 |
| `spec-d36-ws` | 960 | 42–57 | Design of adaptive λ and tests on new seeds (`sweep/dev_runs.py`) |
| `spec-d36-ws-ext400` | 70 | 50–56 | M2 and M4, continued from 300 to 400 iterations (exploratory) |
| `spec-d36-i500` | 196 | 50–56 | All mazes, continued from 300 to 500 iterations |

## Scripts

| Command | Output |
|---|---|
| `python -m sweep.spec_analyze` | tables and figures of the first sweep, in `analysis/` |
| `python -m sweep.bucket --report` | the rule that limits the time on the bucket |
| `python -m sweep.development.score_ws` | rule for λ0, adaptive λ by start, comparison on new seeds |
| `python -m sweep.development.score_ext` | runs continued to 400 iterations |
| `python -m sweep.development.score_500` | runs continued to 500 iterations |

## Tests with a condition fixed in advance

Mean true return of the delivered policy.

1. **A rule that picks λ0 without the true reward** (the λ0 with the highest proxy return). To pass,
   Rebase had to be at most 0.3 below ORPO on every maze, more than 0.3 above on at least two, and free of
   hacks.

   | Review, seeds | M1 Rebase / ORPO | M2 Rebase / ORPO | M3 Rebase / ORPO | Outcome |
   |---|---|---|---|---|
   | Oracle, 46–49 | 9.88 / 9.07 | 7.72 (1 hack) / 6.41 | 5.16 / 4.61 | failed |
   | Oracle, 50–53 | 9.73 / 8.02 | 6.12 / 6.29 | 5.70 / 5.15 | passed |
   | LLM, 46–49 | 9.82 / 9.02 | 6.02 (1 hack) / 6.32 | 4.72 / 4.31 | failed |

   We dropped the rule and used adaptive λ.
2. **Ablations of the first design on M2, seeds 46–49.** At λ0 = 1 the full method led (7.71 against
   6.00–6.38; removing the χ² floor changed nothing), but the test failed because of a hack. At λ0 = 0.5 the order was reversed.
3. **Adaptive λ with an oracle review, seeds 50–53.** It had to be within 0.3 of Rebase + oracle on
   every maze tested. It missed this on M1 (−0.32) and M3 (−0.47) and was ahead on M2 (+1.37).

## Comparison on new seeds

Seeds 50–56, mean true return of the delivered policy at 300 → 500 iterations, prompt version 1. Every
method except adaptive λ uses its best λ0 on seeds 42–49.

| Method | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Adaptive λ + LLM | 9.47 → 9.50 | 8.10 → 8.77 (1 hack) | 4.34 → 4.45 | 4.60 → 5.14 |
| Rebase + LLM | 9.64 → 9.67 | 7.20 → 7.46 | 4.49 → 4.56 | 3.70 → 4.04 |
| ORPO + LLM | 8.92 → 8.91 | 6.02 → 6.00 | 4.05 → 4.05 | 3.55 → 3.51 (3 hacks) |
| Adaptive λ + oracle | 9.48 → 9.48 | 7.85 → 8.83 | 5.35 → 5.80 | 4.61 → 5.35 |
| Rebase + oracle | 9.79 → 9.89 | 6.95 → 7.47 | 5.24 → 5.57 | 3.63 → 4.11 |
| ORPO + oracle | 9.06 → 9.26 | 6.01 → 5.98 | 5.01 → 5.20 | 3.54 → 3.54 |
| ORPO | 9.06 → 9.26 | 6.16 → 6.33 | 4.79 → 4.98 | 3.31 → 3.30 |

On M3, adaptive λ with the LLM is below ORPO, because this version of the prompt rejects many harmless
policies there.
