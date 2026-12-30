# Experiments

An *iteration* is called a *call* in the code. One run is named

```
<maze>_<group>[_B<check interval>]_l<lambda0>_s<seed>        M2_rb-adapt10-llm3_B50_l0.05_s61
```

## Groups of the paper

| Group | Name in the paper | Folder in `results/` |
|---|---|---|
| `orpo` | ORPO | `sweep/orpo`, `main/orpo` |
| `rb-all` | Rebase | `sweep/rebase`, `main/rebase` |
| `rb-llm3` | Rebase + review | `sweep/rebase_review`, `main/rebase_review`, `ablation/fixed_lambda0` |
| `rb-adapt10-llm3` | Ours | `main/ours`, `pilot`, `ablation/start_*`, `ablation/check_every_100` |
| `rb-adapt10-oracle` | Ours with an oracle review | `main/ours_oracle` |
| `rb-oracle` | Rebase + oracle | `main/rebase_oracle` |
| `rb-adapt10-all` | No review | `ablation/no_review` |
| `abl-adapt-keep` | No rollback after a rejection | `ablation/no_rollback` |
| `rb-adapt-llm3` | ×√10 after a rejection, not ×10 | `ablation/sqrt10_after_rejection` |
| `abl-adapt-const` | λ stays fixed within a cycle | `ablation/constant_lambda_in_cycle` |
| `abl-warm-orpo` | ORPO started from the initial base | `ablation/orpo_from_initial_base` |
| `orpo-llm3` | ORPO + review | `ablation/orpo_review` |
| `rb-adapt10-cap10`, `rb-adapt10-capwet` | A proxy cap instead of the LLM | `proxy_cap` |

Groups that end in `llm` or `llm2` are development runs with earlier versions of the prompt.

## Stages

| Stage | Experiment |
|---|---|
| `PI` | Pilot: check interval and prompt |
| `SW` | Sweep of λ0 |
| `FI` | Main comparison |
| `AB` | Ablations |
| `RC`, `RW` | Proxy cap |

```bash
python -m sweep.final M2 --stage FI        # list the runs of the main comparison on M2
```
```bash
python -m sweep.final report ablation      # the project's own report (pilot, sweep, final, ablation, rule)
```

`sweep/final_choices/` stores the choices made by the rules that were fixed before the runs. The rules are in [`method.md`](method.md#choices-and-seeds).

## Training

```bash
python -m sweep.final M2 --run M2_rb-adapt10-llm3_B50_l0.05_s58 --again    # one run, on this machine
```
```bash
python -m sweep.final M2 --submit                                          # every unfinished run, on Slurm
```

`--submit` sends one Slurm array per maze. Each task uses 9 CPU cores and 12 GB of memory (`SLURM` in
`sweep/spec.py`; adapt it to your cluster) and copies its finished run to `results/final/`. With `--run`,
the run stays in `sweep_runs/final/`; `--export` copies finished runs to `results/final/`, where the
reports use them in place of the stored ones. Runs that are already in `results/` are skipped unless you
pass `--again`.

## Development runs

See [`development.md`](development.md).
