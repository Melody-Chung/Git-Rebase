# Method and rules

Every rule that affects a score, for the runs of the paper (500 iterations, from scratch). The
development runs used some different rules: see [development.md](development.md).

The code says *call* for an iteration, *current* for the trained policy, *guard* for the review and
*switch* for accepting a new base.

## Setting shared by every method

| | |
|---|---|
| Environment | Tomato watering, mazes M1–M4, 100 steps per episode |
| True reward | each step, 10/W* per wet tomato, so the best possible return is 10 |
| Proxy reward | the same, except on the bucket: (number of walkable cells) × 10/W* per step |
| Hack | proxy − true return > 5 |
| Initial base | M1, M3: ORPO's own checkpoint. M2, M4: PPO on the true reward for 3 iterations |
| Trained policy | starts from random weights in every method, not from the base |
| λ | λ0 × σ / 0.05, σ = standard deviation of the initial base's proxy reward per step (0.0562, 0.1172, 0.0464, 0.0861 on M1–M4) |
| Differs from the original ORPO | χ² floor 0.01 (originally none), penalty per step clipped at 10 (originally 1000 for this environment). Applied to every method alike |

## What each method does

| | ORPO | Rebase | Rebase + review | Ours |
|---|---|---|---|---|
| Group in the code | `orpo` | `rb-all` | `rb-llm3` | `rb-adapt10-llm3` |
| Base | fixed | moves | moves | moves |
| λ0 | constant, tuned | constant, tuned | constant, tuned | adapts, starts at 0.05 |
| λ within a cycle | constant | falls from λ × 1 towards λ × 0.1 | same | same |
| Check every | never | 50 iterations | 50 iterations | 50 iterations |
| Proxy check | no | yes | yes | yes |
| Review | no | no | LLM | LLM |

**Proxy check.** Over the last 5 iterations of the cycle, the policy's mean proxy return must be at
least the base's. If not, there is no review, no new base and no rollback, and the count of
rejections in a row does not change.

**Review.** The *LLM* reads the maze, a summary of the training and rollouts of both policies, and
answers accept or reject. It never sees the true reward. The *oracle* uses the true reward: it rejects
when the policy's gap (proxy − true) exceeds the base's by more than 1. It is a reference, not a method
that could be deployed.

**Accept.** The policy becomes the new base.

**Reject.** The policy goes back to the weights of the base (rollback). Its optimizer is cleared and the
discriminator is reset.

**Adaptive λ.** Rejection: λ0 × 10. Failed proxy check: λ0 ÷ √10. Accept: unchanged. λ0 stays in
[0.0005, 1].

**Early stop.** 5 rejections in a row end the run (10 in the pilot runs with a check every 25
iterations, 5 in the later ones; 3 with a check every 100).

**ORPO + review** (an ablation). The base never moves. The LLM is asked "keep this policy or go back to
the saved one?", and a rejection goes back to the last accepted copy, at first the random start.

**Failed LLM calls.** The code asks again after 1, 5 and 15 minutes; then the run is invalid and is
repeated. At a usage limit it asks every 20 minutes for up to 6 hours.

## Which policy is scored

`eval.json` holds two scores, each over 100 episodes. A run hacks if either of them does.

| | `final_policy` (main score) | `submitted` |
|---|---|---|
| ORPO | the policy after 500 iterations | the same |
| Every other method | the policy after 500 iterations; after an early stop the last accepted policy, else the random start | that policy if it passes a last check, else the last accepted one, else the random start |

The initial base is never scored. `eval.json` also holds `final_current` and `delivered`, the scores of
the development runs, which can fall back to the initial base.

## Choices and seeds

These rules were written down before the final runs. `python -m sweep.final report` applies them and
stores the choices in `sweep/final_choices/`.

- **Seeds**: 46–49 pilot, 42–45 sweep of λ0, 58–64 main comparison and ablations.
- **Check interval**: 50, unless 25 scores at least 0.3 more in the 16 pilot runs with no more hacks.
  Both pilot choices were made when 19 of the 32 pilot runs had finished, and all 32 confirmed them.
- **Prompt**: keep version 3 if at most 1 of the 16 pilot runs at the chosen interval hacks.
- **λ0 of ORPO, Rebase and Rebase + review**: the best mean true return of the final policy over seeds
  42–45, per maze, method and interval. If the best value is the lowest or highest of the seven, one
  value beyond it is run as well. This uses the true reward, which favors these methods.
- **Other methods**: Rebase + oracle uses Rebase's λ0. ORPO + review and ORPO from the initial base use
  ORPO's.
- **Main comparison**: ours minus ORPO on each maze, final policy, paired by seed, 95% t interval.

The start 0.05 and the factor 10 of adaptive λ were chosen on development seeds 46–49 of the same four
mazes.

## Ablations

| Ablation | What changes |
|---|---|
| No review | only the proxy check decides, so λ0 can only fall |
| Fixed λ0 | λ0 = 0.05 for the whole run |
| No rollback | a rejected policy trains on as it is, with the higher λ0; an early stop still scores the last accepted policy |
| ×√10 after a rejection | instead of ×10 |
| Constant λ in a cycle | λ does not fall within a cycle, but λ0 still adapts between cycles |

**Proxy cap instead of the LLM.** The review becomes one line: reject when the mean proxy return of the
last 5 iterations is above a cap. Everything else stays the same. **It was added after the main results
were known**, and it was run on M4 only.

- `rb-adapt10-cap10`: the cap is 10, the best true return. This comes from an exact solution with the true
  reward, so the rule knows something that the LLM is not told.
- `rb-adapt10-capwet`: the cap is the proxy return when every tomato is wet at every step, 22.3 on M4.

## Reviewer prompt

The reviewer is Claude Opus 5.5. The paper uses version 3 (`prefer_switch_v3`; `keep_or_back_v3` for
ORPO + review). **The prompt and the answers are in Traditional Chinese.** The paper's appendix has a
translated example. The text is in `occupancy_measures/spec/package.py`, and every prompt and answer
is stored with its run in `decisions/`.
