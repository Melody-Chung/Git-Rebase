"""The final experiments: 500 calls from scratch.

  python -m sweep.final M2                          # list the runs of M2 and their state
  python -m sweep.final M2 --submit                 # send steps 2, 3 and 4 (every unfinished run)
  python -m sweep.final M2 --stage SW [--submit]    # the same for one step
  python -m sweep.final M2 --export                 # copy finished runs to results/final/
  python -m sweep.final M2 --run ID                 # train one run here
  python -m sweep.final report pilot|sweep|final|ablation|rule    # decisions and tables

One --submit is enough: the runs of steps 3 and 4 that need lambda0 wait in the queue until step 2
of the map has finished, then pick it by the rule in docs/method.md. If runs failed, send the same
command again: it only sends what is not finished. Nothing can be sent before the pilot's
decisions are in sweep/final_choices/pilot.json.

Steps: PI pilot, SW lambda0 sweep, FI final comparison, AB ablation (sweep/final_runs.py).
RC and RW (a proxy cap instead of the LLM) were added later and are only sent with --stage.
Runs go to sweep_runs/final/ and results/final/. Other options: see sweep.spec.
"""

import os
import sys

os.environ["SPEC_NAME"] = "final"
os.environ["SPEC_ITERS"] = "500"

from sweep import spec  # noqa: E402


def main() -> int:
    if sys.argv[1:2] == ["report"]:
        from sweep import final_report

        return final_report.main(sys.argv[2:])
    return spec.main()


if __name__ == "__main__":
    sys.exit(main())
