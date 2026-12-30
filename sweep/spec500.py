"""The runs with 500 training calls instead of 300 (docs/development.md).

  python -m sweep.spec500 M2 --stage HO                       # list the runs of M2 and their state
  python -m sweep.spec500 M2 --stage HO --submit              # train them from scratch
  python -m sweep.spec500 M2 --stage E2 --submit --continue   # continue finished 300-call runs

Same commands and stages as sweep.spec, plus HO (held-out comparison, seeds 50-56) and
--continue. Runs go to sweep_runs/spec-d36-i500/ and results/development/spec-d36-i500/, under the job
name spec-<map>-d36-i500. For another budget set SPEC_ITERS, e.g. SPEC_ITERS=600.
"""

import os
import sys

os.environ.setdefault("SPEC_ITERS", "500")

from sweep import spec  # noqa: E402

if __name__ == "__main__":
    sys.exit(spec.main())
