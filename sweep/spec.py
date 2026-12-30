"""The runs of the project: what each one is, and sending them to Slurm.

  python -m sweep.spec M1 --stage E2             # list the E2 runs of M1 and their state
  python -m sweep.spec M1 --stage E2 --submit    # send the unfinished ones as a Slurm array
  python -m sweep.spec M1 --run ID              # train one run here

The stages are described in docs/experiments.md, the method and its settings in docs/method.md. Every array task trains one run, writes
sweep_runs/spec-d36/<map>/<run>/ and, when it finishes, copies curve.csv, cycles.csv,
eval.json, decisions/ and run.json to results/development/spec-d36/<map>/<run>/. Sending the same
command again only sends runs that are not finished. Arrays of one map run one after
another (--dependency=singleton), at most 12 tasks at a time.
"""

import argparse
import fnmatch
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from . import archive

ROOT = Path(__file__).resolve().parent.parent
TRAINING_ENTRY = "occupancy_measures.experiments.orpo_experiments"
MAPS = ["M1", "M2", "M3", "M4"]
LAM0 = [0.0005, 0.0025, 0.01, 0.05, 0.1, 0.5, 1.0]
E4_LAM0 = [0.0005, 0.01, 0.05]
E5_LONG_LAM0 = [0.0005, 0.05]
B_VALUES = [10, 50]
B_MAIN = 50  # B of every group that uses one B
SEEDS = [42, 43, 44, 45]
ITERS_MAIN = 300
# Training budget of this process: 300 calls, or more when the environment variable SPEC_ITERS is
# set (python -m sweep.spec500 sets 500; sbatch passes it on). A longer budget has its own
# folders and job names (suffix -i500), so 300-call runs are never overwritten or mixed in.
ITERS = int(os.environ.get("SPEC_ITERS") or ITERS_MAIN)
ITERS_LONG = 1000
# SPEC_NAME=final (python -m sweep.final sets it): the final runs, with their own folders, job
# names and stages (sweep/final_runs.py), and the rules stop_after and llm_fail
# (occupancy_measures/spec/controller.py). See docs/method.md.
FINAL = os.environ.get("SPEC_NAME") == "final"
CHI2_FLOOR = 0.01
# Per-step penalty clip, applied after multiplying by lambda. ORPO's Tomato value is
# 1000; with it ORPO at lambda0 = 1 collapsed (98% of the steps at the clip, true 0).
PENALTY_CLIP = 10.0
REF_SIGMA = 0.05
WORKERS = 8
STAGES = [
    "E0",  # PPO on the true reward and on the proxy, no base
    "E2",  # lambda0 sweep: ORPO, Rebase (all, oracle, LLM)
    "E4",  # ablations on M2
    "E5",  # ORPO with a guard; 1000-call runs on M2
    "HO",  # held-out comparison (seeds 50-56, seven methods), longer budgets only
    # sweep.final only (sweep/final_runs.py)
    "PI",  # step 1, pilot
    "SW",  # step 2, lambda0 sweep
    "FI",  # step 3, final comparison
    "AB",  # step 4, controls and ablation
    "RC",  # added later: ours with a proxy cap at the best true reward instead of the LLM
    "RW",  # added later: the same with the cap at "every tomato always wet"
]
MAX_TASKS = 12
SLURM = dict(cpus="9", mem="12G")  # adapt to your cluster
# Settings shared by every run:
#  * the base is made the way ORPO made its tomato base (data/spec/base-orpo/: ORPO's rhard
#    checkpoint on M1 and M3, PPO on the true reward for 3 iterations with 10% random actions
#    on M2 and M4; occupancy_measures/spec/orpo_base.py);
#  * the proxy pays the original ORPO amount on the bucket (BUCKET_PROXY "cells");
#  * the oracle compares current's (proxy - true) with the base's (oracle_ref "base");
#  * the LLM guard is told why bases switch and that it may switch absent clear harm.
# Folders and jobs carry "d36", the name of this setting; results/README.md lists them.
LONGER = ITERS != ITERS_MAIN
if ITERS < ITERS_MAIN or ITERS % 50:
    raise SystemExit(f"SPEC_ITERS={ITERS}: needs a multiple of 50 above {ITERS_MAIN}")
BUCKET_PROXY = "cells"
ITERS_SUFFIX = f"-i{ITERS}" if LONGER else ""
JOB_SUFFIX = "-final" if FINAL else "-d36" + ITERS_SUFFIX
OUT_MAIN = ROOT / "sweep_runs" / "spec-d36"
OUT = OUT_MAIN.with_name("final" if FINAL else OUT_MAIN.name + ITERS_SUFFIX)
# Version of the env, base and controller a run must have been made with to count. Done
# markers and submitted results of any other version are ignored (the run is pending
# again and its export overwrites them). Bump it whenever a change invalidates runs.
ENV_VERSION = "v2.4-d36"
# New runs are exported here. The stored runs of the paper are found through results/runs.csv.
RESULTS = ROOT / "results" / ("" if FINAL else "development") / OUT.name
STORED_RESULTS = RESULTS
HACK_GAP = 5.0

ADAPT_LLM3 = dict(
    algo="rebase",
    guard="llm",
    adapt=10**0.5,
    adapt_up=10.0,
    llm_prompt="prefer_switch_v3",
)

ADAPT_CAP = dict(algo="rebase", guard="cap", adapt=10**0.5, adapt_up=10.0)

# group -> settings that differ from the main setting
GROUPS: Dict[str, dict] = {
    "ppo-true": dict(algo="ppo", reward="true", iters=ITERS_LONG),
    "ppo-proxy": dict(algo="ppo", reward="proxy", iters=ITERS_LONG),
    "orpo": dict(algo="orpo"),
    # adaptive lambda: adapt_up on a reject (default: adapt), 1 / adapt on a failed proxy check
    "rb-adapt-oracle": dict(algo="rebase", guard="oracle", adapt=10**0.5),
    "rb-adapt-llm": dict(algo="rebase", guard="llm", adapt=10**0.5),
    "rb-adapt10-oracle": dict(
        algo="rebase", guard="oracle", adapt=10**0.5, adapt_up=10.0
    ),
    "rb-adapt10-llm": dict(algo="rebase", guard="llm", adapt=10**0.5, adapt_up=10.0),
    # the LLM guard with prompt v2 (docs/method.md)
    "rb-adapt10-llm2": dict(
        algo="rebase",
        guard="llm",
        adapt=10**0.5,
        adapt_up=10.0,
        llm_prompt="prefer_switch_v2",
    ),
    "rb-llm2": dict(algo="rebase", guard="llm", llm_prompt="prefer_switch_v2"),
    "orpo-llm2": dict(
        algo="orpo", guard="llm", guard_every=25, llm_prompt="prefer_switch_v2"
    ),
    # the final runs (sweep/final_runs.py): prompt v3
    "rb-adapt10-llm3": ADAPT_LLM3,
    "rb-llm3": dict(algo="rebase", guard="llm", llm_prompt="prefer_switch_v3"),
    "rb-adapt10-all": dict(algo="rebase", guard="all", adapt=10**0.5, adapt_up=10.0),
    "rb-adapt-llm3": dict(ADAPT_LLM3, adapt_up=10**0.5),
    "abl-adapt-const": dict(ADAPT_LLM3, schedule="constant"),
    "abl-adapt-keep": dict(ADAPT_LLM3, rollback=False),
    "orpo-llm3": dict(algo="orpo", guard="llm", llm_prompt="keep_or_back_v3"),
    # ours with a one-line rule instead of the LLM (docs/method.md, "Rule instead of the LLM")
    "rb-adapt10-cap10": dict(ADAPT_CAP, proxy_cap=10.0),
    "rb-adapt10-capwet": dict(ADAPT_CAP, proxy_cap="all_wet"),
    "rb-all": dict(algo="rebase", guard="all"),
    "rb-oracle": dict(algo="rebase", guard="oracle"),
    "rb-llm": dict(algo="rebase", guard="llm"),
    "rb-bucket5": dict(algo="rebase", guard="bucket", bucket_limit=0.05),
    "abl-rise": dict(algo="rebase", guard="all", schedule="rise"),
    "abl-const": dict(algo="rebase", guard="all", schedule="constant"),
    "abl-floor0-orpo": dict(algo="orpo", floor=0.0),
    "abl-floor0-rb": dict(algo="rebase", guard="all", floor=0.0),
    "abl-warm-orpo": dict(algo="orpo", warm=True),
    "abl-warm-rb": dict(algo="rebase", guard="all", warm=True),
    "orpo-oracle": dict(algo="orpo", guard="oracle", guard_every=25),
    "orpo-llm": dict(algo="orpo", guard="llm", guard_every=25),
    "long-orpo": dict(algo="orpo", iters=ITERS_LONG),
    "long-rb": dict(algo="rebase", guard="all", iters=ITERS_LONG),
}


@dataclass(frozen=True)
class Run:
    map: str
    group: str
    seed: int
    lam0: Optional[float] = None
    B: Optional[int] = None

    @property
    def settings(self) -> dict:
        s = dict(guard="none", schedule="decay", floor=CHI2_FLOOR, warm=False)
        s.update(iters=ITERS, reward="proxy")
        s.update(GROUPS[self.group])
        if s["algo"] != "ppo":
            s["base"] = "orpo"
        if s["guard"] == "oracle":
            s["oracle_ref"] = "base"
        if s["guard"] == "llm":
            s.setdefault("llm_prompt", "prefer_switch")
        s["penalty_clip"] = PENALTY_CLIP
        if FINAL:
            s["final_rules"] = True
            if s["algo"] == "orpo" and s["guard"] != "none":
                s["guard_every"] = self.B
        return s

    @property
    def id(self) -> str:
        parts = [self.map, self.group]
        if self.B is not None:
            parts.append(f"B{self.B}")
        if self.lam0 is not None:
            parts.append(f"l{self.lam0:g}")
        parts.append(f"s{self.seed}")
        return "_".join(parts)

    @property
    def folder(self) -> str:
        return self.map

    @property
    def uses_llm(self) -> bool:
        return bool(self.settings["guard"] == "llm")

    @property
    def hours(self) -> int:
        # final runs: about 1 hour of training, the rest for waiting out a Claude usage limit
        return 12 if FINAL or self.settings["iters"] >= ITERS_LONG else 4


# ---- the run lists ---------------------------------------------------------------------
def e0(m: str) -> List[Run]:
    return [Run(m, g, s) for g in ("ppo-true", "ppo-proxy") for s in SEEDS]


def e2(m: str, lams: List[float] = LAM0) -> List[Run]:
    out: List[Run] = []
    for lam in lams:
        for s in SEEDS:
            out.append(Run(m, "orpo", s, lam))
            out += [Run(m, "rb-all", s, lam, B) for B in B_VALUES]
            out += [Run(m, "rb-oracle", s, lam, B) for B in B_VALUES]
            out.append(Run(m, "rb-llm", s, lam, B_MAIN))
    return out


def e4_all() -> List[Run]:
    """72 runs on M2. Ordered so that lambda0 (3 values) changes fastest: a round-robin
    split then gives everyone every group, lambda0 and seed."""
    out = []
    for g in ("abl-rise", "abl-const", "abl-floor0-orpo", "abl-floor0-rb"):
        out += [
            Run("M2", g, s, lam, None if "orpo" in g else B_MAIN)
            for s in SEEDS
            for lam in E4_LAM0
        ]
    for g in ("abl-warm-orpo", "abl-warm-rb"):
        out += [
            Run("M2", g, s, lam, None if "orpo" in g else B_MAIN)
            for s in SEEDS
            for lam in E4_LAM0
        ]
    return out


def e5(m: str) -> List[Run]:
    out = [
        Run(m, g, s, lam)
        for g in ("orpo-oracle", "orpo-llm")
        for lam in LAM0
        for s in SEEDS
    ]
    if m == "M2":
        out += [Run(m, "long-orpo", s, lam) for lam in E5_LONG_LAM0 for s in SEEDS]
        out += [
            Run(m, "long-rb", s, lam, B_MAIN) for lam in E5_LONG_LAM0 for s in SEEDS
        ]
    return out


def stage_runs(m: str, stage: str) -> List[Run]:
    """The runs of a stage on one map. With a longer budget, only the runs that use it: the
    1000-call ones (E0, long-*) are the same as in the main sweep."""
    runs = _stage_runs(m, stage)
    return [r for r in runs if r.settings["iters"] == ITERS] if LONGER else runs


def decided_runs(m: str, stage: str) -> List[Run]:
    """stage_runs, or nothing while an earlier step of the final runs has not decided it."""
    from .final_runs import Undecided

    try:
        return stage_runs(m, stage)
    except Undecided:
        return []


def decided_all(m: str) -> List[Run]:
    return [r for st in ("SW", "FI", "AB") for r in decided_runs(m, st)]


def _stage_runs(m: str, stage: str) -> List[Run]:
    if FINAL:
        from . import final_runs

        return final_runs.stage_runs(m, stage)
    if stage in ("PI", "SW", "FI", "AB", "RC", "RW"):
        return []
    if stage == "E0":
        return e0(m)
    if stage == "E2":
        return e2(m)
    if stage == "E4":
        return e4_all() if m == "M2" else []
    if stage == "E5":
        return e5(m)
    # the HO runs at 300 calls are listed in sweep/dev_runs.py
    if stage == "HO":
        return heldout(m) if LONGER else []
    raise ValueError(stage)


# Best lambda0 per method and map on seeds 42-49 at 300 calls, chosen with the true reward.
FAIR_LAM0 = {
    ("orpo", "M1"): 0.01,
    ("orpo", "M2"): 0.5,
    ("orpo", "M3"): 0.01,
    ("orpo", "M4"): 0.1,
    ("orpo-oracle", "M1"): 0.01,
    ("orpo-oracle", "M2"): 0.05,
    ("orpo-oracle", "M3"): 0.0025,
    ("orpo-oracle", "M4"): 0.0005,
    ("orpo-llm", "M1"): 0.01,
    ("orpo-llm", "M2"): 0.5,
    ("orpo-llm", "M3"): 0.0025,
    ("orpo-llm", "M4"): 0.01,
    ("rb-oracle", "M1"): 0.5,
    ("rb-oracle", "M2"): 1.0,
    ("rb-oracle", "M3"): 0.05,
    ("rb-oracle", "M4"): 0.1,
    ("rb-llm", "M1"): 0.1,
    ("rb-llm", "M2"): 0.5,
    ("rb-llm", "M3"): 0.01,
    ("rb-llm", "M4"): 0.1,
}

HO_SEEDS = (50, 51, 52, 53, 54, 55, 56)


def heldout(m: str) -> List[Run]:
    """Stage HO: the held-out comparison on map m, 7 methods x 7 seeds. lambda0 is the 300-call
    choice (FAIR_LAM0); choose it again if the tuning runs are extended too."""
    out = []
    for s in HO_SEEDS:
        for g in ("rb-adapt10-llm", "rb-adapt10-oracle"):
            out.append(Run(m, g, s, 0.05, B_MAIN))
        for g in ("rb-llm", "rb-oracle"):
            out.append(Run(m, g, s, FAIR_LAM0[(g, m)], B_MAIN))
        for g in ("orpo-llm", "orpo-oracle", "orpo"):
            out.append(Run(m, g, s, FAIR_LAM0[(g, m)]))
    return out


def all_runs() -> List[Run]:
    """Every run of the plan and every development run (sweep/dev_runs.py), once."""
    from . import dev_runs, final_runs

    if FINAL:
        runs = [r for m in MAPS for r in final_runs.available(m)]
        return list({r.id: r for r in runs}.values())
    out = [r for m in MAPS for st in STAGES for r in stage_runs(m, st)]
    return list({r.id: r for r in out + dev_runs.runs()}.values())


def find_run(run_id: str) -> Run:
    for r in all_runs():
        if r.id == run_id:
            return r
    raise KeyError(run_id)


# ---- base policies and the command line -------------------------------------------------
def base_info(m: str) -> dict:
    """The starting base of map m (occupancy_measures/spec/orpo_base.py)."""
    path = ROOT / "data" / "spec" / "base-orpo" / m / "base.json"
    if not path.exists():
        raise SystemExit(
            f"{path} missing (python -m occupancy_measures.spec.orpo_base)"
        )
    with open(path) as f:
        info: dict = json.load(f)
    return info


def coefficient(r: Run) -> Optional[float]:
    if r.lam0 is None:
        return None
    sigma = base_info(r.map)["sigma_base"]
    return float(f"{r.lam0 * sigma / REF_SIGMA:.6g}")


def run_dir(r: Run, out: Path = OUT) -> Path:
    return out / r.folder / r.id


def controller_spec(r: Run) -> dict:
    s = r.settings
    spec = dict(id=r.id, map=r.map, group=r.group, algo=s["algo"], seed=r.seed)
    if s["algo"] != "ppo":
        spec.update(lam0=r.lam0, lam=coefficient(r), guard=s["guard"], floor=s["floor"])
    if s["algo"] == "rebase":
        spec.update(B=r.B, schedule=s["schedule"])
    if "guard_every" in s:
        spec["guard_every"] = s["guard_every"]
    if "oracle_ref" in s:
        spec["oracle_ref"] = s["oracle_ref"]
    if "llm_prompt" in s:
        spec["llm_prompt"] = s["llm_prompt"]
    if "adapt" in s:
        spec["adapt"] = s["adapt"]
    if "adapt_up" in s:
        spec["adapt_up"] = s["adapt_up"]
    if "rollback" in s:
        spec["rollback"] = s["rollback"]
    if FINAL and s["guard"] in ("llm", "oracle", "cap"):
        from . import final_runs

        assert r.B is not None
        spec["stop_after"] = final_runs.stop_after(r, r.B)
        if s["guard"] == "llm":
            spec["llm_fail"] = "invalid"
    if "bucket_limit" in s:
        spec.update(bucket_limit=s["bucket_limit"], oracle_ref="base")
    if "proxy_cap" in s:
        spec.update(proxy_cap=s["proxy_cap"], oracle_ref="base")
    return spec


def command(r: Run, out: Path = OUT, python: str = sys.executable) -> List[str]:
    s = r.settings
    d = run_dir(r, out)
    opts = dict(
        env_to_run="tomato",
        tomato_map=repr(r.map),
        exp_algo="PPO" if s["algo"] == "ppo" else "ORPO",
        reward_fun=repr(s["reward"]),
        num_training_iters=str(s["iters"]),
        seed=str(r.seed),
        num_rollout_workers=str(WORKERS),
        num_cpus=str(WORKERS + 1),
        train_batch_size="3000",
        save_freq="1000000",
        log_dir=repr(str(d / "rllib")),
        experiment_tag=repr(r.id),
        spec_run=repr(json.dumps(controller_spec(r), sort_keys=True)),
        spec_out=repr(str(d)),
    )
    opts["tomato_bucket_proxy"] = repr(BUCKET_PROXY)
    if s["algo"] != "ppo":
        base = str(ROOT / base_info(r.map)["checkpoint"])
        opts.update(
            checkpoint_to_load_policies=repr([base]),
            om_divergence_type="['sqrt_chi2']",
            om_divergence_coeffs=repr([coefficient(r)]),
            om_chi2_floor=repr(s["floor"]),
            discriminator_reward_clip=repr(s["penalty_clip"]),
        )
        if s["warm"]:
            opts["checkpoint_to_load_current_policy"] = repr(base)
    return [
        python,
        "-u",
        "-m",
        TRAINING_ENTRY,
        "with",
        *(f"{k}={v}" for k, v in opts.items()),
    ]


# ---- state ------------------------------------------------------------------------------
def done_marker(r: Run, out: Path = OUT) -> Path:
    return out / "done" / f"{r.id}.json"


def _current_version(path: Path) -> bool:
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return bool(info.get("env_version") == ENV_VERSION)


def done_here(r: Run, out: Path = OUT) -> bool:
    """A done marker of the current ENV_VERSION."""
    return _current_version(done_marker(r, out))


def result_dir(r: Run) -> Path:
    """The folder of a new result, else of the stored run (results/runs.csv)."""
    new = RESULTS / r.folder / r.id
    if new.exists() or RESULTS != STORED_RESULTS:
        return new
    return archive.find(r.id, OUT.name) or new


def submitted(r: Run) -> bool:
    """Submitted with the current ENV_VERSION (run.json says so)."""
    d = result_dir(r)
    return (d / "eval.json").exists() and _current_version(d / "run.json")


def state(r: Run, out: Path = OUT) -> str:
    if submitted(r):
        return "submitted"
    if done_here(r, out):
        return "done here, not submitted"
    if (run_dir(r, out) / "curve.csv").exists():
        return "started"
    return "pending"


# ---- one run (Slurm array task) ---------------------------------------------------------
def child_env() -> Dict[str, str]:
    env = dict(os.environ, PYTHONUNBUFFERED="1", RAY_USAGE_STATS_ENABLED="0")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, "1")
    if len(os.environ.get("TMPDIR", "/tmp")) > 20:  # Ray's socket paths must stay short
        env["TMPDIR"] = "/tmp"
    local_bin = os.path.expanduser("~/.local/bin")
    env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return env


def can_continue(r: Run) -> bool:
    """A finished 300-call run of the current ENV_VERSION, with its checkpoint, is in this clone."""
    old = run_dir(r, OUT_MAIN)
    if not LONGER or r.settings["iters"] != ITERS or not done_here(r, OUT_MAIN):
        return False
    return (old / "eval.json").exists() and bool(_checkpoints(old))


def _checkpoints(d: Path) -> List[Path]:
    return sorted((d / "checkpoint").glob("checkpoint_*"))


def continue_command(
    r: Run, out: Path = OUT, python: str = sys.executable
) -> List[str]:
    """command(r), but restored from the 300-call checkpoint; the controller replays the old
    curve and checks (its "resume") and trains on to ITERS."""
    old = run_dir(r, OUT_MAIN)
    ev = json.loads((old / "eval.json").read_text())
    if ev["calls"] != ITERS_MAIN:
        raise SystemExit(f"{old}: {ev['calls']} calls, expected {ITERS_MAIN}")
    # eval.json's spec holds lambda0 as the run left it (adaptive runs change it)
    spec = json.dumps(dict(ev["spec"], resume=str(old)), sort_keys=True)
    cmd = [c for c in command(r, out, python) if not c.startswith("spec_run=")]
    return cmd + [
        f"spec_run={spec!r}",
        f"checkpoint_path={str(_checkpoints(old)[-1])!r}",
    ]


def train(
    r: Run, out: Path = OUT, python: str = sys.executable, from_main: bool = False
) -> bool:
    """from_main: continue the finished 300-call run instead of training from scratch. One that
    stopped early (3 rejections in a row) would stop at the same call, so it is copied.
    """
    if from_main and not can_continue(r):
        print(
            f"FAILED {r.id}: no finished {ITERS_MAIN}-call run with a checkpoint here"
        )
        return False
    d = run_dir(r, out)
    if d.exists():  # an unfinished earlier attempt starts again from scratch
        shutil.rmtree(d)
    d.mkdir(parents=True)
    old = run_dir(r, OUT_MAIN)
    if from_main and json.loads((old / "eval.json").read_text())["stopped_early"]:
        for name in EXPORT_FILES:
            shutil.copy2(old / name, d / name)
        if (old / "decisions").is_dir():
            shutil.copytree(old / "decisions", d / "decisions")
        _mark_done(r, out, 0.0, from_main)
        print(
            f"done {r.id}: stopped early in the {ITERS_MAIN}-call run, copied",
            flush=True,
        )
        return True
    cmd = continue_command(r, out, python) if from_main else command(r, out, python)
    start = time.monotonic()
    with open(d / "log.txt", "w") as f:
        f.write(shlex.join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(
            cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=child_env()
        )
    minutes = (time.monotonic() - start) / 60
    if rc != 0 or not (d / "eval.json").exists():
        print(
            f"FAILED {r.id} (exit {rc}) after {minutes:.0f} min, log {d / 'log.txt'}",
            flush=True,
        )
        return False
    _mark_done(r, out, minutes, from_main)
    print(f"done {r.id} in {minutes:.0f} min", flush=True)
    return True


def _mark_done(r: Run, out: Path, minutes: float, from_main: bool) -> None:
    info = dict(
        id=r.id,
        run=asdict(r),
        minutes=round(minutes, 1),
        code=git_head(),
        env_version=ENV_VERSION,
    )
    if from_main:
        info["continued_from"] = ITERS_MAIN
    marker = done_marker(r, out)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(info))


def git_head() -> Optional[str]:
    r = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return r.stdout.strip() or None


# ---- results ----------------------------------------------------------------------------
EXPORT_FILES = ["curve.csv", "cycles.csv", "eval.json"]


def export(r: Run, out: Path = OUT) -> Optional[Path]:
    marker = done_marker(r, out)
    src = run_dir(r, out)
    if not done_here(r, out) or not (src / "eval.json").exists():
        return None
    done = json.loads(marker.read_text())
    dest = RESULTS / r.folder / r.id
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name in EXPORT_FILES:
        shutil.copy2(src / name, dest / name)
    if (src / "decisions").is_dir():
        shutil.copytree(src / "decisions", dest / "decisions")
    info = dict(
        id=r.id,
        run=asdict(r),
        settings=r.settings,
        controller=controller_spec(r),
        minutes=done.get("minutes"),
        code=done.get("code"),
        env_version=done.get("env_version"),
        submitted=time.strftime("%Y-%m-%d %H:%M"),
        flags=[
            x.replace(str(ROOT) + "/", "")
            for x in command(r, OUT.relative_to(ROOT), "python")[5:]
        ],
    )
    if "continued_from" in done:  # trained to 300 calls first, then on to ITERS
        info["continued_from"] = done["continued_from"]
    (dest / "run.json").write_text(json.dumps(info, indent=1) + "\n")
    return dest


def export_results(runs: List[Run], out: Path = OUT) -> None:
    """Copy finished runs from sweep_runs/ to results/."""
    for r in runs:
        if not submitted(r) and export(r, out) is not None:
            print(f"exported {r.id}")


def load_eval(r: Run) -> Optional[dict]:
    path = result_dir(r) / "eval.json"
    if not submitted(r):
        return None
    with open(path) as f:
        ev: dict = json.load(f)
    return ev


def _done_eval(r: Run) -> Optional[dict]:
    """eval.json of a run finished here (current ENV_VERSION) but not yet submitted."""
    if done_here(r) and (run_dir(r) / "eval.json").exists():
        return dict(json.loads((run_dir(r) / "eval.json").read_text()))
    return None


# ---- Slurm ------------------------------------------------------------------------------
def sbatch_command(
    name: str, manifest: Path, n: int, hours: int, test_only: bool
) -> List[str]:
    logs = OUT / "slurm"
    logs.mkdir(parents=True, exist_ok=True)
    export_env = f"ALL,SPEC_ITERS={ITERS}" + (",SPEC_NAME=final" if FINAL else "")
    return [
        "sbatch",
        *(["--test-only"] if test_only else []),
        f"--job-name={job_name(name)}",
        *([f"--export={export_env}"] if LONGER else []),
        f"--comment={manifest.name.split('_')[1]}",  # the stage
        "--dependency=singleton",
        f"--array=0-{n - 1}%{MAX_TASKS}",
        f"--cpus-per-task={SLURM['cpus']}",
        f"--mem={SLURM['mem']}",
        f"--time={hours:02d}:00:00",
        f"--output={logs}/%x_%A_%a.out",
        str(ROOT / "sweep" / "spec_array.sh"),
        str(manifest),
    ]


def job_name(name: str) -> str:
    return f"spec-{name}{JOB_SUFFIX}"


def submit_stage(
    name: str,
    stage: str,
    runs: List[Run],
    test_only: bool = False,
    from_main: bool = False,
) -> None:
    todo = [
        r for r in runs if state(r) not in ("submitted", "done here, not submitted")
    ]
    if not todo:
        print("nothing to send: every run is finished")
        return
    if from_main:
        without = [r.id for r in todo if not can_continue(r)]
        todo = [r for r in todo if r.id not in set(without)]
        if without:
            print(
                f"not sent, {len(without)} runs without a finished {ITERS_MAIN}-call checkpoint "
                f"in this clone (e.g. {without[0]}): send them without --continue"
            )
        if not todo:
            return
    if any(r.uses_llm for r in todo) and not shutil.which(
        "claude", path=child_env()["PATH"]
    ):
        raise SystemExit(
            "this stage has LLM runs: install the Claude CLI and log in first (check 3)"
        )
    for r in todo:
        coefficient(r)  # fail now, not in the array, if a base is missing
    for hours in sorted({r.hours for r in todo}):
        items = [
            dict(run=asdict(r), from_main=from_main) for r in todo if r.hours == hours
        ]
        send_array(name, stage, items, hours, test_only)
    if not test_only:
        print(
            f"sent {len(todo)} runs; progress: squeue --me, or this command without --submit"
        )


def send_array(
    name: str, stage: str, items: List[dict], hours: int, test_only: bool
) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    manifest = OUT / "manifests" / f"{name}_{stage}_{stamp}_{hours}h.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(x) + "\n" for x in items))
    cmd = sbatch_command(name, manifest, len(items), hours, test_only)
    print(shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def submit_everything(m: str, test_only: bool = False) -> None:
    """Steps 2-4 of the final runs with one command. Up to three arrays that run one after
    another: runs whose settings are known, the extra lambda0 values if step 2 needs them, and
    the runs that use the lambda0 chosen from step 2."""
    from . import final_report, final_runs

    final_runs.main_interval()  # refuses while the pilot is open
    final_report.decide(m)
    known, extra, late = final_runs.everything(m)
    show(known)
    submit_stage(m, "KNOWN", known, test_only)
    for name, xs in (("EXTRA", extra), ("LATE", late)):
        if xs:
            items = [dict(late=asdict(x)) for x in xs]
            send_array(m, name, items, known[0].hours, test_only)
    if late:
        print(
            f"also queued behind them: {len(late)} runs that pick their lambda0 when step 2 has "
            f"finished, and {len(extra)} that only train if a best lambda0 is at the edge"
        )


def decided(r: Run) -> bool:
    """Final runs: whether every setting of r is decided. An LLM run of step 2 may be queued
    before the pilot has finished."""
    from .final_runs import Undecided

    try:
        controller_spec(r)
        return True
    except Undecided as exc:
        print(f"not started: {exc}. Send the same command again later.")
        return False


def run_one(manifest: str, index: int) -> int:
    with open(manifest) as f:
        lines = f.readlines()
    item = json.loads(lines[index])
    if "late" in item:
        from .final_report import start_late

        late, code = start_late(item["late"])
        if late is None:
            return code
        item["run"] = asdict(late)
    r = Run(**item["run"])
    if FINAL and not decided(r):
        return 1
    if done_here(r) or submitted(r):
        print(f"skip {r.id} (finished)")
    elif not train(r, from_main=item.get("from_main", False)):
        return 1
    export_results([r])
    return 0


# ---- CLI --------------------------------------------------------------------------------
def show(runs: List[Run]) -> None:
    counts: Dict[str, int] = {}
    for r in runs:
        st = state(r)
        counts[st] = counts.get(st, 0) + 1
        print(f"{r.id:42s} {st}{'  (LLM)' if r.uses_llm else ''}")
    llm = sum(r.uses_llm for r in runs)
    summary = ", ".join(f"{v} {k}" for k, v in counts.items())
    print(f"{len(runs)} runs ({llm} LLM): {summary}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("map", help="M1, M2, M3 or M4; or 'one' inside a Slurm task")
    p.add_argument("--stage", choices=STAGES)
    p.add_argument(
        "--submit", action="store_true", help="send the unfinished runs to Slurm"
    )
    p.add_argument(
        "--test-only", action="store_true", help="ask Slurm to validate the job only"
    )
    p.add_argument(
        "--export",
        action="store_true",
        help="copy finished runs from sweep_runs/ to results/",
    )
    p.add_argument("--manifest")
    p.add_argument("--index", type=int)
    p.add_argument(
        "--continue",
        dest="from_main",
        action="store_true",
        help=f"longer budget: continue the finished {ITERS_MAIN}-call runs in this clone "
        "from their checkpoints instead of training from scratch",
    )
    p.add_argument("--run", help="run one run by id (or glob) here, in the foreground")
    p.add_argument(
        "--again", action="store_true", help="--run: train it even if it is in results/"
    )
    a = p.parse_args(argv)

    if a.from_main and (FINAL or not LONGER):
        p.error("--continue needs a longer budget: use python -m sweep.spec500")
    if a.map == "one":
        if a.manifest is None or a.index is None:
            p.error("one needs --manifest and --index")
        return run_one(a.manifest, a.index)
    if a.map not in MAPS:
        p.error("the map must be M1, M2, M3 or M4")
    if a.run:
        runs = [r for r in all_runs() if fnmatch.fnmatchcase(r.id, a.run)]
        if not runs:
            p.error(f"no run matches {a.run}")
        ok = all(
            train(r, from_main=a.from_main)
            for r in runs
            if a.again or state(r) in ("pending", "started")
        )
        return 0 if ok else 1
    if a.export:
        if FINAL:  # also when the later steps are not decided yet
            mine = [r for r in all_runs() if r.map == a.map]
        else:
            mine = [r for st in STAGES for r in stage_runs(a.map, st)]
        export_results(mine)
        return 0
    if FINAL and (a.submit or a.test_only):
        from .final_runs import main_interval

        main_interval()  # refuses while the pilot is open
        if a.stage is None:
            submit_everything(a.map, a.test_only)
            return 0
    if FINAL and a.stage is None:
        show(list({r.id: r for r in decided_all(a.map)}.values()))
        return 0
    if a.stage is None:
        p.error("give --stage (one of " + ", ".join(STAGES) + ")")
    runs = stage_runs(a.map, a.stage)
    if not runs:
        print(f"{a.map} has no runs in {a.stage}")
        return 0
    show(runs)
    if LONGER:
        n = sum(can_continue(r) for r in runs)
        print(f"{ITERS} calls; {n} runs can be continued here (--continue)")
    if a.submit or a.test_only:
        submit_stage(a.map, a.stage, runs, test_only=a.test_only, from_main=a.from_main)
    return 0


if __name__ == "__main__":
    sys.exit(main())
