"""Shared plumbing for the REINVENT4 runners.

Mirrors the conventions established by ``saturn/saturn_hit_runner.py`` so that REINVENT4
experiments land in the same directory layout and accept the same CLI flags.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REINVENT4_DIR = os.path.join(PROJECT_ROOT, "reinvent4")
PLUGIN_DIR = os.path.join(REINVENT4_DIR, "plugins")

# Safety net only: the PMODock component is what actually ends a run, once the oracle
# budget is spent. This bounds the stage in case the agent collapses onto molecules that
# are all cached or invalid and therefore never consume budget.
#
# The slack is the number of sampled batches allowed per batch of *budget*. 20 means a run
# may sample 20x more molecules than its budget before being cut off, which is generous
# for a de-novo generator: the hit sweep's 108 runs all reached their full 3000 calls
# inside it.
MAX_STEPS_SLACK = 20

# Seeded generators need far more, and this is measured, not guessed. Mol2Mol samples
# analogues of ONE start molecule, so it revisits the same molecules constantly and a
# cached molecule costs a step without costing budget. Job 500401 screened all six lead
# validation tasks at budget 1000, batch 32 (max_steps = 640) and EVERY run hit the step
# ceiling having spent only part of its budget:
#
#     task                 unique molecules   unique/step   steps needed for 1000
#     parp1 mol 0                       543         0.848                    1178
#     parp1 mol 1                       194         0.303                    3298
#     fa7   mol 0                       409         0.639                    1564
#     fa7   mol 1                       517         0.808                    1237
#     5ht1b mol 0                       320         0.500                    2000
#     5ht1b mol 1                       164         0.256                    3902
#
# Runs at 16-54% of their intended budget, varying 3.3x between tasks. That is not a
# tuning detail: a sweep would have compared configurations at different effective
# budgets, and `temperature` and `distance_threshold` -- two of the grid's axes -- are
# precisely the knobs that change the duplication rate, so the confound would have
# tracked the thing being measured. 200 covers the worst case (122) with margin; the real
# stop is still BudgetExhausted, and SLURM walltime is the real runaway guard.
SEEDED_MAX_STEPS_SLACK = 200


def extract_hparam_combinations(hparam_config: dict) -> list[tuple[str, list]]:
    """Flatten a nested hparam spec into ``[(dotted.path[idx], [values...]), ...]``."""

    def _extract(obj: Any, prefix: str = "", result: list | None = None) -> list:
        if result is None:
            result = []
        if isinstance(obj, dict):
            for key, value in obj.items():
                path = f"{prefix}.{key}" if prefix else key
                if isinstance(value, list) and value:
                    if not isinstance(value[0], dict):
                        result.append((path, value))
                    else:
                        for i, item in enumerate(value):
                            _extract(item, f"{path}[{i}]", result)
                elif isinstance(value, dict):
                    _extract(value, path, result)
                else:
                    result.append((path, [value]))
        return result

    return _extract(hparam_config)


def set_nested_value(config: dict, path: str, value: Any) -> None:
    """Set ``config`` at a dotted path with optional ``[i]`` list indices."""
    parts = []
    for key, idx in re.findall(r"(\w+)|\[(\d+)\]", path):
        parts.append(("index", int(idx)) if idx else ("key", key))

    current = config
    for i, (kind, val) in enumerate(parts[:-1]):
        nxt_is_index = i + 1 < len(parts) and parts[i + 1][0] == "index"
        if kind == "key":
            if val not in current:
                current[val] = [] if nxt_is_index else {}
            current = current[val]
        else:
            while len(current) <= val:
                current.append([] if nxt_is_index else {})
            current = current[val]

    kind, val = parts[-1]
    if kind == "index":
        while len(current) <= val:
            current.append({})
        current[val] = value
    else:
        current[val] = value


def expand_hparams(base_config: dict, hparam_path: str) -> list[dict]:
    with open(hparam_path, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)

    pairs = extract_hparam_combinations(spec)
    paths = [p for p, _ in pairs]
    value_lists = [v for _, v in pairs]

    configs = []
    for combo in itertools.product(*value_lists):
        cfg = copy.deepcopy(base_config)
        for path, value in zip(paths, combo):
            set_nested_value(cfg, path, value)
        configs.append(cfg)
    return configs


def pmodock_params(config: dict) -> dict:
    """Return the mutable PMODock endpoint params dict of the scoring stage.

    Searches for the stage that actually carries PMODock rather than assuming stage 0.
    Lead runs may prepend a similarity-only warm-up stage (see ``apply_warmup_stage``),
    which scores no oracle calls and has no PMODock component at all.
    """
    for stage in config["stage"]:
        for component in stage["scoring"]["component"]:
            if "PMODock" in component:
                return component["PMODock"]["endpoint"][0]["params"]
    raise KeyError("no PMODock component in any stage of this config")


def set_budget(config: dict, budget: int, *, steps_slack: int = MAX_STEPS_SLACK) -> None:
    """Set the oracle budget and bound ``max_steps`` as a safety net.

    ``steps_slack`` is how many sampled batches a run may spend per batch of budget before
    the stage is cut off. Pass ``SEEDED_MAX_STEPS_SLACK`` for Mol2Mol and the other seeded
    generators, whose duplication rate makes the default bind long before the budget does
    -- see that constant for the measurement.
    """
    for stage in config["stage"]:
        for component in stage["scoring"]["component"]:
            # A warm-up stage scores on similarity alone and has no budget to set.
            for endpoint in component.get("PMODock", {}).get("endpoint", []):
                endpoint["params"]["budget"] = budget
    batch_size = max(1, int(config["parameters"].get("batch_size", 64)))
    config["stage"][-1]["max_steps"] = math.ceil(budget / batch_size) * steps_slack


# Reserved key carrying the warm-up spec through `expand_hparams`. REINVENT4's own
# GlobalConfig is `extra="forbid"`, so this MUST be removed before the config is written;
# `apply_warmup_stage` pops it. The warm-up is still fully recorded in config.json -- as
# the extra stage it becomes, which is better provenance than a flag.
WARMUP_KEY = "_warmup"

WARMUP_DEFAULTS = {
    "enabled": False,
    # Mean batch Tanimoto to the lead at which the warm-up has done its job. Above the
    # 0.6 task threshold with margin, below the point where the agent has collapsed onto
    # the lead itself (which is the argmax of a similarity-only objective).
    "max_score": 0.65,
    # NOT the schema default of 50: SimpleTerminator cannot fire below min_steps, so 50
    # would make the band condition dead for the whole plausible length of the warm-up.
    "min_steps": 5,
    # Safety net only. Unmeasured -- no sampling-only step rate exists yet.
    "max_steps": 300,
}


def apply_warmup_stage(config: dict, lead_smiles: str) -> dict:
    """Prepend a similarity-only warm-up stage, and strip the spec key.

    The warm-up scores on Tanimoto similarity to the lead ALONE. It therefore spends no
    oracle budget -- the benchmark counts one call per distinct molecule sent to the
    docking service -- while moving the agent's output distribution into the lead's
    neighbourhood before the budgeted stage begins. Returns the resolved spec so the
    caller can record it; call AFTER `set_budget`, which assumes the last stage is the
    scoring one.

    Scoring uses our own `LeadSimilarity`, NOT REINVENT4's `TanimotoSimilarity`. Even
    asked for radius 2 without counts or features, upstream returns unfolded fingerprints
    and disagrees with the benchmark's 2048-bit folded ECFP4 in the near-zero tail
    (measured, job 500441; see comp_lead_similarity.py). Warming the agent toward a
    similarity the task does not score would be a silent null result.
    """
    spec = {**WARMUP_DEFAULTS, **(config.pop(WARMUP_KEY, None) or {})}
    if not spec["enabled"]:
        return spec
    if not lead_smiles:
        raise ValueError("the warm-up stage scores similarity to a lead; none was given")

    # A global diversity filter is shared across stages and, with purge_memories false,
    # its memories are RETAINED between them (run_staged_learning.py:274-285). The
    # warm-up drives the agent straight into the lead's own Murcko scaffold, so it would
    # fill that bucket and hand the scoring stage a filter that is already full -- the
    # warm-up arms would be crippled by construction rather than by the mechanism under
    # test. Purging is a no-op for the single-stage arms, so this costs the comparison
    # nothing.
    config["parameters"]["purge_memories"] = True

    seed_dir = os.path.dirname(os.path.abspath(pmodock_params(config)["history_path"]))
    config["stage"].insert(
        0,
        {
            "chkpt_file": os.path.join(seed_dir, "warmup.chkpt"),
            "termination": "simple",
            "max_score": float(spec["max_score"]),
            "min_steps": int(spec["min_steps"]),
            "max_steps": int(spec["max_steps"]),
            "scoring": {
                "type": "arithmetic_mean",
                "component": [
                    {
                        "LeadSimilarity": {
                            "endpoint": [
                                {
                                    "name": "sim_to_lead",
                                    "weight": 1.0,
                                    # A PLAIN STRING, not [lead_smiles]. REINVENT4
                                    # collects endpoint params itself:
                                    # scoring/config.py:collect_params appends one entry
                                    # per endpoint, so a scalar here arrives at the
                                    # component as the [str] its Parameters declares.
                                    # Passing a list meant it arrived as [[str]] and
                                    # pydantic rejected every warm-up config -- all 72
                                    # runs of job 426165's warm-up half died in three
                                    # minutes. reinvent_lead_runner.py:250 hands PMODock
                                    # the same scalar for the same reason.
                                    "params": {"lead_smiles": lead_smiles},
                                }
                            ]
                        }
                    }
                ],
            },
        },
    )
    return spec


def check_budget_spent(history_csv: str, budget: int) -> str | None:
    """Return a complaint if a finished run did not spend its whole oracle budget.

    A run that stops early is not a slow run, it is a DIFFERENT EXPERIMENT: its metric is
    computed over fewer oracle calls than the benchmark specifies, and against arms that
    did spend their budget it is not comparable. Job 500401 produced six such runs without
    a single error -- every one exited 0 -- which is why this is checked rather than
    assumed.
    """
    if not os.path.exists(history_csv):
        return f"{history_csv}: missing"
    with open(history_csv, encoding="utf-8") as fh:
        rows = max(0, sum(1 for _ in fh) - 1)
    if rows == budget:
        return None
    return (
        f"{history_csv}: {rows} oracle calls, expected {budget} "
        f"({100.0 * rows / budget:.0f}% of budget). The run stopped before its budget was "
        f"spent -- most likely max_steps bound first; see SEEDED_MAX_STEPS_SLACK."
    )


def infer_n_gpus(explicit: int | None) -> int:
    if explicit is not None:
        return max(1, int(explicit))
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        return 1
    return max(1, len([p for p in cvd.split(",") if p.strip()]))


def round_robin_device(i: int, n_gpus: int) -> str:
    return f"cuda:{i % max(1, n_gpus)}"


def write_config(config: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
    return path


def run_one(cfg_path: str, seed: int) -> int:
    """Run a single REINVENT4 job at a given seed.

    Launched through ``reinvent4.reinvent_launch`` rather than ``reinvent.Reinvent``:
    REINVENT4 v4.5.11's own ``--seed`` is inert, and the config key that would feed it is
    rejected by ``ReinventConfig(extra="forbid")``. See that module for the details.
    """
    env = os.environ.copy()
    pythonpath = [PLUGIN_DIR, PROJECT_ROOT]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    # set_seed() assigns PYTHONHASHSEED too, but does it after the interpreter has already
    # started, where it has no effect. Setting it on the child's environment makes it real.
    env["PYTHONHASHSEED"] = str(seed)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "reinvent4.reinvent_launch",
            "--seed",
            str(seed),
            os.path.abspath(cfg_path),
        ],
        cwd=os.path.dirname(os.path.abspath(cfg_path)),
        env=env,
    )
    proc.wait()
    return proc.returncode


def run_all(
    jobs: list[tuple[str, int]], max_workers: int | None = None, stagger: int = 10
) -> int:
    """Run every (config, seed) job. Returns the number that failed."""
    job_start = time.time()
    if max_workers is None:
        max_workers = min(len(jobs), 5)

    logging.info("Starting %d REINVENT4 jobs with %d parallel workers", len(jobs), max_workers)

    def _run(cfg_path: str, seed: int):
        try:
            rc = run_one(cfg_path, seed)
            if rc == 0:
                return cfg_path, None
            logging.error("%s: exit code %s", cfg_path, rc)
            return cfg_path, f"Exit code: {rc}"
        except Exception as exc:  # noqa: BLE001 - one failed job must not kill the sweep
            logging.error("%s: %s", cfg_path, exc)
            return cfg_path, str(exc)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i, (cfg_path, seed) in enumerate(jobs):
            if i > 0:
                time.sleep(stagger)
            futures[executor.submit(_run, cfg_path, seed)] = cfg_path
        for future in as_completed(futures):
            results.append(future.result())

    successful = sum(1 for _, err in results if err is None)
    failed = len(results) - successful
    logging.info(
        "Complete: %d successful, %d failed (%.1fmin)",
        successful,
        failed,
        (time.time() - job_start) / 60,
    )
    # Returned, not swallowed: a sweep in which every job died must not look like a green
    # SLURM job with no results.
    return failed
