"""The de-novo Reinvent RNN on a lead task.

`--generator reinvent` exists so the leaderboard can offer one REINVENT4 entry that is
the SAME algorithm on hit, lead and spec, the way Saturn and every other method in the
benchmark already is. The lead constraint is then carried entirely by the reward, and the
lead molecule reaches the agent only through inception's replay memory.

Two things make that wiring easy to get silently wrong, and both are pinned here:

* `parameters.smiles_file` is the Mol2Mol/LibInvent input. The Reinvent parameters
  section does not declare it and REINVENT4's config is `extra="forbid"`, so putting the
  lead there aborts the run -- the same class of failure as the `lead_smiles` double-wrap
  that killed all 72 warm-up runs of job 426165.
* `max_steps`. The seeded generators need SEEDED_MAX_STEPS_SLACK because they revisit
  their own analogues; a de-novo RNN does not. Carrying the seeded slack over would mask
  a collapsed agent for 200x longer than the hit sweep allows.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from benchmark.actives_loader import lead_seed_smiles
from reinvent4 import reinvent_lead_runner
from reinvent4.runner_common import MAX_STEPS_SLACK, SEEDED_MAX_STEPS_SLACK

BUDGET = 1000
TARGET = "parp1"
START_MOL = 0


def generate_configs(
    tmp_path, monkeypatch, generator: str, config_file: str, extra_argv: list[str] | None = None
) -> list[dict]:
    """Drive the real runner and return every config.json it wrote.

    Deliberately end-to-end over the runner's own main(): a test that rebuilt the config
    the way the runner does would pass while the runner was wrong.
    """
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("DOCKING_VINA_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(reinvent_lead_runner, "run_all", lambda jobs, max_workers=None: 0)
    # The runs never happen, so there is no history.csv to count rows in.
    monkeypatch.setattr(reinvent_lead_runner, "check_budget_spent", lambda path, budget: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "reinvent_lead_runner.py",
            "--config_file", config_file,
            "--generator", generator,
            "--oracle_name", TARGET,
            "--start_mol_idx", str(START_MOL),
            "--seeds", "0",
            "--max_oracle_calls", str(BUDGET),
        ]
        + (extra_argv or []),
    )
    reinvent_lead_runner.main()

    written = []
    for root, _dirs, files in os.walk(tmp_path):
        if "config.json" in files:
            with open(os.path.join(root, "config.json"), encoding="utf-8") as fh:
                written.append(json.load(fh))
    assert written, "the runner wrote no config"
    return written


@pytest.fixture
def lead() -> str:
    return lead_seed_smiles(TARGET, START_MOL)


def test_reinvent_generator_feeds_the_lead_through_inception_only(tmp_path, monkeypatch, lead):
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent", "reinvent4/configs/lead_reinvent.json"
    )

    smiles_file = cfg["inception"]["smiles_file"]
    with open(smiles_file, encoding="utf-8") as fh:
        assert fh.read().strip() == lead

    # The one shape that aborts the run before a single molecule is sampled.
    assert "smiles_file" not in cfg["parameters"]
    assert cfg["parameters"]["prior_file"] == ".reinvent"
    assert cfg["parameters"]["agent_file"] == ".reinvent"


def test_reinvent_generator_scores_the_same_lead_reward_as_mol2mol(tmp_path, monkeypatch, lead):
    """The point of the variant: same task, same 0-1 reward, different generator."""
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent", "reinvent4/configs/lead_reinvent.json"
    )
    params = reinvent_lead_runner.pmodock_params(cfg)
    assert params["lead_smiles"] == lead
    assert params["sim_thr"] == 0.6
    assert params["budget"] == BUDGET
    assert params["target"] == TARGET


def test_reinvent_generator_takes_the_de_novo_step_slack(tmp_path, monkeypatch):
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent", "reinvent4/configs/lead_reinvent.json"
    )
    batch_size = cfg["parameters"]["batch_size"]
    assert cfg["stage"][-1]["max_steps"] == math.ceil(BUDGET / batch_size) * MAX_STEPS_SLACK
    assert MAX_STEPS_SLACK != SEEDED_MAX_STEPS_SLACK  # the assertion above is not vacuous


def test_mol2mol_still_feeds_the_lead_as_model_input(tmp_path, monkeypatch, lead):
    """The contrast case. Without it the test above would pass on a runner that had
    stopped writing `parameters.smiles_file` for every generator."""
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "mol2mol", "reinvent4/configs/lead_m2m.json"
    )
    with open(cfg["parameters"]["smiles_file"], encoding="utf-8") as fh:
        assert fh.read().strip() == lead
    assert "inception" not in cfg
    assert cfg["stage"][-1]["max_steps"] == (
        math.ceil(BUDGET / cfg["parameters"]["batch_size"]) * SEEDED_MAX_STEPS_SLACK
    )


def test_max_steps_slack_override_lifts_the_ceiling_and_nothing_else(tmp_path, monkeypatch):
    """`--max_steps_slack` exists to redo runs the ceiling truncated, and must touch
    nothing but the ceiling.

    21.2 % of the Mol2Mol lead validation grid stopped short of its budget on the step
    ceiling rather than on walltime or a crash (jobs 453185 / 461750 / 461916, audited in
    job 474346). reinvent4/slurm/lead_rerun_truncated.slurm redoes the affordable third
    of them with the ceiling raised. If the flag silently changed the budget, the
    similarity threshold or anything else, the repaired cells would not be comparable
    with the 702 that finished first time -- which is the entire point of repairing them.
    """
    slack = 3000
    (cfg,) = generate_configs(
        tmp_path,
        monkeypatch,
        "mol2mol",
        "reinvent4/configs/lead_m2m.json",
        extra_argv=["--max_steps_slack", str(slack)],
    )
    batch_size = cfg["parameters"]["batch_size"]
    assert cfg["stage"][-1]["max_steps"] == math.ceil(BUDGET / batch_size) * slack
    assert slack != SEEDED_MAX_STEPS_SLACK  # the assertion above is not vacuous

    other = tmp_path / "default"
    (default_cfg,) = generate_configs(
        other, monkeypatch, "mol2mol", "reinvent4/configs/lead_m2m.json"
    )

    def differing_leaves(a, b, path=""):
        """Every dotted path at which the two configs disagree, leaves only.

        A key-level comparison is too coarse here: `scoring`, `parameters` and `stage`
        each hold a run-specific output path several levels down, so all three differ
        between any two invocations and a key-level check would have to wave them
        through wholesale -- taking a changed budget or similarity threshold with them.
        """
        if isinstance(a, dict) and isinstance(b, dict):
            out = []
            for key in set(a) | set(b):
                out += differing_leaves(a.get(key), b.get(key), f"{path}.{key}" if path else key)
            return out
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            out = []
            for i, (x, y) in enumerate(zip(a, b)):
                out += differing_leaves(x, y, f"{path}[{i}]")
            return out
        return [] if a == b else [(path, a, b)]

    unexplained = [
        (path, a, b)
        for path, a, b in differing_leaves(cfg, default_cfg)
        # A leaf that is just this invocation's own output path under its own tmp_path.
        if not (isinstance(a, str) and isinstance(b, str)
                and str(tmp_path) in a and str(other) in b)
        # ... and the round-robin device index, which is positional, not configured.
        and path != "device"
    ]
    assert len(unexplained) == 1, unexplained
    (path, raised, default), = unexplained
    assert path == f"stage[{len(cfg['stage']) - 1}].max_steps", path
    assert raised > default, (raised, default)


def test_omitting_the_flag_leaves_the_seeded_default_in_place(tmp_path, monkeypatch):
    """The override must be opt-in. A default that drifted to the raised ceiling would
    turn the budget guard into a walltime guard for every future sweep."""
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "mol2mol", "reinvent4/configs/lead_m2m.json"
    )
    assert cfg["stage"][-1]["max_steps"] == (
        math.ceil(BUDGET / cfg["parameters"]["batch_size"]) * SEEDED_MAX_STEPS_SLACK
    )
