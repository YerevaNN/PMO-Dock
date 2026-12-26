"""The de-novo Reinvent RNN on a lead task.

REINVENT4 appears on the leaderboard as one algorithm across hit, lead and spec, as
every other method in the benchmark does. On lead that means the constraint is carried
entirely by the reward and the lead molecule reaches the agent only through inception's
replay memory.

Two things make that wiring easy to get silently wrong, and both are pinned here:

* `parameters.smiles_file` is how a seeded generator receives an input structure. The
  Reinvent parameters section does not declare it and REINVENT4's config is
  `extra="forbid"`, so putting the lead there aborts the run -- the same class of
  failure as the `lead_smiles` double-wrap that killed all 72 warm-up runs of an early job.
* `max_steps`. A ceiling too high masks a collapsed agent; too low and the run is cut
  off before it spends its budget.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from benchmark.actives_loader import lead_seed_smiles
from reinvent4 import reinvent_lead_runner
from reinvent4.runner_common import MAX_STEPS_SLACK

BUDGET = 1000
TARGET = "parp1"
START_MOL = 0


def generate_configs(
    tmp_path, monkeypatch, config_file: str, extra_argv: list[str] | None = None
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
        tmp_path, monkeypatch, "reinvent4/configs/lead_reinvent.json"
    )

    smiles_file = cfg["inception"]["smiles_file"]
    with open(smiles_file, encoding="utf-8") as fh:
        assert fh.read().strip() == lead

    # The one shape that aborts the run before a single molecule is sampled.
    assert "smiles_file" not in cfg["parameters"]
    assert cfg["parameters"]["prior_file"] == ".reinvent"
    assert cfg["parameters"]["agent_file"] == ".reinvent"


def test_the_lead_reward_is_configured_for_the_real_lead(tmp_path, monkeypatch, lead):
    """The reward must score against the lead itself, at the run's own threshold."""
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent4/configs/lead_reinvent.json"
    )
    params = reinvent_lead_runner.pmodock_params(cfg)
    assert params["lead_smiles"] == lead
    assert params["sim_thr"] == 0.6
    assert params["budget"] == BUDGET
    assert params["target"] == TARGET


def test_reinvent_generator_takes_the_de_novo_step_slack(tmp_path, monkeypatch):
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent4/configs/lead_reinvent.json"
    )
    batch_size = cfg["parameters"]["batch_size"]
    assert cfg["stage"][-1]["max_steps"] == math.ceil(BUDGET / batch_size) * MAX_STEPS_SLACK

    # Not vacuous: the same arithmetic with a different slack gives a different ceiling,
    # so the assertion above is pinning MAX_STEPS_SLACK and not an accident of the
    # budget and batch size.
    (other,) = generate_configs(
        tmp_path / "other",
        monkeypatch,
        "reinvent4/configs/lead_reinvent.json",
        extra_argv=["--max_steps_slack", str(MAX_STEPS_SLACK + 1)],
    )
    assert other["stage"][-1]["max_steps"] != cfg["stage"][-1]["max_steps"]


def test_the_runner_never_writes_the_lead_as_model_input(tmp_path, monkeypatch, lead):
    """The contrast the inception test needs to mean anything.

    Without this, `"smiles_file" not in cfg["parameters"]` would also pass on a runner
    that had stopped writing the lead ANYWHERE -- an agent optimising a similarity
    constraint against a molecule it was never given. So assert both halves: the lead is
    on disk and recorded, and it is not wired into the model's input.
    """
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent4/configs/lead_reinvent.json"
    )
    assert "smiles_file" not in cfg["parameters"]

    # The lead IS present -- through inception, and written beside the run.
    with open(cfg["inception"]["smiles_file"], encoding="utf-8") as fh:
        assert fh.read().strip() == lead
    seed_dir = os.path.dirname(cfg["inception"]["smiles_file"])
    with open(os.path.join(seed_dir, "seed.smi"), encoding="utf-8") as fh:
        assert fh.read().strip() == lead
    assert reinvent_lead_runner.pmodock_params(cfg)["lead_smiles"] == lead

def test_max_steps_slack_override_lifts_the_ceiling_and_nothing_else(tmp_path, monkeypatch):
    """`--max_steps_slack` exists to redo runs the ceiling truncated, and must touch
    nothing but the ceiling.

    A run cut off by the ceiling has spent only part of its budget, so it is not
    comparable with one that finished. Repairing such a run means raising the ceiling
    and nothing else: if the flag silently moved the budget, the similarity threshold or
    any other field, the repaired cell would differ from the ones it is compared with
    for a second reason, which defeats the repair.
    """
    slack = 3000
    (cfg,) = generate_configs(
        tmp_path,
        monkeypatch,
        "reinvent4/configs/lead_reinvent.json",
        extra_argv=["--max_steps_slack", str(slack)],
    )
    batch_size = cfg["parameters"]["batch_size"]
    assert cfg["stage"][-1]["max_steps"] == math.ceil(BUDGET / batch_size) * slack
    assert slack != MAX_STEPS_SLACK  # the assertion above is not vacuous

    other = tmp_path / "default"
    (default_cfg,) = generate_configs(
        other, monkeypatch, "reinvent4/configs/lead_reinvent.json"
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


def test_omitting_the_flag_leaves_the_measured_default_in_place(tmp_path, monkeypatch):
    """The override must be opt-in. A default that drifted to the raised ceiling would
    turn the budget guard into a walltime guard for every future sweep."""
    (cfg,) = generate_configs(
        tmp_path, monkeypatch, "reinvent4/configs/lead_reinvent.json"
    )
    assert cfg["stage"][-1]["max_steps"] == (
        math.ceil(BUDGET / cfg["parameters"]["batch_size"]) * MAX_STEPS_SLACK
    )
