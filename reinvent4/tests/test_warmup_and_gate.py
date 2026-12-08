"""The two lead mechanisms: the pre-docking similarity gate and the free warm-up stage.

Both change what a run spends its oracle budget on, which is the one thing in this repo
that must never drift silently. The gate must block WITHOUT spending budget; the warm-up
must spend NO budget at all and must optimize the SAME similarity the task scores.

The last point is the subtle one and has its own test: REINVENT4's ``TanimotoSimilarity``
defaults to radius 3 with count and feature fingerprints, while the benchmark's reward and
metric use binary ECFP4 folded to 2048 bits. Warming the agent toward a different metric
than the task scores would look exactly like "the warm-up does nothing".

Run with:  PYTHONPATH=$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins pytest reinvent4/tests
"""

from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for path in (PROJECT_ROOT, os.path.join(PROJECT_ROOT, "reinvent4"),
             os.path.join(PROJECT_ROOT, "reinvent4", "plugins")):
    if path not in sys.path:
        sys.path.insert(0, path)

from reinvent_plugins.components import comp_pmodock  # noqa: E402
from reinvent_plugins.components.comp_pmodock import PMODock  # noqa: E402
from runner_common import (  # noqa: E402
    WARMUP_KEY,
    apply_warmup_stage,
    expand_hparams,
    pmodock_params,
    set_budget,
)

CONFIG_DIR = os.path.join(PROJECT_ROOT, "reinvent4", "configs")
SCREEN_GRID = os.path.join(PROJECT_ROOT, "reinvent4", "lead", "screen_hparams.yaml")

# A lead and two neighbourhoods around it. The "far" molecules are deliberately nothing
# like the lead, so no plausible fingerprint choice puts them above 0.4.
LEAD = "c1ccc(cc1)C(=O)Nc1ccccc1"          # benzanilide
NEAR = ["c1ccc(cc1)C(=O)Nc1ccc(C)cc1", "c1ccc(cc1)C(=O)Nc1ccc(Cl)cc1"]
FAR = ["CCO", "CCCCCCCCCC", "C1CCCCC1"]


class FakeDockingClient:
    instances: list["FakeDockingClient"] = []

    def __init__(self, url, target, *args, **kwargs):
        self.target = target
        self.seen: list[str] = []
        FakeDockingClient.instances.append(self)

    def predict(self, smiles_list, seed=0, raw_affinities=False):
        self.seen.extend(smiles_list)
        return [-8.5] * len(smiles_list)


@pytest.fixture(autouse=True)
def fake_docking(monkeypatch):
    FakeDockingClient.instances = []
    monkeypatch.setattr(comp_pmodock, "DockingOracleClient", FakeDockingClient)


def make_component(tmp_path, budget=100, **overrides):
    kwargs = dict(
        target=["parp1"],
        budget=[budget],
        history_path=[str(tmp_path / "history.csv")],
        reward_type=["geam"],
        lead_smiles=[overrides.get("lead_smiles", LEAD)],
        sim_thr=[overrides.get("sim_thr", 0.6)],
        oracle_url=["http://fake-oracle:5050"],
        vina_seed=[0],
    )
    # OMITTED, not passed as None: the field is `List[float] = None`, and pydantic
    # rejects an explicit None. This is also how a config that does not mention
    # dock_gate reaches the component, so the default path is the one tested here.
    if "dock_gate" in overrides:
        kwargs["dock_gate"] = [overrides["dock_gate"]]
    return PMODock(comp_pmodock.Parameters(**kwargs))


def history_rows(component) -> list[str]:
    with open(component.history_path, "r", encoding="utf-8") as fh:
        return [line for line in fh.read().splitlines()[1:] if line]


# ---- the gate ----------------------------------------------------------------------


def test_gate_is_off_by_default_and_every_molecule_is_docked(tmp_path):
    """The default MUST preserve current behaviour, or every existing config changes."""
    component = make_component(tmp_path)
    assert component.dock_gate == 0.0

    component(NEAR + FAR)
    assert component.calls == len(NEAR) + len(FAR)
    assert len(FakeDockingClient.instances[0].seen) == len(NEAR) + len(FAR)


def test_gated_molecules_are_never_sent_to_the_oracle(tmp_path):
    component = make_component(tmp_path, dock_gate=0.4)

    component(NEAR + FAR)

    docked = FakeDockingClient.instances[0].seen
    assert len(docked) == len(NEAR), f"expected only the near molecules to dock, got {docked}"
    for smiles in FAR:
        assert all(smiles not in d for d in docked)


def test_gated_molecules_cost_no_budget_and_no_history_row(tmp_path):
    """The whole point: the budget is defined over molecules actually docked."""
    component = make_component(tmp_path, dock_gate=0.4)

    component(NEAR + FAR)

    assert component.calls == len(NEAR)
    assert len(history_rows(component)) == len(NEAR)


def test_gated_molecules_score_zero_not_nan(tmp_path):
    """0.0 is a real training signal ("too far"); NaN is masked out of the update."""
    component = make_component(tmp_path, dock_gate=0.4)

    results = component(FAR + NEAR)
    scores = np.asarray(results.scores[0], dtype=float)

    assert np.all(scores[: len(FAR)] == 0.0), scores
    assert not np.any(np.isnan(scores[len(FAR) :])), scores


def test_gate_stats_are_written_beside_the_history(tmp_path):
    """Without this a low-call-rate gated run is indistinguishable from a stalled one."""
    component = make_component(tmp_path, dock_gate=0.4)
    component(NEAR + FAR)

    with open(tmp_path / "gate_stats.json", "r", encoding="utf-8") as fh:
        stats = json.load(fh)

    assert stats["dock_gate"] == 0.4
    assert stats["blocked"] == len(FAR)
    assert stats["seen"] == len(NEAR) + len(FAR)
    assert stats["oracle_calls"] == len(NEAR)


def test_gate_above_one_or_below_zero_is_refused(tmp_path):
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            make_component(tmp_path, dock_gate=bad)


# ---- the warm-up stage -------------------------------------------------------------


def lead_config(**warmup) -> dict:
    with open(os.path.join(CONFIG_DIR, "lead_m2m.json"), "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    pmodock_params(cfg)["history_path"] = "/tmp/pmodock-test/history.csv"
    if warmup:
        cfg[WARMUP_KEY] = warmup
    return cfg


def test_warmup_key_is_always_stripped():
    """REINVENT4's config is extra="forbid"; a leaked key aborts the run."""
    for spec in ({}, {"enabled": False}, {"enabled": True}):
        cfg = lead_config(**spec)
        apply_warmup_stage(cfg, LEAD)
        assert WARMUP_KEY not in cfg


def test_warmup_disabled_leaves_a_single_stage():
    cfg = lead_config(enabled=False)
    before = copy.deepcopy(cfg["stage"])
    apply_warmup_stage(cfg, LEAD)
    assert cfg["stage"] == before


def test_warmup_enabled_prepends_a_similarity_only_stage():
    cfg = lead_config(enabled=True)
    apply_warmup_stage(cfg, LEAD)

    assert len(cfg["stage"]) == 2
    warmup, scoring = cfg["stage"]

    components = warmup["scoring"]["component"]
    assert len(components) == 1 and "LeadSimilarity" in components[0]
    # No oracle anywhere in the warm-up: that is what makes it free.
    assert "PMODock" not in json.dumps(warmup)
    assert "PMODock" in scoring["scoring"]["component"][0]


def test_warmup_pins_the_fingerprint_and_the_termination_band():
    cfg = lead_config(enabled=True)
    apply_warmup_stage(cfg, LEAD)
    warmup = cfg["stage"][0]

    params = warmup["scoring"]["component"][0]["LeadSimilarity"]["endpoint"][0]["params"]
    # A PLAIN STRING. REINVENT4 wraps endpoint params itself -- see
    # test_warmup_scoring_survives_reinvent4s_own_param_collection below, which is the
    # test this one is NOT: asserting [LEAD] here is what let the double-wrap ship.
    assert params["lead_smiles"] == LEAD

    assert warmup["termination"] == "simple"
    assert warmup["max_score"] == 0.65
    # The schema default is 50, which would make the band unreachable for a short warm-up.
    assert warmup["min_steps"] == 5
    assert warmup["max_steps"] == 300


def test_warmup_forces_purge_so_it_cannot_prefill_the_diversity_filter():
    cfg = lead_config(enabled=True)
    assert cfg["parameters"]["purge_memories"] is False
    apply_warmup_stage(cfg, LEAD)
    assert cfg["parameters"]["purge_memories"] is True


def test_warmup_needs_a_lead():
    with pytest.raises(ValueError):
        apply_warmup_stage(lead_config(enabled=True), "")


# ---- the helpers the warm-up breaks if they assume one stage -----------------------


def test_pmodock_params_finds_the_scoring_stage_behind_a_warmup():
    cfg = lead_config(enabled=True)
    apply_warmup_stage(cfg, LEAD)
    assert pmodock_params(cfg)["target"] == "parp1"


def test_set_budget_survives_a_warmup_stage_and_bounds_the_last_one():
    cfg = lead_config(enabled=True)
    apply_warmup_stage(cfg, LEAD)
    set_budget(cfg, 1000, steps_slack=200)

    assert pmodock_params(cfg)["budget"] == 1000
    # max_steps belongs to the SCORING stage; the warm-up keeps its own cap.
    # ceil(1000/64) * 200 = 3200.
    assert cfg["stage"][-1]["max_steps"] == 3200
    assert cfg["stage"][0]["max_steps"] == 300


# ---- the grid ----------------------------------------------------------------------


def test_screen_grid_is_eight_points_and_exp_zero_is_the_baseline():
    with open(os.path.join(CONFIG_DIR, "lead_m2m.json"), "r", encoding="utf-8") as fh:
        base = json.load(fh)
    configs = expand_hparams(base, SCREEN_GRID)

    assert len(configs) == 8

    def resolve(cfg):
        pmodock_params(cfg)["history_path"] = "/tmp/pmodock-test/history.csv"
        spec = apply_warmup_stage(cfg, LEAD)
        return spec["enabled"], pmodock_params(cfg)["dock_gate"], cfg["diversity_filter"]["bucket_size"]

    resolved = [resolve(c) for c in configs]

    # exp = 4*warmup + 2*gate + bucket, so exp-0 must be the shipped configuration.
    assert resolved[0] == (False, 0.0, 1000)
    assert resolved[7] == (True, 0.4, 25)
    assert len(set(resolved)) == 8, "grid points must be distinct"


# ---- the one that needs upstream installed -----------------------------------------


def benchmark_similarity(smiles_list) -> np.ndarray:
    """The similarity comp_pmodock computes, recomputed independently here."""
    from rdkit import Chem

    lead_fp = Chem.AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(LEAD), 2, 2048)
    fps = [
        Chem.AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
        for s in smiles_list
    ]
    return np.asarray(
        Chem.AllChem.DataStructs.BulkTanimotoSimilarity(lead_fp, fps), dtype=float
    )


def test_warmup_similarity_matches_the_metric_the_task_scores():
    """The warm-up must climb the SAME hill the reward and the leaderboard measure.

    If the warm-up optimized a different similarity, a null result from the warm-up arm
    would mean nothing -- it would be indistinguishable from "the warm-up was pointed at
    the wrong target". This is the test that makes that arm interpretable.
    """
    from reinvent_plugins.components.comp_lead_similarity import LeadSimilarity, Parameters

    component = LeadSimilarity(Parameters(lead_smiles=[LEAD]))
    ours = np.asarray(component(NEAR + FAR).scores[0], dtype=float)

    np.testing.assert_allclose(ours, benchmark_similarity(NEAR + FAR), atol=1e-12)


def test_upstream_tanimoto_component_is_NOT_interchangeable_with_ours():
    """Pins the measured reason `LeadSimilarity` exists, so nobody 'simplifies' it away.

    REINVENT4's TanimotoSimilarity returns unfolded fingerprints even at radius 2 with
    neither counts nor features; the benchmark folds to 2048 bits. They agree where
    molecules are genuinely similar and disagree in the near-zero tail, where folding
    collisions manufacture similarity out of nothing. Measured on job 500441.
    """
    similarity = pytest.importorskip(
        "reinvent_plugins.components.RDKit.comp_similarity",
        reason="REINVENT4 not installed",
    )

    params = similarity.Parameters(
        smiles=[[LEAD]], radius=[2], use_counts=[False], use_features=[False]
    )
    upstream = np.asarray(similarity.TanimotoSimilarity(params)(NEAR + FAR).scores[0], dtype=float)
    ours = benchmark_similarity(NEAR + FAR)

    # Identical where it matters -- the near molecules, above any gate or band we use.
    np.testing.assert_allclose(upstream[: len(NEAR)], ours[: len(NEAR)], atol=1e-6)
    # And genuinely different in the tail, which is why we do not use upstream.
    assert not np.allclose(upstream, ours, atol=1e-6)


def test_generated_warmup_config_validates_against_upstream():
    pytest.importorskip("reinvent.validation", reason="REINVENT4 not installed")
    from reinvent.validation import ReinventConfig

    cfg = lead_config(enabled=True)
    set_budget(cfg, 1000, steps_slack=200)
    apply_warmup_stage(cfg, LEAD)
    ReinventConfig(**cfg)


def test_warmup_scoring_survives_reinvent4s_own_param_collection():
    """Build the warm-up stage the way REINVENT4 does, not the way we hope it does.

    REGRESSION, job 426165. Every other test in this file constructs a component by
    calling ``Parameters(lead_smiles=[LEAD])`` directly, which skips the one step that
    was broken: ``reinvent.scoring.config.collect_params`` appends ONE ENTRY PER ENDPOINT
    into a list per key, so a scalar in the config arrives at the component as the
    ``List[str]`` its ``Parameters`` declares. ``apply_warmup_stage`` passed a list, it
    arrived as ``[[str]]``, and pydantic rejected it with

        lead_smiles.0  Input should be a valid string  [input_type=list]

    All 72 runs of the mechanism screen's warm-up half died on that, three minutes in,
    while the suite stayed green. Going through ``get_components`` is what closes the gap.
    """
    from reinvent.scoring.config import get_components

    cfg = lead_config(enabled=True)
    apply_warmup_stage(cfg, LEAD)
    warmup_components = cfg["stage"][0]["scoring"]["component"]

    components = get_components(warmup_components)
    assert len(components.scorers) == 1
    _names, component, _transforms, _weights = components.scorers[0].params
    # comp_lead_similarity reads params.lead_smiles[0]; the string must survive intact.
    assert component.lead_smiles == LEAD


def test_both_lead_components_are_handed_the_lead_the_same_way():
    """The warm-up and the scoring stage must agree on the shape of ``lead_smiles``.

    They are written in different files -- ``runner_common.apply_warmup_stage`` and
    ``reinvent_lead_runner`` via ``pmodock_params`` -- and both feed components whose
    ``Parameters`` declare ``List[str]`` and read ``[0]``. One passing a scalar and the
    other a list is exactly the divergence that broke the screen, and nothing but this
    test couples them.
    """
    cfg = lead_config(enabled=True)
    pmodock_params(cfg)["lead_smiles"] = LEAD
    apply_warmup_stage(cfg, LEAD)

    warmup_value = (cfg["stage"][0]["scoring"]["component"][0]["LeadSimilarity"]
                    ["endpoint"][0]["params"]["lead_smiles"])
    scoring_value = pmodock_params(cfg)["lead_smiles"]

    assert warmup_value == scoring_value == LEAD
    assert not isinstance(warmup_value, list)
