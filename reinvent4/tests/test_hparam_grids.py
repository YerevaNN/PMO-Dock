"""The sweep grids must expand into configs REINVENT4 will actually accept.

`test_configs_validate.py` validates the four *shipped* configs. Nothing validated what
`expand_hparams()` produces from them, and that is where a sweep fails: a grid axis names
a key, `set_nested_value()` creates it whether or not upstream declares it, and
`ReinventConfig(extra="forbid")` then aborts every job in the sweep at launch. That is a
whole queued grid lost to a typo, discovered one job at a time.

Three of these tests are schema checks. The fourth is not: `test_no_grid_sweeps_sample_strategy`
pins a *research* decision, not a structural one, and would pass the schema happily.
"""

from __future__ import annotations

import json
import os

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REINVENT4_DIR = os.path.join(PROJECT_ROOT, "reinvent4")
CONFIG_DIR = os.path.join(REINVENT4_DIR, "configs")

# Every config this package ships. All drive the de novo `.reinvent` RNN.
CONFIGS = ["hit.json", "spec.json", "lead_reinvent.json"]

# (grid file, the base config it is applied to)
GRIDS = [
    ("hit/hparams.yaml", "hit.json"),
    ("spec/hparams.yaml", "spec.json"),
    ("lead/rnn_hparams.yaml", "lead_reinvent.json"),
]

LEAD_BUDGET = 1000


def load_config(name: str) -> dict:
    with open(os.path.join(CONFIG_DIR, name), "r", encoding="utf-8") as fh:
        return json.load(fh)


def expand(grid: str, config: str) -> list[dict]:
    from reinvent4.runner_common import expand_hparams

    return expand_hparams(load_config(config), os.path.join(REINVENT4_DIR, grid))


# --- decisions, not schema ------------------------------------------------------------


@pytest.mark.parametrize("grid,config", GRIDS)
def test_no_grid_sweeps_sample_strategy(grid, config):
    """`sample_strategy` must never be a grid axis, in any grid, for any mode.

    `setup_sampler.py:63` sets the beam width to `batch_size` and beam search is
    deterministic, so a `beamsearch` arm would return the same molecules for every seed.
    The seed-to-seed spread this benchmark reports for its other four methods would be
    exactly zero for REINVENT4 alone, and the arm would look deceptively stable rather
    than broken. The schema permits it; this is the only thing that forbids it.
    """
    import yaml

    with open(os.path.join(REINVENT4_DIR, grid), "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    assert "sample_strategy" not in spec.get("parameters", {}), grid


@pytest.mark.parametrize("grid,config", GRIDS)
def test_filter_type_is_not_an_axis_beside_a_non_filling_bucket(grid, config):
    """`diversity_filter.type` and `bucket_size` must not both be grid axes.

    The filter types differ only in how a scaffold is computed before it is bucketed
    (`diversity_filter.py:score_scaffolds`). At a `bucket_size` equal to the oracle
    budget the bucket can never fill, so no scaffold is ever zeroed and
    IdenticalMurckoScaffold and ScaffoldSimilarity produce byte-identical runs. A full
    product of the two axes would therefore spend half the sweep re-running the same
    configuration under two names -- and on spec that half costs 14.7x what it costs on
    hit (job 500291).

    The hit/spec grids deliberately sweep `bucket_size` *instead of* `type`: whether to
    have a filter at all is the question the paper's SI (Fig. S1) puts on the table, and
    the one the old `type` axis could not ask.
    """
    import yaml

    with open(os.path.join(REINVENT4_DIR, grid), "r", encoding="utf-8") as fh:
        axes = yaml.safe_load(fh).get("diversity_filter", {}) or {}

    budget = load_config(config)["stage"][0]["scoring"]["component"][0]["PMODock"]["endpoint"][0][
        "params"
    ]["budget"]
    non_filling = [b for b in axes.get("bucket_size", []) if b >= budget]

    if non_filling and "type" in axes:
        raise AssertionError(
            f"{grid}: sweeps diversity_filter.type alongside bucket_size {non_filling}, "
            f"which cannot fill inside the {budget} budget; the type arms are duplicates"
        )


def test_lead_diversity_filter_cannot_silently_throttle():
    """The lead config's DF bucket must not be fillable inside the lead budget.

    The config declares a top-level `IdenticalMurckoScaffold` filter, which
    `run_staged_learning.py:278` honours. A lead run concentrates on one region of
    chemical space -- the region the task exists to stay in -- so at the inherited
    `bucket_size: 25` every molecule after the 25th scoring >= `minscore` gets a
    training reward of 0, for the remaining ~975 of a 1000 budget. `history.csv` is
    written pre-filter, so the *metrics* stay correct, which is precisely why this
    would not show up as a failure.

    The default is therefore a bucket as large as the budget, which can never fill.
    `bucket_size: 25` survives as a measured sweep axis, not as an inherited default.
    """
    name = "lead_reinvent.json"
    df = load_config(name)["diversity_filter"]
    assert df["bucket_size"] >= LEAD_BUDGET, (
        f"{name}: bucket_size {df['bucket_size']} can fill inside the {LEAD_BUDGET} "
        "lead budget and zero the training reward for the rest of the run"
    )


def test_no_config_sets_a_sampler_key_its_model_ignores():
    """`temperature` is read only for transformers; every config here drives an RNN.

    `setup_sampler.py:16` gates it on TRANSFORMERS, so a temperature on `.reinvent` is
    read by nobody -- and a sweep axis over it would burn arms producing identical runs.
    Likewise `setup_sampler.py:37` forces `randomize_smiles` False for transformers, so
    the flag is only meaningful here because these models are RNNs.
    """
    for name in CONFIGS:
        params = load_config(name)["parameters"]
        assert "temperature" not in params, name
        assert params["randomize_smiles"] is True, name


# --- schema: needs REINVENT4 installed -------------------------------------------------


@pytest.mark.parametrize("grid,config", GRIDS)
def test_every_grid_combination_validates(grid, config):
    """Every config the sweep would write parses as a valid ReinventConfig.

    This is the test that would have caught `parameters.temperature` or
    `diversity_filter.bucket_size` being undeclared upstream -- before a grid was queued,
    rather than after every job in it died at launch.
    """
    pytest.importorskip(
        "reinvent.validation",
        reason="REINVENT4 not installed; grid validation needs the upstream schema",
    )
    from reinvent.validation import ReinventConfig

    configs = expand(grid, config)
    assert configs, f"{grid} expanded to nothing"
    for i, cfg in enumerate(configs):
        ReinventConfig(**cfg), f"{grid} combination {i}"


@pytest.mark.parametrize(
    "grid,config,expected",
    [
        ("hit/hparams.yaml", "hit.json", 3 * 2 * 2),
        ("spec/hparams.yaml", "spec.json", 3 * 2 * 2),
        ("lead/rnn_hparams.yaml", "lead_reinvent.json", 3 * 4),
    ],
)
def test_grid_sizes_are_what_the_comments_claim(grid, config, expected):
    """A grid's combination count is a cost estimate someone schedules against.

    The header comment in each file states it; this keeps the two from drifting apart,
    which matters most for lead, whose 48 combinations are larger than its own Phase 2
    headline run.
    """
    assert len(expand(grid, config)) == expected


@pytest.mark.parametrize("grid,config", GRIDS)
def test_grid_axes_override_declared_keys(grid, config):
    """Every grid axis must name a key the base config already declares.

    `set_nested_value()` creates missing keys silently, so a misspelled axis
    (`learning_strategy.sigmaa`) produces configs that differ from the base by a key
    upstream ignores or forbids -- a sweep of identical runs, or a sweep of dead ones.
    Requiring the key to pre-exist turns both into an import-time failure here.
    """
    import yaml

    from reinvent4.runner_common import extract_hparam_combinations

    base = load_config(config)
    with open(os.path.join(REINVENT4_DIR, grid), "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)

    for path, _values in extract_hparam_combinations(spec):
        node = base
        for part in path.split("."):
            assert isinstance(node, dict) and part in node, (
                f"{grid}: axis '{path}' is not declared in {config}; "
                "set_nested_value would create it rather than override it"
            )
            node = node[part]
