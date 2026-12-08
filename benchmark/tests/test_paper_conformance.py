"""Every constant the PMO-Dock paper fixes, pinned against the paper.

Source: arXiv:2610.19011. Quotes below are from the paper's own text, read from the
article HTML with the MathML annotations stripped -- see the note on exhaustiveness.

**Why this file exists.** On 2026-12-05 a subagent's text extraction of the paper's HTML
reported that hit and lead dock at "exhaustiveness 11" while this oracle used 1, and that
claim was repeated to the user as a finding that invalidated the hit sweep. It was false.
The HTML renders every number twice -- once as MathML presentation markup, once as a TeX
``<annotation>`` -- so naive tag-stripping turns "exhaustiveness 1" into "11" and
"exhaustiveness 8" into "88". The raw markup reads:

    with low exhaustiveness ( 1</mn
    score computed at exhaustiveness 1
    scores from three independent runs at exhaustiveness 8

and Appendix H.1 is titled "Limited scoring-function precision at exhaustiveness 1",
with Table 1 comparing "Hit rate (ex = 1)" against "Hit rate (ex = 8)".

The oracle was correct all along. These tests exist so that the next person to wonder
gets an answer from the suite in five seconds instead of re-deriving it from a PDF, and
so that a change to any of these constants has to be deliberate.
"""

from __future__ import annotations

import pytest

from benchmark.docking_oracle.docking import (
    ANTITARGET_RECEPTORS,
    DEFAULT_ANTITARGET_DOCK_REPEATS,
    DEFAULT_HIT_EXHAUSTIVENESS,
    DEFAULT_SPEC_EXHAUSTIVENESS,
    default_exhaustiveness,
)
from benchmark.spec_tasks import SPEC_TARGET_RECEPTOR, SPEC_TASK_CONSTRAINTS
from benchmark.splits import (
    HIT_BUDGET,
    HIT_SEEDS,
    LEAD_BUDGET,
    LEAD_SEEDS,
    SPEC_BUDGET,
    SPEC_SEEDS,
)
from benchmark.tasks import HIT_DOCKING_THRESHOLDS, lead_constraints, task_name2constraints


# --------------------------------------------------------------------------- docking
def test_hit_and_lead_dock_at_exhaustiveness_one():
    """'score computed at exhaustiveness 1'. NOT 11 -- see this module's docstring."""
    assert DEFAULT_HIT_EXHAUSTIVENESS == 1
    for target in HIT_DOCKING_THRESHOLDS:
        assert default_exhaustiveness(target) == 1, target


def test_specificity_docks_three_times_at_exhaustiveness_eight():
    """'three independent runs at exhaustiveness 8' -- replication, not higher exhaustiveness.

    The paper chose this deliberately: 3xex8 'produced more stable results than a single
    run with exhaustiveness 16', and is 'much cheaper than three runs at exhaustiveness 16'.
    """
    assert DEFAULT_SPEC_EXHAUSTIVENESS == 8
    assert DEFAULT_ANTITARGET_DOCK_REPEATS == 3
    assert default_exhaustiveness(SPEC_TARGET_RECEPTOR) == 8
    for antitarget in ANTITARGET_RECEPTORS:
        assert default_exhaustiveness(antitarget) == 8, antitarget


# --------------------------------------------------------------------------- budgets
def test_oracle_budgets():
    """B = 3000 for hit and specificity, B = 1000 for lead."""
    assert HIT_BUDGET == 3000
    assert SPEC_BUDGET == 3000
    assert LEAD_BUDGET == 1000


# --------------------------------------------------------------------------- seeds
# ADDED 2026-12-06. This file claimed to pin "every constant the paper fixes", but it had
# no seed-count assertion, and that gap is how reinvent4's hit validation sweep came to
# run three seeds against the paper's ten (jobs 500294/500310/500367/500382). The suite
# passed the whole time. A budget test without a seed test checks half of "B calls x S
# seeds".
def test_seed_counts():
    """Ten seeds for hit, three for lead and specificity.

    Section 2.1: "We run each algorithm with ten random seeds and report the average
    metric." Sections 2.2 and 2.3 say "three random seeds" in the same position.

    Read where the sentence sits: it closes each task's *definition*, beside the oracle
    budget, not the evaluation section. The paper nowhere licenses a smaller seed count
    for tuning -- Appendix I.1 says only that sweeps were "independent ... on every
    validation task" and leaves the per-run protocol to section 2. Appendix E.1's
    |S| = 10 / |S| = 3 restates the same counts for the bootstrap.
    """
    assert HIT_SEEDS == tuple(range(10))
    assert LEAD_SEEDS == (0, 1, 2)
    assert SPEC_SEEDS == (0, 1, 2)


def test_sweep_scripts_default_to_the_paper_seed_count():
    """The grid sweep is a run of the task, so it carries the task's seed count.

    Pinned at the submission layer because that is where it broke: the Python constants
    were right and the `#SBATCH` script's own default was three.
    """
    import pathlib
    import re

    script = pathlib.Path(__file__).resolve().parents[2] / "reinvent4/slurm/sweep_array.slurm"
    text = script.read_text()
    defaults = dict(re.findall(r'^\s*(hit|spec)\)\s+.*SEEDS="([^"]+)"', text, re.M))
    assert defaults, f"no per-task SEEDS default found in {script}"
    assert tuple(int(s) for s in defaults["hit"].split()) == HIT_SEEDS
    assert tuple(int(s) for s in defaults["spec"].split()) == SPEC_SEEDS


# ------------------------------------------------------- per-task defaults, all scripts
# The test above reads ONE hard-coded path. That closed the hole for one file, not for
# the class: `genetic_chemllama/slurm/run_genetic_vllm.slurm` carried SEEDS="1 2 3 4 5"
# and a 3000-call budget for every category, and no test looked at it. The three below
# cover every launcher in the repo and the helper they are supposed to use.
@pytest.mark.parametrize(
    "task_name,seeds,budget",
    [
        ("hit.parp1", HIT_SEEDS, HIT_BUDGET),
        ("hit.braf", HIT_SEEDS, HIT_BUDGET),
        ("lead.jak2_06_0", LEAD_SEEDS, LEAD_BUDGET),
        ("lead.sim_06", LEAD_SEEDS, LEAD_BUDGET),
        ("spec.6nzp_7uyt", SPEC_SEEDS, SPEC_BUDGET),
    ],
)
def test_task_defaults_match_the_paper(task_name, seeds, budget):
    from benchmark.splits import task_budget, task_seeds

    assert task_seeds(task_name) == seeds
    assert task_budget(task_name) == budget


@pytest.mark.parametrize("bad", ["typo.parp1", "noprefix", "", "hit", ".parp1"])
def test_task_defaults_refuse_unknown_names(bad):
    """A launcher that mistypes the task must stop, not fall back to a default."""
    from benchmark.splits import task_seeds

    with pytest.raises(ValueError):
        task_seeds(bad)


def _slurm_scripts():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    return sorted(p for p in root.rglob("*.slurm") if ".git" not in p.parts)


def _shell_launchers():
    """Every `.slurm` plus every `.sh`.

    The first version of the scan below globbed `*.slurm` only, and so walked straight
    past `genetic_gfn/multi_objective/submit_lead_task_slurm.sh` -- a `#SBATCH` array
    submitter that happens to carry a `.sh` suffix, and that ran lead at `SEEDS=(1 2 3
    4 5)`. Extension is not a filing system; scan both.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    return sorted(
        p
        for p in list(root.rglob("*.slurm")) + list(root.rglob("*.sh"))
        if ".git" not in p.parts
    )


# Scripts whose hand-written seed list is deliberate and documented in the script itself.
# A new entry needs a comment in the script saying why; it is not a place to park a bug.
_SEED_LITERAL_EXEMPT = {
    # Phase 1 parp1-only pilot, kept as the record of jobs 500294/500310. Marked
    # SUPERSEDED in the script; the sweep of record is sweep_array.slurm.
    "reinvent4/slurm/hit_sweep.slurm",
    # Single-seed smoke test: a shape check, not a measurement.
    "reinvent4/slurm/smoke.slurm",
}


def test_no_launcher_hardcodes_a_non_paper_seed_list():
    """Every seed literal in a shell launcher must be a paper seed tuple.

    This is the generalisation of `test_sweep_scripts_default_to_the_paper_seed_count`,
    which only ever read one path.
    """
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2]
    allowed = {HIT_SEEDS, LEAD_SEEDS, SPEC_SEEDS}
    offenders = []

    patterns = (
        # `--seeds 0 1 2` (literals only; `--seeds $SEEDS` is the good path)
        r"--seeds\s+((?:\d+\s+)*\d+)\s*\\?\s*$",
        # `SEEDS="${SEEDS:-1 2 3 4 5}"`
        r'SEEDS="\$\{SEEDS:-((?:\d+\s+)*\d+)\}"',
        # `SEEDS=(1 2 3 4 5)` -- a bash array, as used by genetic_gfn's array submitter
        r"^\s*SEEDS=\(\s*((?:\d+\s+)*\d+)\s*\)",
    )

    for script in _shell_launchers():
        rel = script.relative_to(root).as_posix()
        if rel in _SEED_LITERAL_EXEMPT:
            continue
        for line in script.read_text().splitlines():
            if line.lstrip().startswith("#"):
                continue
            for pattern in patterns:
                m = re.search(pattern, line, re.M)
                if m and tuple(int(s) for s in m.group(1).split()) not in allowed:
                    offenders.append(f"{rel}: {line.strip()}")

    assert not offenders, "launchers with a seed list the paper does not license:\n" + "\n".join(
        offenders
    )


def test_no_slurm_script_comments_inside_a_line_continuation():
    """A `#` line inside a `\\`-continuation chain silently truncates the command.

    Found in `reinvent4/slurm/hit_sweep.slurm`, where a SUPERSEDED note placed between
    `--oracle_name parp1 \\` and `--seeds 0 1 2 \\` meant the runner was invoked with no
    seeds, no budget and no oracle URL, and `--seeds 0 1 2 ...` then ran as a command of
    its own. `bash -n` reports no error, so only a check like this one catches it.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    offenders = []

    for script in _shell_launchers():
        prev = ""
        for lineno, line in enumerate(script.read_text().splitlines(), 1):
            continued = prev.rstrip().endswith("\\")
            # A comment chain (`# ... \` followed by `# ...`) is prose, not a command.
            if continued and line.lstrip().startswith("#") and not prev.lstrip().startswith("#"):
                offenders.append(f"{script.relative_to(root).as_posix()}:{lineno}: {line.strip()}")
            prev = line

    assert not offenders, "comment inside a line-continuation chain (truncates the command):\n" + "\n".join(
        offenders
    )


# ------------------------------------------------------------------------ thresholds
@pytest.mark.parametrize(
    "target,s_min",
    [("parp1", 10.0), ("fa7", 8.50), ("5ht1b", 8.7845), ("braf", 10.30), ("jak2", 9.10)],
)
def test_per_target_docking_floors(target, s_min):
    """Appendix I.2.1: s_min(PARP1)=10.0, s_min(FA7)=8.50, s_min(5HT1B)=8.7845,
    s_min(BRAF)=10.30, s_min(JAK2)=9.10."""
    assert HIT_DOCKING_THRESHOLDS[target][0] == pytest.approx(s_min)


# ------------------------------------------------------------------- constraint sets
@pytest.mark.parametrize("target", sorted(HIT_DOCKING_THRESHOLDS))
def test_hit_constraints(target):
    """H = 1 iff QED in [0.5, 1.0] and SA in [1.0, 5.0] and s >= s_min."""
    c = task_name2constraints(f"hit.{target}")
    assert c["qed_score"][0] == pytest.approx(0.50)
    assert c["sa_score"] == pytest.approx([1.00, 5.00])
    assert c["docking_score"][0] == pytest.approx(HIT_DOCKING_THRESHOLDS[target][0])


@pytest.mark.parametrize("target", sorted(HIT_DOCKING_THRESHOLDS))
def test_lead_constraints_include_the_docking_floor(target):
    """H = 1 iff QED in [0.6, 1.0] and SA in [1.0, 4.0] and s >= s_min and sim >= 0.6.

    The docking floor is one of FOUR hard constraints, not the free objective. This is
    the distinction that `genetic_chemllama/utils/compute_metrics.py` gets wrong -- its
    lead entries carry similarity, QED and SAS and no docking floor -- and the reason
    `task_name2constraints('lead.sim_06')` is documented as returning tier-only keys.
    Scoring a lead run without the floor reads 89.67% where the truth is 0.00%.
    """
    c = lead_constraints(target, "06")
    assert c["qed_score"] == pytest.approx([0.60, 1.00])
    assert c["sa_score"] == pytest.approx([1.00, 4.00])
    assert c["similarity_score"][0] == pytest.approx(0.60)
    assert c["docking_score"][0] == pytest.approx(HIT_DOCKING_THRESHOLDS[target][0])


def test_spec_constraints():
    """H = 1 iff QED in [0.4, 1.0] and SA in [1.0, 4.0] and s(6NZP) >= s_ref = 10.67.

    Appendix I.2.2: s_ref is the QuickVina score of Deucravacitinib (BMS-986165) against
    TYK2 JH2. Note the QED floor is 0.4 here, against hit's 0.5 and lead's 0.6.
    """
    assert SPEC_TASK_CONSTRAINTS["qed_score"] == pytest.approx([0.40, 1.00])
    assert SPEC_TASK_CONSTRAINTS["sa_score"] == pytest.approx([1.00, 4.00])
    assert SPEC_TASK_CONSTRAINTS["docking_score"][0] == pytest.approx(10.67)
    assert SPEC_TASK_CONSTRAINTS["antitarget_docking_score"][0] == pytest.approx(0.00)


def test_spec_target_and_antitargets():
    """6NZP (TYK2 JH2) on target; five off-target pockets."""
    assert SPEC_TARGET_RECEPTOR == "6nzp"
    assert ANTITARGET_RECEPTORS == frozenset({"7uyt", "4l00", "5ut5", "5khw", "7uyw"})


# ----------------------------------------------------------------------- the metrics
def test_lead_metric_is_top_one():
    """'The reported score is the highest docking score among generated molecules that
    satisfy every constraint in H' -- a max, so k = 1."""
    import inspect

    from benchmark.metrics.task_metrics import metric_lead_topk_mean

    assert inspect.signature(metric_lead_topk_mean).parameters["k"].default == 1


def test_spec_metric_k_is_ten_and_this_is_a_known_tension():
    """Pins k=10, which the repo declares to be the leaderboard convention.

    `task_metrics.py` states: "Paper / leaderboard reporting uses k=10 (mean top-10
    margin) with oracle budget B=3000." The paper's section 2.3 formal objective is a
    MAX over the budget of L(x)H(x), i.e. top-1, while its Figure 19 plots "mean top-10
    specificity score (delta)".

    So the formal objective and the reported statistic differ, and the repo follows the
    reported statistic. This test does not assert which is right -- it fixes the current
    behaviour so that a change is deliberate and reviewed, because this constant alone
    decides every specificity number that reaches the leaderboard.
    """
    import inspect

    from benchmark.metrics.task_metrics import metric_spec_margin_topk_mean

    assert inspect.signature(metric_spec_margin_topk_mean).parameters["k"].default == 10


# ------------------------------------------------- Python submitters' argparse defaults
# The shell scanners above cannot see a Python submitter. `genetic_gfn`'s lead beta sweep
# defaulted to `--max_oracle_calls 3000` and `--seeds list(range(10))`: a 3x lead budget
# (section 2.2 fixes 1000) at ten seeds where lead takes three, so a default invocation
# spent ten times the protocol's oracle calls and produced scores comparable with
# nothing. Parsed rather than imported, so an optional dependency (submitit) cannot turn
# this into a skip.
_SUBMITTER_CATEGORIES = {
    "genetic_gfn/multi_objective/submit_lead_task_beta_sweep_submitit.py": "lead",
    # A specificity sweep despite the bare name: `--objectives qed,sa,<target>` with
    # `--anti_target`, and `--target` defaults to 6nzp.
    "genetic_gfn/multi_objective/submit_beta_sweep_submitit.py": "spec",
    "genmol/genmol_lead_runner.py": "lead",
    "genmol/scripts/exps/lead/run.py": "lead",
    "genmol/scripts/exps/hit/run.py": "hit",
}


def _argparse_defaults(path, wanted):
    """``{'--seeds': <ast>, ...}`` for the add_argument calls naming `wanted` options."""
    import ast

    out = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = node.args[0].value
        if name not in wanted:
            continue
        for kw in node.keywords:
            if kw.arg == "default":
                out[name] = kw.value
    return out


@pytest.mark.parametrize("rel,category", sorted(_SUBMITTER_CATEGORIES.items()))
def test_submitter_defaults_match_the_paper(rel, category):
    import ast
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / rel
    if not path.exists():  # pragma: no cover - the map is maintained by hand
        pytest.fail(f"{rel} is in _SUBMITTER_CATEGORIES but does not exist")

    seeds = {"hit": HIT_SEEDS, "lead": LEAD_SEEDS, "spec": SPEC_SEEDS}[category]
    budget = {"hit": HIT_BUDGET, "lead": LEAD_BUDGET, "spec": SPEC_BUDGET}[category]
    defaults = _argparse_defaults(path, {"--seeds", "--max_oracle_calls"})

    if "--max_oracle_calls" in defaults:
        node = defaults["--max_oracle_calls"]
        # A literal must equal the paper's budget; a name is assumed to be the constant
        # imported from benchmark.splits, which the import check below pins.
        if isinstance(node, ast.Constant):
            assert node.value == budget, (
                f"{rel}: --max_oracle_calls defaults to {node.value}, but {category} "
                f"tasks have a budget of {budget}"
            )

    if "--seeds" in defaults:
        node = defaults["--seeds"]
        literal = None
        if isinstance(node, ast.List) and all(isinstance(e, ast.Constant) for e in node.elts):
            literal = tuple(e.value for e in node.elts)
        if literal is not None:
            assert literal == seeds, (
                f"{rel}: --seeds defaults to {literal}, but {category} tasks use {seeds}"
            )


def test_genetic_gfn_lead_submitter_takes_its_defaults_from_splits():
    """Pin the import, since the test above lets a NAME through unchecked."""
    import pathlib

    rel = "genetic_gfn/multi_objective/submit_lead_task_beta_sweep_submitit.py"
    text = (pathlib.Path(__file__).resolve().parents[2] / rel).read_text()
    assert "from benchmark.splits import LEAD_BUDGET, LEAD_SEEDS" in text
    assert "default=LEAD_BUDGET" in text
    assert "default=list(LEAD_SEEDS)" in text


def test_genetic_gfn_beta_sweep_takes_its_defaults_from_splits():
    """Same pin for the specificity beta sweep."""
    import pathlib

    rel = "genetic_gfn/multi_objective/submit_beta_sweep_submitit.py"
    text = (pathlib.Path(__file__).resolve().parents[2] / rel).read_text()
    assert "from benchmark.splits import SPEC_BUDGET, SPEC_SEEDS" in text
    assert "default=SPEC_BUDGET" in text
    assert "default=list(SPEC_SEEDS)" in text
    # The dead constant that made a specificity sweep read as a lead one.
    assert "LEAD_SMILES =" not in text


def test_unported_launcher_refuses_to_run():
    """`submit_lead_task_slurm.sh` must not be runnable until it is tied to a machine.

    It has no `#SBATCH --partition=` line, so SLURM would place it on the default
    partition -- forbidden on both of our machines. The guard is the thing standing
    between that and a job running somewhere it should not, so pin it.
    """
    import pathlib

    rel = "genetic_gfn/multi_objective/submit_lead_task_slurm.sh"
    path = pathlib.Path(__file__).resolve().parents[2] / rel
    text = path.read_text()

    # A real directive only -- `#SBATCH` at column zero. The guard's own prose mentions
    # `#SBATCH --partition=` in a comment, which is not a directive and must not match.
    import re

    assert not re.search(r"^#SBATCH\s+--partition=", text, re.M), (
        f"{rel} now names a partition; delete the ALLOWED_PARTITIONS guard's "
        "'unported' branch and this test, and fill the list in instead"
    )
    assert "ALLOWED_PARTITIONS=()" in text, f"{rel} lost its unported guard"


# --------------------------------------------------------------- machine portability
# Every reinvent4 launcher used to carry arubani's paths as its own defaults, so moving
# to a second machine meant editing a dozen script bodies with a silent wrong answer
# (wrong conda env, results written somewhere unintended) as the failure mode. The
# bodies are now machine-neutral and one profile per machine holds the paths; these
# tests keep them that way. See reports/2026-12-04-arubani-port/11-porting-the-experiments.md.
_MACHINE_PATHS = ("/nfs/dgx", "/mnt/weka", "$HOME/miniforge3", "$HOME/projects")

# The `#SBATCH` block is exempt by necessity: SLURM reads those directives before any
# shell runs, so they cannot read a profile. `preflight.sh` checks them instead.
def _code_lines(path):
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        yield lineno, line


def _reinvent4_launchers():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    return sorted((root / "reinvent4" / "slurm").glob("*.slurm"))


def test_launcher_bodies_name_no_machine_specific_path():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    offenders = []
    for script in _reinvent4_launchers():
        for lineno, line in _code_lines(script):
            for needle in _MACHINE_PATHS:
                if needle in line:
                    rel = script.relative_to(root).as_posix()
                    offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, (
        "machine-specific paths in launcher bodies; they belong in "
        "reinvent4/slurm/machines/<name>.env:\n" + "\n".join(offenders)
    )


def test_every_launcher_sources_the_machine_profile():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    missing = [
        s.relative_to(root).as_posix()
        for s in _reinvent4_launchers()
        if 'source "$PROJECT_ROOT/reinvent4/slurm/_machine.sh"' not in s.read_text()
    ]
    assert not missing, "launchers not reading the machine profile:\n" + "\n".join(missing)


def test_machine_profiles_set_every_required_key():
    """A profile missing a key fails at run time, inside a queued job. Catch it here."""
    import pathlib

    required = ("PMO_SCRATCH_ROOT", "PMO_ORACLE_PY", "PMO_ALLOWED_PARTITIONS", "PMO_LOG_ROOT")
    root = pathlib.Path(__file__).resolve().parents[2]
    machines = root / "reinvent4" / "slurm" / "machines"

    profiles = sorted(machines.glob("*.env"))
    assert profiles, f"no machine profiles in {machines}"
    assert (machines / "template.env").exists(), "the template profile is gone"

    for profile in profiles:
        text = profile.read_text()
        for key in required:
            assert f"{key}=" in text, f"{profile.name} does not set {key}"


def test_the_template_profile_holds_no_real_paths():
    """Copying the template must not quietly inherit another machine's filesystem."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    text = (root / "reinvent4" / "slurm" / "machines" / "template.env").read_text()
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("#") or "=" not in line:
            continue
        for needle in _MACHINE_PATHS:
            assert needle not in line, (
                f"template.env:{lineno} carries a real path ({needle}): {line.strip()}"
            )
