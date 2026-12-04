"""The on-disk layout of a run is an interface, not an implementation detail.

Every analysis of a finished sweep globs these paths, every report cites them, and the
`exp-N` numbering is what a reader uses to match a directory back to a grid combination.
Nothing tested any of it, which is how `get_log_dir` came to emit a directory named
literally `-hparam` for over a year without anyone's test going red.
"""

from __future__ import annotations

import os

import pytest

from benchmark.experiment_utils import get_log_dir


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    return tmp_path


def rel(path: str, root) -> list[str]:
    return os.path.relpath(path, str(root)).split(os.sep)


def test_sweep_suffix_lands_on_the_date_not_its_own_directory(out_dir):
    """`.../hit/<date>-hparam/exp-0`, never `.../hit/<date>/exp-0/-hparam`.

    Every runner in this repo calls get_log_dir with `model_name=` and no `task_type`,
    which the legacy remap turns into the task type while blanking `model_name`. The
    old tail of `f"{model_name}{suffix}"` was therefore always just the suffix, so a
    sweep got a path component that was a bare dash-word.
    """
    parts = rel(get_log_dir(method="reinvent4", model_name="hit", suffix="-hparam"), out_dir)

    assert parts[0] == "reinvent4"
    assert parts[1] == "hit"
    assert parts[2].endswith("-hparam"), parts
    assert parts[3] == "exp-0", parts
    assert len(parts) == 4, f"no extra path component may follow exp-N: {parts}"
    assert "-hparam" not in parts[3:], parts


def test_plain_run_has_no_suffix_anywhere(out_dir):
    parts = rel(get_log_dir(method="reinvent4", model_name="hit"), out_dir)
    assert len(parts) == 4 and parts[3] == "exp-0", parts
    assert not parts[2].endswith("-"), parts


def test_sweeps_and_plain_runs_do_not_share_an_exp_counter(out_dir):
    """A sweep's exp-3 means a grid combination; a plain run's exp-3 means the 4th run.

    They live in different date directories now, so each numbering starts at zero and
    neither can renumber the other.
    """
    sweep = get_log_dir(method="reinvent4", model_name="hit", suffix="-hparam")
    os.makedirs(sweep, exist_ok=True)
    plain = get_log_dir(method="reinvent4", model_name="hit")
    os.makedirs(plain, exist_ok=True)

    assert rel(sweep, out_dir)[3] == "exp-0"
    assert rel(plain, out_dir)[3] == "exp-0"
    assert sweep != plain


def test_exp_numbering_still_increments_within_one_mode(out_dir):
    first = get_log_dir(method="reinvent4", model_name="hit", suffix="-hparam")
    os.makedirs(first, exist_ok=True)
    second = get_log_dir(method="reinvent4", model_name="hit", suffix="-hparam")
    assert rel(first, out_dir)[3] == "exp-0"
    assert rel(second, out_dir)[3] == "exp-1"


def test_explicit_model_name_still_gets_its_own_component(out_dir):
    """The documented contract survives: an explicit task_type keeps model_name as a tail.

    No runner in this repo does this today -- all nine call sites rely on the legacy
    remap -- but the signature promises it, and a method with several checkpoints would
    need it.
    """
    parts = rel(
        get_log_dir(
            method="genetic", model_name="chemlactica-125m", task_type="hit", suffix="-hparam"
        ),
        out_dir,
    )
    assert parts[1] == "hit"
    assert parts[2].endswith("-hparam")
    assert parts[3] == "exp-0"
    assert parts[4] == "chemlactica-125m", parts


@pytest.mark.parametrize(
    "method,model_name",
    [
        ("reinvent4", "hit"),
        ("reinvent4", "lead"),
        ("saturn", "hit"),
        ("genetic-genmol", "hit"),
        ("genetic_gfn", "hit"),
        ("genetic", "hit"),
    ],
)
def test_no_path_component_is_empty_or_a_bare_suffix(out_dir, method, model_name):
    """Guards the whole shape for every method's real call signature."""
    for suffix in ("", "-hparam"):
        path = get_log_dir(method=method, model_name=model_name, suffix=suffix)
        for part in rel(path, out_dir):
            assert part, f"empty path component in {path}"
            assert not part.startswith("-"), f"component {part!r} is a bare suffix in {path}"
