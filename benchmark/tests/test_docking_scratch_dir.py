"""Where the docking oracle puts its scratch, and what happens when it cannot.

Pins the fix for the defect job 432161 hit on gpu08, where every one of the eleven
receptors failed to initialize with::

    Error initializing 7uyt: [Errno 13] Permission denied: '/tmp/tmp/1796844660.6822'
    Oracle service ready: 0 targets initialized

Two separate faults, pinned separately below.

1. ``_make_temp_dir`` read ``os.environ.get("OUT_DIR", "/tmp")`` and built
   ``<base>/tmp/<timestamp>/tmp<i>``. With ``OUT_DIR`` unset that is the FIXED path
   ``/tmp/tmp`` under a world-writable root, so the first account on a node to create it
   owns it and every other account gets ``EACCES`` for the life of the node. Nothing in
   the repo noticed because every launcher exports ``OUT_DIR`` for its *runner* and the
   oracle picks the same variable up by accident -- so the default was exercised for the
   first time by a probe that has no runner.

2. ``oracle_app.initialize_oracles`` swallows a per-target failure on purpose, but when
   EVERY target failed it served anyway, and ``/health`` answered 200 because it reports
   the process rather than the receptors. The probe drove that oracle and recorded 160
   HTTP 400s per load point as timing data -- 14,311 calls/s from an oracle holding
   nothing.

CPU-only and fast. No receptor files and no OpenBabel are needed: ``_make_temp_dir`` is
exercised on an instance built with ``__new__``, which is the only part of ``__init__``
under test here.
"""

from __future__ import annotations

import os
import pathlib
import stat

import pytest

pytest.importorskip("numpy")

from benchmark.docking_oracle import docking as dk


def _scratch(**env):
    """Call `_make_temp_dir` with exactly `env` set, on an uninitialized oracle."""
    oracle = dk.DockingOracle.__new__(dk.DockingOracle)
    saved = {k: os.environ.get(k) for k in ("OUT_DIR", "DOCKING_TMP_DIR")}
    try:
        for k in saved:
            os.environ.pop(k, None)
        for k, v in env.items():
            os.environ[k] = v
        return oracle._make_temp_dir()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------ the default
def test_default_scratch_is_not_a_fixed_path_under_a_shared_root():
    """The regression test proper: no OUT_DIR must NOT mean /tmp/tmp.

    Fails against the pre-fix code, which returned `/tmp/tmp/<t>/tmp0` here.
    """
    got = pathlib.Path(_scratch()).resolve()
    shared = pathlib.Path(os.environ.get("TMPDIR", "/tmp")).resolve() / "tmp"
    assert not str(got).startswith(str(shared)), (
        f"scratch landed at {got}, under the fixed shared path {shared}. Any other "
        "account on the node can own that directory and lock this one out -- which is "
        "exactly what happened on gpu08 in job 432161."
    )


def test_default_scratch_is_private_and_writable():
    got = pathlib.Path(_scratch())
    assert got.is_dir()
    mode = stat.S_IMODE(got.stat().st_mode)
    assert mode == 0o700, f"expected a 0700 private directory, got {mode:#o}"
    probe = got / "ligand_0_0.mol"
    probe.write_text("x")
    assert probe.read_text() == "x"


def test_two_oracles_do_not_share_a_default_scratch_directory():
    assert _scratch() != _scratch()


# ------------------------------------------------------------------ OUT_DIR honoured
def test_out_dir_still_places_scratch_beside_the_run(tmp_path):
    """The path every launcher takes must be unchanged by the fix."""
    out = tmp_path / "results"
    out.mkdir()
    got = pathlib.Path(_scratch(OUT_DIR=str(out)))
    assert got.is_dir()
    assert str(got).startswith(str(out / "tmp"))


def test_docking_tmp_dir_overrides_out_dir(tmp_path):
    override = tmp_path / "override"
    out = tmp_path / "results"
    out.mkdir()
    got = _scratch(OUT_DIR=str(out), DOCKING_TMP_DIR=str(override))
    assert pathlib.Path(got) == override
    assert override.is_dir()


# ------------------------------------------------------------------ loud failure
def test_unwritable_out_dir_names_the_variables_that_control_it(tmp_path):
    """A bare PermissionError on a path the caller never chose is the thing to avoid."""
    out = tmp_path / "locked"
    out.mkdir()
    out.chmod(0o500)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            _scratch(OUT_DIR=str(out))
    finally:
        out.chmod(0o700)
    message = str(excinfo.value)
    assert "OUT_DIR" in message
    assert "DOCKING_TMP_DIR" in message
    assert str(out) in message


# ------------------------------------------------------------------ the empty oracle
def test_an_oracle_with_no_receptors_refuses_to_serve(monkeypatch):
    """`initialize_oracles` must raise when every target fails, not serve an empty app.

    Fails against the pre-fix code, which returned normally and let /health answer 200.
    """
    flask = pytest.importorskip("flask")  # noqa: F841
    from benchmark.docking_oracle import oracle_app

    def always_fails(target, exhaustiveness=None):
        raise PermissionError(f"[Errno 13] Permission denied: '/tmp/tmp/x' ({target})")

    monkeypatch.setattr(oracle_app, "DockingOracle", always_fails)
    monkeypatch.setattr(oracle_app, "oracles", {})

    with pytest.raises(RuntimeError) as excinfo:
        oracle_app.initialize_oracles()

    message = str(excinfo.value)
    assert "0 of" in message
    assert "OUT_DIR" in message, "the error should point at the usual cause"


def test_a_partial_failure_is_reported_rather_than_hidden(monkeypatch):
    """One bad receptor must not deny the others -- but /health must say so."""
    pytest.importorskip("flask")
    from benchmark.docking_oracle import oracle_app

    class _Stub:
        # /health reports `exhaustiveness` per loaded target, so a bare object() makes the
        # endpoint raise AttributeError and the test fail for a reason it is not about.
        exhaustiveness = 1

    def fails_for_one(target, exhaustiveness=None):
        if target == oracle_app.TARGETS[0]:
            raise RuntimeError("receptor file missing")
        return _Stub()

    monkeypatch.setattr(oracle_app, "DockingOracle", fails_for_one)
    monkeypatch.setattr(oracle_app, "oracles", {})

    oracle_app.initialize_oracles()

    assert oracle_app.TARGETS[0] in oracle_app.init_failures
    with oracle_app.app.test_client() as client:
        body = client.get("/health").get_json()
    assert body["status"] == "degraded"
    assert oracle_app.TARGETS[0] in body["failed_targets"]
