"""Guards on the two-configuration similarity comparison.

The lead leaderboard metric cannot separate configurations -- they tie exactly -- so the
lead row was picked on mean similarity drift. This tool is how that pick gets checked on
the held-out tasks, which makes its two refusals load-bearing: a comparison over
different task sets, and a comparison that silently reads the wrong split.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

TOOL = os.path.join(REPO, "reinvent4", "tools", "compare_lead_similarity.py")


def _stats(mean, sd=0.02, mx=0.3, n=3000, n06=0):
    return {"mean": mean, "sd": sd, "max": mx, "n": n, "n_ge_06": n06, "n_ge_04": 0}


def _figures(tmp_path, name, by_task, split="test", other_split=None):
    doc = {"splits": {split: {"by_task": by_task}}}
    if other_split:
        doc["splits"][other_split[0]] = {"by_task": other_split[1]}
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def _invoke(*args):
    return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, cwd=REPO)


def test_arms_over_different_tasks_are_refused(tmp_path):
    """A mean over a different set of tasks is not a comparison with its neighbour."""
    a = _figures(tmp_path, "a.json", {"braf:0": _stats(0.11), "jak2:0": _stats(0.12)})
    b = _figures(tmp_path, "b.json", {"braf:0": _stats(0.10)})
    r = _invoke("--arm", "A", a, "--arm", "B", b)
    assert r.returncode == 2, r.stdout
    assert "same tasks" in r.stderr


def test_a_missing_split_is_refused_rather_than_falling_back(tmp_path):
    """lead_similarity_by_task.py keeps the splits apart so they cannot be pooled.

    Reading validation when test was asked for would compare held-in numbers and label
    them held-out, which is the one mistake this whole split machinery exists to stop.
    """
    a = _figures(tmp_path, "a.json", {"braf:0": _stats(0.11)})
    b = _figures(tmp_path, "b.json", {"parp1:0": _stats(0.10)}, split="validation")
    r = _invoke("--arm", "A", a, "--arm", "B", b, "--split", "test")
    assert r.returncode == 2, r.stdout
    assert "no 'test' split" in r.stderr or "test" in r.stderr


def test_the_delta_is_b_minus_a_per_task_and_on_the_mean(tmp_path):
    """The sign has to be unambiguous: B above A reads positive."""
    a = _figures(tmp_path, "a.json", {"braf:0": _stats(0.10), "jak2:0": _stats(0.20)})
    b = _figures(tmp_path, "b.json", {"braf:0": _stats(0.12), "jak2:0": _stats(0.26)})
    r = _invoke("--arm", "A", a, "--arm", "B", b)
    assert r.returncode == 0, r.stderr
    assert "+0.0200" in r.stdout and "+0.0600" in r.stdout
    assert "+0.0400" in r.stdout, "the mean delta must be the mean of the per-task deltas"


def test_one_arm_is_not_a_comparison(tmp_path):
    a = _figures(tmp_path, "a.json", {"braf:0": _stats(0.11)})
    r = _invoke("--arm", "A", a)
    assert r.returncode == 2
    assert "two" in r.stderr
