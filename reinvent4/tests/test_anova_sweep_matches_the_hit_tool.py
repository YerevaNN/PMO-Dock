"""`anova_sweep.py --category hit` must reproduce `anova_hit_sweep.py` exactly.

Two ANOVA implementations now exist. anova_hit_sweep.py produced the published numbers in
reports/2026-12-08-yerevann-port/07- (job 428498) and is left frozen; anova_sweep.py
generalizes the same design to spec. Keeping both is only defensible if a divergence is a
test failure rather than two tables that quietly disagree -- which is exactly the failure
mode that let a stale report.html stand for a day.

This runs both tools over the real 360-run hit sweep and compares their SS/MS/F/p tables
line for line. It reads 720 history files, so it does NOT run in the normal suite -- set
PMO_RUN_SLOW_TESTS=1 for it. reinvent4/slurm/anova_spec_sweep.slurm sets it, so the check
happens whenever a sweep is analysed, which is when a divergence would actually matter.
"""
import os
import re
import subprocess
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SWEEPS = os.path.join(
    os.environ.get("PMO_SCRATCH_ROOT", "/mnt/weka/" + os.environ.get("USER", "")),
    "results", "sweeps",
)
TARGETS = (("parp1", "hit-426193"), ("fa7", "hit-426194"), ("5ht1b", "hit-426195"))

NUMBER = re.compile(r"-?\d+\.\d+")


def _roots():
    out = []
    for name, job in TARGETS:
        root = os.path.join(SWEEPS, job, "shard-*")
        if not os.path.isdir(os.path.join(SWEEPS, job)):
            pytest.skip(f"the hit sweep tree is not on this machine: {SWEEPS}/{job}")
        out.append((name, root))
    return out


def _run(script, extra):
    roots = _roots()
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "reinvent4", "tools", script)]
    cmd += extra
    for name, root in roots:
        cmd += ["--task" if script == "anova_sweep.py" else "--target", name, root]
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0, f"{script} failed:\n{proc.stderr[-3000:]}"
    return proc.stdout


def _anova_numbers(text):
    """Every number in the F table, which is the part both tools must agree on."""
    start = text.index("source")
    end = text.index("effect sizes")
    return [float(x) for x in NUMBER.findall(text[start:end])]


@pytest.mark.skipif(
    os.environ.get("PMO_RUN_SLOW_TESTS") != "1",
    reason="reads 720 history files; set PMO_RUN_SLOW_TESTS=1",
)
def test_the_two_anova_tools_agree_on_the_hit_sweep():
    frozen = _run("anova_hit_sweep.py", [])
    general = _run("anova_sweep.py", ["--category", "hit"])

    a, b = _anova_numbers(frozen), _anova_numbers(general)
    assert len(a) == len(b), (
        f"the two tools print different numbers of values ({len(a)} vs {len(b)});\n"
        f"frozen:\n{frozen}\n\ngeneral:\n{general}"
    )
    for i, (x, y) in enumerate(zip(a, b)):
        assert x == pytest.approx(y, abs=5e-4), (
            f"value {i} diverges: anova_hit_sweep={x} anova_sweep={y}\n"
            f"frozen:\n{frozen}\n\ngeneral:\n{general}"
        )
