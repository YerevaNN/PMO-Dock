---
name: test-design
description: Write the checks that make experimental results trustworthy — invariant tests on budget/seeding/leakage, config-schema validation against upstream, cross-method equivalence tests, tiny end-to-end smoke runs, and regression tests for fixed bugs. Use when adding a new method, runner, scoring component, config or metric; after fixing a bug; before a long sweep; or when asked for tests, validation, sanity checks or "how do we know this is correct".
---

# Test design for an experimental benchmark

The purpose is not coverage. It is this: **when a number comes out of a run, can it be
believed?** A benchmark that produces confident, reproducible, wrong numbers is worse
than one that crashes.

## The lesson this repo already learned

REINVENT4's integration had a 38-test suite, all green, while the real entry point was
broken: `--seed` was silently a no-op, so every "seeded" run was unseeded and the
seed-to-seed spread would have been noise reported as measurement.

The test that should have caught it did this:

```python
# WRONG: validates what we believe the schema is
sections = {k: v for k, v in config.items()
            if k not in ("run_type", "device", "seed", "tb_logdir")}
RLConfig(**sections)
```

It hand-stripped `seed` because we assumed it was consumed above `RLConfig` — encoding
the belief instead of checking it. The fix validates what upstream actually validates:

```python
# RIGHT: validates what the real entry point validates
from reinvent.validation import ReinventConfig
ReinventConfig(**load(name))        # extra="forbid" -- this is the real gate
```

**Rule: assert against the real entry point and the real schema, never against a
reconstruction of them.** If a test strips, mocks or reimplements the thing under test,
it is measuring your beliefs.

## Six kinds, in rough order of value here

### 1. Invariant tests — the ones that protect the science

Properties that must hold for *any* valid run, whatever the method. These are the
highest-value tests in a benchmark and the ones most often missing.

| Invariant | Check |
|---|---|
| **Budget** | Exactly `N` distinct canonical SMILES were scored — not `N` calls, not `N` raw strings. A method that gets extra oracle calls is cheating and its numbers are incomparable. |
| **Seeding** | Two runs at the same seed produce identical output; two different seeds differ. Both halves matter — the second catches a no-op seed. |
| **Leakage** | Test molecules, actives or held-out targets never reach the optimizer. |
| **Termination** | The run stops for the stated reason (budget exhausted), not by crash or silent truncation. |
| **Comparability** | Each method's reward/metric is computed by the same shared code, not reimplemented per method. |

```python
def test_budget_is_distinct_canonical_smiles(tmp_path):
    comp = PMODock(params(history_path=tmp_path / "h.csv"))
    comp(["CCO", "OCC", "C(C)O"])       # three spellings, one molecule
    assert comp.n_oracle_calls == 1
```

### 2. Config / schema validation

Every shipped config parses against the **upstream** schema, at the **top level** the
real entry point uses. Cheap, fast, and catches structural drift without a GPU.
Parameterise over every config file so a new one cannot be added untested.

### 3. Contract tests (ordinary unit tests)

One function, its stated behaviour, including the edges: empty input, a molecule RDKit
cannot parse, a threshold at exactly the boundary, a value outside its range. Prefer
parameterising over a *range* of inputs rather than the two values the benchmark happens
to name today:

```python
@pytest.mark.parametrize("sim_thr", [0.0, 0.4, 0.5, 0.6, 0.9, 1.0])
def test_prior_resolves_for_any_threshold(sim_thr):
    ...
```

### 4. Differential / equivalence tests — your "A/B"

Two independent paths that must agree. The strongest available check for a benchmark,
because it needs no ground truth:

- Two methods' reward for the same molecule, from the shared computer → identical.
- A vectorised implementation vs. the obvious loop → identical.
- Our reimplementation vs. upstream's own function on the same input → identical.
- The same run on CPU and GPU → equal within tolerance.

### 5. Smoke / end-to-end

The real command line, the real config, a tiny budget, asserting a stated pass
criterion. This is the only kind that catches environment breakage — a missing OpenBabel,
a CUDA/torch mismatch, an absent `libXrender` — which in this repo has been a more
frequent cause of lost days than logic bugs. Run it on SLURM like any other job; see the
`experiment-design` skill.

A smoke test must assert, not just exit 0:

```bash
ROWS=$(( $(wc -l < "$HIST") - 1 ))
[[ "$ROWS" -eq "$BUDGET" ]] || { echo "FAIL: budget invariant ($ROWS != $BUDGET)"; exit 1; }
```

### 6. Regression tests

Every fixed bug gets a test that fails against the old code. Name it after the behaviour,
not the bug number, and put the mechanism in the docstring:

```python
def test_launcher_seeds_for_real(monkeypatch):
    """Upstream accepts --seed and silently ignores it; that is the bug this module
    works around, so the workaround itself needs a test."""
```

## Procedure for new code

1. **Name the invariant.** What must be true for results from this code to be valid?
   Write that sentence down first — it becomes the test name.
2. **Find the real entry point.** The function or CLI a run actually goes through. Test
   that, not a convenient inner function.
3. **Write the cheap checks first** — schema validation and contracts run in seconds in a
   CPU-only allocation (`--partition=a100`, no `--gres`, on `arubani`) and catch most
   drift.
4. **Add one invariant test per property** from the table above that applies.
5. **Add a differential test** if any second path to the same number exists.
6. **Add a tiny smoke run** at reduced budget if the code has an environment surface.
7. **Ask what a green suite would still miss**, and write that down in the report even
   if you do not test it. This step is what the seeding bug needed.

## Conventions

- `<method>/tests/test_<subject>.py`, run with
  `PYTHONPATH=$PROJECT_ROOT[:plugins] pytest <method>/tests -q`.
- `pytest.importorskip` for anything needing an optional heavy dependency, so the suite
  still runs where that env is absent — but then make sure *something* runs it where the
  dependency exists, or the skip hides the failure.
- Deterministic: fixed seeds, `tmp_path` for output, no network. A test that calls the
  real docking oracle is a smoke test, not a unit test, and belongs in a SLURM job.
- Fast by default: the whole non-smoke suite under a minute.

## Self-check

- [ ] Does any test strip, mock or reimplement the thing it is checking?
- [ ] Is the budget invariant asserted on distinct canonical SMILES?
- [ ] Is seeding checked in both directions — same seed identical, different seed not?
- [ ] Would this suite have caught the last bug found by hand?
- [ ] Is there a written note of what a green suite still does not prove?
