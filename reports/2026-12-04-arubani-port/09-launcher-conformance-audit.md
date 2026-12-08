# Auditing every launcher against the paper's seed counts and budgets

**Machine:** `arubani` (see `../MACHINES.md`). **Date:** 2026-12-07.
**Status:** three defects found and fixed, **verified on job `500455`** (95 passed,
11 s). No experiment was run or re-run; nothing here changes an existing number.

## Why this was done now

Every A100 was held by another user's eight-task array under a 5-day limit, and SLURM
was estimating 2026-12-12 for all five of our pending GPU jobs (`500428`, `500437`,
`500438`, `500439`, `500444`). The user's standing decision is to wait it out rather
than use `priority_a100`, so the open item left over from `06-phase1-hit-sweep-results.md`
— *audit the other methods' sweeps for the same seed deviation* — was the work that did
not need a GPU.

**A GPU backlog does not block CPU-only work.** The test job below is
`--partition=a100` with no `--gres` and 2 CPUs; it ran in **11 seconds** while the
five GPU jobs stayed `PENDING`. An earlier note in this session that the suite was
blocked behind the queue was wrong.

## What was wrong

### 1. `genetic_chemllama/slurm/run_genetic_vllm.slurm` — wrong seeds AND wrong budget

```bash
SEEDS="${SEEDS:-1 2 3 4 5}"
MAX_CALLS="${MAX_CALLS:-3000}"
```

applied to a launcher that accepts `hit.*`, `lead.*` and `spec.*` alike. Three faults:

| | what it did | what the paper fixes |
|---|---|---|
| hit seed count | 5 | 10 (§2.1) |
| first seed | 1 — seed 0 never run anywhere | 0 |
| lead budget | 3000 | **1000** (§2.2) |

The budget is the serious one. A lead run at 3000 calls is 3× its allowance, and its
score is not comparable with any leaderboard row. Nothing in the run would have said so.

### 2. `reinvent4/slurm/hit_sweep.slurm` — a comment silently truncated the command

A `SUPERSEDED` note added on 2026-12-06 was placed *inside* the runner's
`\`-continuation chain:

```bash
  --oracle_name parp1 \
  # SUPERSEDED 2026-12-06: three seeds, where ...
  --seeds 0 1 2 \
```

Bash splices the comment onto the previous line and discards the rest of it. Measured by
reconstructing the command from the file and running it with `REINVENT_PY=echo`:

```
HEAD:  reinvent_hit_runner.py --config_file ... --oracle_name parp1
       hit_sweep.slurm: --seeds: command not found

fixed: reinvent_hit_runner.py --config_file ... --oracle_name parp1 --seeds 0 1 2
       --max_oracle_calls 3000 --reward_type geam --oracle_url ... --max_workers 4
```

So the runner was invoked with **no seeds, no budget and no oracle URL**, and
`--seeds 0 1 2 …` then ran as a command of its own. **`bash -n` reports no error.** The
script is marked superseded and should not be run, and failing loudly is the lucky
direction — but it did not do what it said.

All 27 `.slurm` files were scanned for the same pattern. Seven other matches are comment
lines inside *comment* blocks, which are harmless. This was the only live one.

### 3. `reinvent4/lead/hparams.yaml` — a stale cost figure

"the Phase 2 lead headline (90 runs, 90k)". Phase 2 lead is 9 held-out tasks × 3 seeds =
**27** runs. 90 is 9 × 10 and assumed hit's ten seeds for lead. Nothing downstream was
wrong — `benchmark/splits.py` and the conformance test were already right — but the
comment would mislead the next person sizing that grid.

## The systemic finding

Grepping every `.py` outside `benchmark/`: **no runner or launcher imports
`benchmark/splits.py`.** `HIT_SEEDS`, `LEAD_BUDGET` and the rest are pinned against the
paper by tests, but nothing *enforces* them where jobs are actually launched. Every
launcher carried hand-written literals, and the only script-level check was one regex in
`test_paper_conformance.py` reading a single hard-coded path,
`reinvent4/slurm/sweep_array.slurm`.

That is the same hole that produced the original three-seeds-instead-of-ten error (jobs
`500294`/`500310`/`500367`/`500382`). It was closed for one file, not as a class.

The REINVENT4 Phase 2 scripts are the exception and are well defended:
`p2_assert_test_task` and `p2_assert_frozen_config` in `_phase2_common.sh`, with their
own test file. They guard task identity and the frozen config — not seed count or budget.

## The fix

`benchmark/splits.py` gains `task_category`, `task_seeds`, `task_budget` and a CLI, so a
shell launcher can ask for these instead of restating them:

```bash
SEEDS="${SEEDS:-$(cd "${PROJECT_ROOT}" && python -m benchmark.splits seeds "${TASK_NAME}")}"
MAX_CALLS="${MAX_CALLS:-$(cd "${PROJECT_ROOT}" && python -m benchmark.splits budget "${TASK_NAME}")}"
```

Each lookup runs in its own subshell, so the launcher's cwd is untouched. An unknown
category raises, and under `set -e` that aborts the job rather than letting it start on a
wrong seed count. An explicit `SEEDS=` / `MAX_CALLS=` in the environment still overrides,
for repair runs of single seeds. The launcher now echoes both values at startup.

Verified by running the block directly:

```
task=hit.parp1      seeds=[0 1 2 3 4 5 6 7 8 9] budget=3000
task=lead.jak2_06_0 seeds=[0 1 2]               budget=1000
task=spec.6nzp_7uyt seeds=[0 1 2]               budget=3000
SEEDS=7 MAX_CALLS=10          -> honoured
TASK_NAME=typo.parp1          -> aborts, exit 1
```

## What was deliberately NOT changed

**`run_genetic_vllm.slurm` is a `yerevann-cluster` script**, not an `arubani` one:
`#SBATCH --partition=research`, `--output=/mnt/weka/gsimonyan/...`, and
`CONDA_ROOT=/mnt/weka/shared-cache/miniforge3`. It cannot run here as written, and
`../MACHINES.md` confirms those are that cluster's values. Porting it would break it
there, so the change above is strictly the machine-neutral part — seeds and budget,
correct on both machines. **Whether this method needs an `arubani` launcher at all is
still open.**

`REWARD_TYPE="${REWARD_TYPE:-hit}"` was left alone. It looks odd for a lead task, but
reward shaping is a method choice rather than a benchmark constant, and
`validate_reward_type` only constrains hit tasks.

## Tests

Thirteen new tests in `benchmark/tests/test_paper_conformance.py`:

- `task_seeds` / `task_budget` for all three categories (5 cases);
- unknown and malformed task names raise rather than defaulting (5 cases);
- `test_no_launcher_hardcodes_a_non_paper_seed_list` — scans **all 27** `.slurm` files,
  rejecting any `--seeds` literal or `SEEDS=` default that is not a paper tuple;
- `test_no_slurm_script_comments_inside_a_line_continuation` — catches defect 2's class.

Two scripts are exempted from the seed check with reasons stated in the test:
`hit_sweep.slurm` (superseded pilot, kept as the record of jobs `500294`/`500310`) and
`smoke.slurm` (single-seed shape check, not a measurement).

**The two scanners were checked against `git archive HEAD` to confirm they are not
vacuous.** On the pre-fix tree both fire, each naming exactly the defect above:

```
non-paper seed lists:
  genetic_chemllama/slurm/run_genetic_vllm.slurm: SEEDS="${SEEDS:-1 2 3 4 5}"
comments in continuation:
  reinvent4/slurm/hit_sweep.slurm:118: # SUPERSEDED 2026-12-06: ...
```

**Job `500455`**: `COMPLETED`, 11 s, **95 passed**, including all 13 above.

## Open items

1. **No `arubani` launcher exists for `genetic_chemllama`.** The only one is the
   yerevann-cluster vLLM script. Writing one is unscoped work, not done here.
2. **No vLLM run has ever been done in this repo** — carried forward from
   `../2026-11-17-chemllama-vllm-backend/00-overview.md:165`. The 3.0–5.1× speedup is
   inherited from `Even-More-PMO` and unverified on either machine's current code.
3. **`saturn/`, `genmol/` and `genetic_gfn/` have no `.slurm` files at all** and so were
   not covered by the scan. `genetic_gfn` submits through `submitit` from Python; the
   other two were not traced. Their seed and budget handling is **unaudited**.
4. **The Python runners still do not import `benchmark/splits.py`.** This change fixes
   the shell layer for one launcher and pins the rest with a test. Making the runners
   themselves refuse an off-protocol seed count or budget is the stronger fix and is
   not done.
