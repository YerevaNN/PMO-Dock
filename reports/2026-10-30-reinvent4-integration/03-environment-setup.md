# Environment build

## Layout

Nothing large on `/home` — it was at **95% full, 48 G free** when this started, and the
checkout alone is 1.5 GB.

| What | Path | Size |
|---|---|---|
| REINVENT4 checkout (v4.5.11, incl. priors) | `/mnt/weka/gsimonyan/large-assets/reinvent4/src` | 1.5 GB |
| Priors | `.../src/priors` (used in place, no copy) | ~700 MB |
| Conda env | `/mnt/weka/gsimonyan/envs/reinvent4` | ~8 GB expected |
| Results | `/mnt/weka/gsimonyan/results/reinvent4/` | — |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/reinvent4_*/` | — |

Paths are parameterised: `WEKA_ROOT` defaults to `/mnt/weka/$USER`, with
`REINVENT4_SRC`, `REINVENT4_ENV` and `REINVENT_PRIOR_BASE` overridable.

An earlier draft copied the nine priors into `reinvent4/priors/` inside the repo, then
symlinked them. Both were wrong — the first duplicated 700 MB on a 95%-full filesystem,
the second left dangling links once the checkout moved. The script now points
`REINVENT_PRIOR_BASE` straight at `$SRC_DIR/priors` and only *verifies* the eight required
priors are present.

## Dependency filtering

v4.5.11 lists three dependencies we strip before installing:

| Dropped | Why |
|---|---|
| `openEye-toolkits >=2022` | commercial licence + private index; only reachable through optional scoring components we never score with |
| `chemprop >=1.5.2,<1.6` | same — and chemprop 1.5 constrains torch away from the 2.5.1 pin |
| `descriptastorus >=2.6.1,<3.0` | hidden chemprop dependency, dead weight without it |

`setup.sh` parses `[project].dependencies` out of the upstream `pyproject.toml`, filters
those three, installs the rest from the cu124 index, then installs REINVENT4 itself with
`--no-deps`. Skipped lines are echoed to stderr so the filtering is visible in the job log
rather than silent.

If a future scoring component needs chemprop, it goes in its own extra — it should not be
reintroduced into the base install.

## The login-node OOM

First attempt ran `setup.sh` directly. It died at
`conda create -y -n reinvent4 python=3.11`:

```
reinvent4/env/setup.sh: line 47: 3400372 Killed    conda create -y -n "$ENV_NAME" python=3.11
```

Exit **137** = SIGKILL (128+9), killed during *"Collecting package metadata (repodata.json)"*.

Cause: the shell's cgroup caps memory at **4 GiB**
(`/sys/fs/cgroup/memory.max = 4294967296`), while the machine has 376 GB with 332 free.
libmamba parsing the conda-forge repodata exceeds 4 GiB. Nothing to do with the script.

Worth recording precisely because the symptom is misleading: the clone had already
succeeded, so the failure looked like it was in the env step specifically, and a
background-task wrapper reported "exit code 0" while the real exit was 137. **Check the
script's own exit status, not the wrapper's.**

Fix: everything goes through SLURM. `reinvent4/slurm/setup.slurm` requests
`--partition=research_cpu --mem=32G --cpus-per-task=8`, no GPU (this only installs).

A second attempt via the Terminal panel was abandoned — the interactive shell did not
reach a prompt within 60 s. SLURM is the right path regardless.

## Running it

```bash
sbatch reinvent4/slurm/setup.slurm
```

Idempotent: skips the clone if `$SRC_DIR/.git` exists, skips `conda create` if the env
prefix exists, re-runs the pip installs (cheap when satisfied). Safe to resubmit after a
failure.

Ends with a verification that imports torch, rdkit, numpy, `reinvent`, and
`reinvent_plugins.components.comp_pmodock`, printing each version — so a successful job
log proves plugin discovery works, not just that pip exited 0.

## Run log

| Date | Job | Result |
|---|---|---|
| 2026-10-28 | — (login node) | **FAILED**, exit 137, conda solver OOM at the 4 GiB cgroup cap |
| 2026-10-30 | `370184` | **FAILED**, exit 1, 7:00 elapsed, peak RSS 12 GB. Install fine; verification caught two real bugs (below) |
| 2026-10-30 | `370264` | **FAILED**, exit 1, 0:40. Both fixes good; exposed a third missing dep (`scipy`) |
| 2026-10-30 | `370265` | **COMPLETED**, 0:55. Env built and verified on `gpu03` |
| 2026-10-30 | `370266` | **COMPLETED**, 1:14. Rebuild with `xorg-libxrender`/`xorg-libxext` |
| 2026-10-30 | `370267` | **COMPLETED**, 0:18. **21/21 tests pass** on `gpu03` |

**Environment is built and verified.** Final state:

| | |
|---|---|
| env | `/mnt/weka/gsimonyan/envs/reinvent4` |
| torch | `2.5.1+cu124` |
| rdkit | `2026.09.1` |
| numpy | `1.26.4` |
| pandas | `2.3.3` |
| reinvent | `4.5.11` |

Post-build checks, both passing on the **login node** (which previously failed), proving
the env is self-contained rather than dependent on a node's system libraries:

- `comp_pmodock` imports and `PMODock` is discoverable through the namespace plugin path;
- `BudgetExhausted.__mro__[1]` is `reinvent.runmodes.handler.StageInterruptedControlled`
  — i.e. graceful termination is genuinely wired, not silently degraded to `RuntimeError`.

The 0:40 elapsed on `370264` is the useful signal that the env is now cached: only the
delta reinstalls, so each iteration is cheap.

Dependency resolution itself was clean. Final versions: torch `2.5.1+cu124`, rdkit
`2026.09.1`, numpy `1.26.4`, pandas `2.3.3`, reinvent `4.5.11`. The feared
rdkit-2026 / `numpy<2` collision did **not** materialise — pip resolved it without
backtracking, so no rdkit pin is needed.

Peak RSS was 12 GB, well over the 4 GiB login cap — confirming SLURM is required, and
that `--mem=32G` is about right.

### Two bugs the verification step caught

The verification block at the end of `setup.sh` earned its place here: pip exited 0 both
times, and both bugs would otherwise have surfaced only in the middle of a benchmark run.

**1. `openbabel` imported at module scope in `benchmark/docking_oracle/docking.py`.**

```
comp_pmodock.py:54: from benchmark.docking_oracle.docking import is_antitarget_receptor
  -> benchmark/docking_oracle/docking.py:19: from openbabel import pybel
ModuleNotFoundError: No module named 'openbabel'
```

The whole premise of this env is that docking happens over HTTP and OpenBabel is not
installed. But the component imports `is_antitarget_receptor` — a pure predicate over a
frozenset — from the module that imports `pybel` at line 19. `benchmark/spec_tasks.py`
has the same problem, since it imports `ANTITARGET_RECEPTORS` from there too.

Unit tests missed this entirely because they ran in the `saturn` env, which *has*
OpenBabel. **A test env that is more complete than the target env will not catch a missing
dependency.**

Fixed in `benchmark/docking_oracle/docking.py`: `pybel` is used exactly once, in
`DockingOracle.docking()`, so the import moved inside that method. The module now imports
anywhere, and only an actual local dock needs OpenBabel. This is a benchmark-level
improvement, not a REINVENT4 workaround — any HTTP-driving client benefits.

**2. `torchvision` is an undeclared dependency of REINVENT4 v4.5.11.**

With bug 1 fixed, the component imported but printed `stopbase RuntimeError` — meaning the
`StageInterruptedControlled` import had silently fallen back, disabling graceful
termination. Cause:

```
reinvent/runmodes/__init__.py -> ... -> reinvent/runmodes/utils/image.py:10:
    from torchvision import transforms
ModuleNotFoundError: No module named 'torchvision'
```

`torchvision` is **absent from `[project].dependencies`** at v4.5.11, yet
`reinvent.runmodes` imports it transitively. So `import reinvent.runmodes` fails, which
means REINVENT4's own CLI cannot start — this was never specific to our plugin.

Two fixes:

- `setup.sh` installs `torchvision==0.20.1+cu124` explicitly (the pairing for torch
  2.5.1), with a comment recording that it is undeclared upstream.
- The `try/except ImportError` around `StageInterruptedControlled` now **re-raises** when
  `reinvent` is importable but its handler is not. The original blanket fallback existed
  only to keep the component importable in tests, but it also converted a broken install
  into a silent loss of graceful termination — budget exhaustion would have crashed with
  an uncaught `RuntimeError` instead of stopping cleanly. The fallback is now reachable
  only when REINVENT4 is genuinely absent.

The second bug is the more instructive one: a defensive `except ImportError` that is too
broad turns a loud failure into a quiet behaviour change. Catch narrowly, or check why.

### 3. `scipy` is also undeclared — and the full audit

Job `370264` got past `torchvision` and hit the same class of failure one module later:

```
reinvent/runmodes/samplers/reports/tensorboard.py:15 -> reinvent/runmodes/utils/plot.py:3:
    from scipy.stats import gaussian_kde
ModuleNotFoundError: No module named 'scipy'
```

Rather than iterate one SLURM job per missing package, the import graph was audited in one
pass: AST-parse every `.py` under `reinvent/`, collect top-level import roots, subtract
`sys.stdlib_module_names`, and test each with `importlib.util.find_spec`. Seven came back
missing:

| Module | Where | Needed? |
|---|---|---|
| `scipy` | `runmodes/utils/plot.py:3` | **yes** — module scope, on the CLI import path |
| `torchvision` | `runmodes/utils/image.py:10` | **yes** — same (already fixed) |
| `caffe2` | `runmodes/utils/tensorboard.py:23` | no — function-local, behind `if self._check_caffe2_blob(...)` |
| `reinvent_scoring` | `runmodes/RL/canonicalize.py:10` | no — inside `if TYPE_CHECKING:` |
| `torchinfo` | `create_model/create_reinvent.py:15` | no — `try/except ImportError`, falls back to `None` |
| `mols2grid` | `notebooks/utils.py:11` | no — notebooks only |
| `seaborn` | `notebooks/utils.py:7` | no — notebooks only |
| `polars` | `datapipeline/{preprocess,tokens}.py` | no — the separate `reinvent_datapre` entry point |

So exactly two additions, both now in `setup.sh` with the reason recorded inline.

**The method is the reusable part**: when an upstream dependency list is incomplete, audit
the whole import graph once instead of discovering packages one failed job at a time. Each
iteration here cost a queue wait; the audit cost one command.

### 4. `libXrender.so.1` — a system library, and a node-dependent one

Job `370265` **COMPLETED** and its verification printed every version plus
`plugin PMODock discoverable`. But running the test suite on the **login node**
immediately after failed:

```
reinvent/runmodes/utils/image.py:12 -> rdkit/Chem/Draw/__init__.py:22:
    ImportError: libXrender.so.1: cannot open shared object file
```

`ldconfig -p` confirms `libXrender` is **absent on the login node and present on
`gpu03`** — which is exactly why the job passed and the local run did not. rdkit's *pip*
wheel links against libXrender/libXext (the conda-forge build does not), and
`reinvent.runmodes` reaches it through `rdkit.Chem.Draw`.

This would have been a latent trap: runs would work on nodes that happen to have X11
libraries and fail on nodes that do not, with an error pointing at rdkit rather than at
the env. Fixed by installing `xorg-libxrender` and `xorg-libxext` into the conda env, so
the env is self-contained regardless of which node a job lands on.

Two lessons worth keeping:

- **A green job on one node does not prove the env is portable.** The verification ran on
  `gpu03` and passed; the same env was broken on the login node.
- **Python-level dependency audits do not cover native libraries.** The AST scan in §3
  found every missing *package*; it could not have found a missing `.so`.

### Note on running the tests

Because of the above, the suite is now run through `reinvent4/slurm/tests.slurm` on a
compute node rather than on the login node. With REINVENT4 importable, the suite also
validates the shipped configs against upstream's pydantic `RLConfig` schema and checks
that every prior the configs name resolves on disk — catching config drift without
spending a GPU job to find it.

## Environment for every run

```bash
export PROJECT_ROOT=/home/gsimonyan/PMO-Dock
export WEKA_ROOT=/mnt/weka/$USER
export PYTHONPATH=$PROJECT_ROOT:$PROJECT_ROOT/reinvent4/plugins:$PYTHONPATH
export REINVENT_PRIOR_BASE=$WEKA_ROOT/large-assets/reinvent4/src/priors
export OUT_DIR=$WEKA_ROOT/results
export DOCKING_VINA_URL=http://<oracle-host>:5050
conda activate $WEKA_ROOT/envs/reinvent4
```

The `reinvent4/slurm/*.slurm` scripts set all of this; the list is here for interactive
debugging.
