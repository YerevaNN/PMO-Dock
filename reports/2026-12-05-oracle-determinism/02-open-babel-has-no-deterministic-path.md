# 02 — Open Babel has no deterministic path

**Machine:** `arubani`. **Jobs:** `500350` (wrong, kept deliberately), `500353`
(corrected). Open Babel **3.1.0**, `/auto/home/gor/miniforge3/envs/genmol`.

Before changing geometry generator, the cheap fix had to be eliminated: a seed option, a
conformer-search setting, or a `--gen3D` speed level that skips the search. What the
*installed binary* does is the only thing that counts here, and it is not what upstream
documents.

## The mistake this file exists to record

The first pass measured, with three repeats per molecule:

| level | bit-identical | mean worst-atom disp. | s/call |
|---|---|---|---|
| (default) | 3/16 | 6.52 Å | 0.219 |
| **fastest** | **16/16** | **0.000** | **0.131** |
| **fast** | **16/16** | **0.000** | **0.184** |
| medium | 3/16 | 7.06 Å | 0.220 |

and read it as "`fast` is deterministic *and* 20 % faster — free." It was neither.

`obabel -:<SMILES> --gen3D fast -O out.mol` is **not rejected** by this build. It drops
the whole `--gen3D`, writes a file with **19 atoms instead of 40** (no hydrogens) and
every atom at `0.0000 0.0000 0.0000`, prints `No 2D or 3D coordinates exist` to stderr,
and **exits 0**. An all-origin file is bit-identical run to run and takes no time to
produce, so it scored a perfect 16/16 and the best wall time in the table.

It was caught downstream: on job `500351` the end-to-end arms for `fast` and `fastest`
returned the `99.9` failure sentinel for all 16 molecules on both targets, with
per-molecule wall time collapsing from 0.50 s to 0.086 s. Nothing had been docked.

**The probe now gates on validity** (`is_real_geometry`, and a `mean_atoms` column):
coordinates that are all zero are a failure, not a geometry. Job `500353` is the same
probe with the gate, and the corrected table is below. The lesson generalises past
Open Babel: *a probe that measures agreement must first check that it measured anything
at all* — a tool that silently does nothing is perfectly reproducible.

## Corrected survey — job `500353`

16 SMILES × 3 repeats each.

| `--gen3D <level>` | accepted? | bit-identical | mean worst-atom disp. | s/call |
|---|---|---|---|---|
| *(none — the default)* | yes | 3/16 | 6.76 Å | 0.201 |
| `fastest` | **ignored** | — | — | 0.122 |
| `fast` | **ignored** | — | — | 0.163 |
| `medium` | yes | 3/16 | 6.55 Å | 0.205 |
| `better` | yes | 3/16 | 7.05 Å | 0.237 |
| `best` | yes | 2/16 | 8.26 Å | 1.467 |
| `dist` | yes | 0/16 | 10.64 Å | 1.873 |

Spending more time makes it **worse**, not better: `best` and `dist` search harder and so
land further apart. The default is `medium`.

Which spellings the binary takes is itself irregular — `med`, `medium`, `better`, `best`,
`dist`, `dg`, `slow`, `slowest`, `0`, `1`, `2`, `3` all produce real geometry; `fast`,
`fastest`, `4` and `5` are ignored. Not worth explaining; worth not relying on.

## Everything else tried

| Route | Result |
|---|---|
| A seed option on `--gen3D` | **None exists.** `obabel -L gen3D` documents no parameters; `-L conformer` exposes a GA with `--children`/`--mutability`/`--convergence` but no seed, and `--gen3D` does not route through it |
| `OB_*` environment variable | **None.** The only env strings in `libopenbabel.so.7.0.0` are `BABEL_DAH`, `BABEL_DATADIR`, `BABEL_LIBDIR` |
| `pybel.make3D()` (Python API) | **Non-deterministic** — three separate processes, three different digests |
| `OBBuilder.Build()` alone, no force field | **Non-deterministic** — same, three different digests |

Open Babel seeds its RNG from the clock and exposes no way to set it, at any layer this
repo can reach.

## What does work

RDKit **ETKDGv3** with a fixed `randomSeed`: three separate processes, **one digest**,
and no embedding failures across the 16 (checked before implementing). RDKit 2023.09.5
is already in the genmol env and already a dependency of this repo, so it adds nothing to
install.

`test_obabel_still_ignores_the_speed_levels` pins the ignoring behaviour. If an Open
Babel upgrade starts honouring `--gen3D fast`, that test fails — which is the invitation
to go and look for a cheaper deterministic path than changing generator.
