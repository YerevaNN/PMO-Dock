# ChemLlama generation backend: porting the vLLM path into PMO-Dock

**Status:** in-progress — 2026-11-17.

**Machine:** `yerevann-cluster` (see `../MACHINES.md`).

## Goal

Port the ChemLlama inference optimization developed in the `Even-More-PMO`
project (`genetic_chemalactica`) into this repo's `genetic_chemllama`, on all
three branches (`main`, `reinvent4`, `scale`). The models and the inference
logic are the same in both projects, so the work is a port, not a redesign.

The optimization replaces in-process HuggingFace `model.generate()` with a
shared vLLM server. The old arrangement runs N seed processes on one GPU, each
holding its own copy of the weights and time-slicing the device; vLLM holds one
copy and batches continuously across all seeds.

## Provenance of the source work

`/home/gsimonyan/Even-More-PMO/reports/2026-11-06-generation-speedup/`, commits
`ea5f7da` (backend introduced) and `a552ea5` (self-check fix) on `exp-run`.

> **Note on the brief.** The directory given was
> `2026-11-15-docking-config-sweep` under `/auto/home/gor/projects/...`. No such
> path exists; the work is at `/home/gsimonyan/Even-More-PMO/reports/`
> `2026-11-06-generation-speedup/`. The files named — `01` and `02` — are
> `01-gpu-docking.md` and `02-docking-concurrency.md`, both about **docking**,
> not ChemLlama inference. The ChemLlama inference optimization is Track A in
> `00-overview.md`. This port follows the description given ("optimizations for
> ChemLlama inference, inside the mol opt algorithm"), i.e. Track A. The docking
> changes in `02` are **not** ported — see "Deliberately not ported" below.

Measured there, on ChemLlama checkpoints, not reproduced here:

| claim | number | job |
|---|---|---|
| parity, 400 prompts | validity 0.9900 -> 0.9725, uniqueness 0.8232 -> 0.8355, QED/SA KS p=0.85 | 376811 |
| end-to-end, 5 seeds | 3.0-5.1x incl. server startup; 3.3-7.0x excl. | 376984-376991, 378304-378305 |
| generation phase share | 78-89% (HF) -> 4-11% (vLLM) | as above |

## Design

`genetic_chemllama/genetic/generation_backends.py` — `HFBackend` (a verbatim
lift of the loop that used to sit inline in `run.py`, still the default) and
`VLLMServerBackend`, behind `build_backend`. Both return `prompt + completion`,
so `find_valid_mols` is untouched.

Selected by `generation_backend: hf|vllm` in the config, or the
`GENERATION_BACKEND` environment variable. **Unset means `hf`**, so every
existing config and launcher in this repo keeps its current behaviour with no
edit. That is why no config file was changed.

Two things are exact by construction: prompts are tokenized locally and sent as
token ids (the server cannot re-tokenize or inject a BOS), and
`generation_stop_at_mol_end` stops at the first `[/SMILES]` with the tag kept,
which `find_valid_mols` never reads past.

### Divergence from the source implementation

`genetic_chemalactica` prepends `tokenizer.eos_token` to every prompt for
Chemlactica checkpoints. `genetic_chemllama` does not — its prompts begin with
the similarity/property tags and end with `mol_tags[0]`. The startup self-check
probe was adapted to this repo's prompt shape accordingly
(`generation_backends.py`, `VLLMServerBackend.self_check`); everything else is
a faithful port.

## Verification

| check | job | result |
|---|---|---|
| Unit tests, CPU-only (30 tests) | 391609 (`main`), 391617 (`scale`) | **30 passed** |
| HFBackend vs pre-port inline loop, CPU (4 tests) | 391614 (`main`), 391618 (`scale`) | **4 passed** |
| Same, on GPU | 391610 | **queued** — `research` is 314 jobs deep, start est. 2026-11-18 |
| vLLM end-to-end in this repo | — | **not run** |

The differential test ran on CPU because the property under test — two
implementations, one RNG state, identical output — does not depend on the
device, and the GPU queue would not have answered today. `DIFF_TEST_DEVICE`
selects; job 391610 is the same test on a GPU and is still queued, so "verified
on GPU" is **not** yet a claim that can be made.

The unit tests (`genetic_chemllama/tests/test_generation_backends.py`) guard the
three failures the source work hit, all of which were silent — the run got
faster and produced nothing:

1. Missing BOS -> Llama emits EOS immediately -> empty completions.
2. `skip_special_tokens=True` -> `[SMILES]CCO[/SMILES]` detokenizes to
   `SMILESCCOSMILES` -> `find_valid_mols` discards every molecule.
3. A single sampled self-check probe treated as authoritative -> healthy seeds
   killed at startup.

The differential test (`tests/test_hf_backend_differential.py`) is the one that
matters for existing results: the refactor moved the generation loop that
**every current hf run** uses, so it compares `HFBackend.generate` against the
pre-port loop body lifted verbatim from git history, same model, same prompts,
same RNG state, asserting identical strings.

### Found while testing

`VLLMServerBackend.self_check`'s "all probes came back empty" branch is
unreachable: `generate()` rejects an all-empty batch first. Its message already
names BOS, so no diagnosis is lost. Recorded in a test and a code comment rather
than "fixed", to keep the port faithful to the source.

## The three branches

One commit, cherry-picked. `reinvent4` applied cleanly. `scale` conflicted only
in `.gitignore` — that branch carries a trimmed version with no `reinvent4/`,
`reports/` or `.claude/` rules — resolved by keeping `scale`'s own content and
adding only `!genetic_chemllama/slurm/*.slurm`. `run.py` auto-merged; the only
difference from `main` there remains that branch's pre-existing `novel.*`
property entries.

| branch | commit | ported files vs `main` |
|---|---|---|
| `main` | `2acc879` | — |
| `reinvent4` | `490e530` | byte-identical |
| `scale` | `dabe1d0` | byte-identical |

> **`scale` does not gitignore `reports/`** (or `CLAUDE.md`, or `.claude/`),
> unlike the other two. Left as found rather than changed in passing, but it
> means a `git add -A` on that branch would commit this lab notebook. Worth
> fixing separately.

## Deliberately not ported — superseded

> **Superseded 2026-11-17.** The user asked for the docking changes after all.
> They were ported in a second commit; see `01-docking-concurrency.md`. Three
> of the four came across; `NUM_CPU_DOCK` 2 -> 1 did not, because its
> justification does not hold in this repo. The paragraph below is the
> reasoning as it stood before that decision, kept for the record.

The docking-concurrency defaults from `02-docking-concurrency.md`
(`sched_getaffinity` semaphore sizing, service `k` 1.0x -> 1.5x cores,
`NUM_CPU_DOCK` 2 -> 1). That file scoped itself to `Even-More-PMO` explicitly —
"this repo only, not `PMO-Dock`" — and the changes alter `benchmark/` defaults
that every existing production number here was produced under. They are also
not ChemLlama inference, which is what the brief asked for.

The `sched_getaffinity` piece is a genuine latent bug and is present here too
(`benchmark/docking_oracle/docking.py:143` uses `multiprocessing.cpu_count()`).
Worth a separate decision; not folded into this change.

## Where things live

| What | Where |
|---|---|
| Backend | `genetic_chemllama/genetic/generation_backends.py` |
| Wiring | `genetic_chemllama/genetic/run.py` (backend selection + `gen_model` phase) |
| Unit tests | `genetic_chemllama/tests/test_generation_backends.py` |
| Differential test | `genetic_chemllama/tests/test_hf_backend_differential.py` |
| Test launchers | `genetic_chemllama/slurm/run_tests.slurm`, `run_hf_differential{,_cpu}.slurm` |
| Test env helper | `genetic_chemllama/slurm/_test_env.sh` -> `/mnt/weka/gsimonyan/envs/chemllama-test` |
| vLLM launcher | `genetic_chemllama/slurm/run_genetic_vllm.slurm` |
| vLLM env | `chemllama-vllm` (`/mnt/weka/shared-cache/miniforge3/envs/`) |
| SLURM logs | `/mnt/weka/gsimonyan/results/slurm_logs/gc_tests/<jobid>.{out,err}` |

`.gitignore` ignores `*.slurm` globally; `!genetic_chemllama/slurm/*.slurm` was
added alongside the existing `reinvent4` exception so these three commit.

## Open

- [ ] GPU differential run (391610) still queued; CPU run (391614) passed.
- [ ] No vLLM run has been done **in this repo**. The speedup numbers above are
      inherited from `Even-More-PMO` and are not evidence about PMO-Dock.
- [ ] The parity harness (`scripts/compare_generation_backends.py` there) was
      not ported; there is no in-repo parity check of vllm against hf.
- [ ] Pre-existing and untouched: `genetic_chemllama/run_genetic_*.slurm` use
      `--partition=all` and absolute paths into `Even-More-PMO`, both of which
      are wrong for this repo.
