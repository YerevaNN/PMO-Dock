# PMO-Dock

## What is PMO-Dock?

PMO-Dock is a benchmark for **protein-aware molecular optimization**: given a biological target, search for small molecules that bind well, look drug-like, and are easy to synthesize.

The repo is a **monorepo**. The installable **`benchmark`** package holds shared oracles (QED, SA, docking, similarity), task definitions, and experiment helpers. Five generative methods (`genetic_chemllama`, `genmol`, `saturn`, `genetic_gfn`, `reinvent4`) live alongside it as runnable research code, each with its own conda environment and `*_runner.py` entrypoints.

## Held-out test leaderboard

Every method uses hyperparameters selected on validation tasks within each category and frozen for the 14 held-out tasks. Scores are means with 95% bootstrap confidence intervals in brackets. Higher is better within each row. Bold marks the highest reported mean, including ties.

The first four columns are the paper's: [Paper, Figure 3](https://arxiv.org/html/2610.19011v2#S3.F3). **The REINVENT4-RNN column was measured in this repository**, not taken from the paper, so it carries a caveat the others do not: it was produced on different hardware with this repo's own docking oracle, which `reports/2026-12-05-oracle-determinism/` records as not reproducing at a fixed seed. Treat small gaps between it and the published columns as unresolved rather than real.

| Category average | GenMol | Genetic-guided GFN | Saturn | ChemLlama | REINVENT4-RNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hit generation | 0.25 [0.24,0.27] | 0.01 [0.01,0.01] | **0.56** [0.50,0.61] | 0.40 [0.37,0.43] | 0.06 [0.06,0.07] |
| Lead optimization | 9.57 [9.49,9.67] | 9.01 [8.81,9.23] | **9.91** [9.87,9.94] | 9.90 [9.74,10.21] | 8.84 [8.82,8.86] † |
| Specificity | 2.64 [2.49,2.86] | 2.05 [1.96,2.14] | 3.37 [3.11,3.67] | **4.41** [3.95,4.96] | 2.42 [2.37,2.47] |

† **The REINVENT4-RNN lead cell measures its starting molecules, not its output.** Across
all 27 held-out lead runs the reported score never came from a molecule the model
generated: 23 runs produced nothing that satisfied QED, SA and similarity at once, and in
the other 4 the best passer scored no better than the start. Seven of the nine cells are
the starting molecule's reference score to the digit. The number is reported because it is
what the protocol computes, not because it reflects lead optimization. See
`BEST_HPARAMS.md` for the hyperparameters and `reinvent4/README.md` for the attribution
breakdown.

<details>
<summary>Scores for all 14 held-out tasks</summary>

Hit generation reports hit rate. Lead optimization reports the best valid docking score for each starting molecule. Specificity reports the mean top-10 docking margin between TYK2 JH2 and the indicated off-target pocket.

The REINVENT4-RNN column was produced from jobs 435534, 436257 and 504915 (validation
sweeps) and 428510, 428512 and 504915 (held-out runs), at the protocol budgets — 3000
oracle calls for hit and specificity, 1000 for lead — with 10 seeds for hit and 3 for
lead and specificity. Its intervals are a percentile bootstrap over seeds, 10000
resamples. Its three frozen configurations are in `BEST_HPARAMS.md`, and the runners
that produced the runs are in this repository; the scoring and selection scripts that
turn a run tree into these cells are not, so the column is traceable from the job ids
and the configurations rather than re-runnable from this tree alone.

Two of its lead cells tie the best reported mean. Both are ties at the starting
molecule's own score, which every method returns unchanged: on BRAF start 0 and FA7
start 2 no method in the table improved on the molecule it was given.

| Held-out task | GenMol | Genetic-guided GFN | Saturn | ChemLlama | REINVENT4-RNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hit · BRAF | 0.17 [0.16,0.19] | 0.01 [0.01,0.01] | **0.46** [0.36,0.56] | 0.36 [0.30,0.41] | 0.03 [0.02,0.03] |
| Hit · JAK2 | 0.33 [0.31,0.36] | 0.02 [0.01,0.02] | **0.65** [0.53,0.74] | 0.44 [0.38,0.50] | 0.10 [0.10,0.11] |
| Lead · 5-HT1B · start 2 | 9.80 [9.80,9.80] | 9.80 [9.80,9.80] | **10.10** [9.90,10.20] | 10.00 [9.80,10.40] | 9.80 [9.80,9.80] |
| Lead · BRAF · start 0 | **9.30** [9.30,9.30] | **9.30** [9.30,9.30] | **9.30** [9.30,9.30] | **9.30** [9.30,9.30] | **9.30** [9.30,9.30] |
| Lead · BRAF · start 1 | 10.10 [9.40,10.50] | 9.40 [9.40,9.40] | 9.40 [9.40,9.40] | **10.23** [9.40,10.80] | 9.40 [9.40,9.40] |
| Lead · BRAF · start 2 | 10.13 [9.80,10.30] | 9.80 [9.80,9.80] | **10.83** [10.60,11.20] | 9.80 [9.80,9.80] | 9.80 [9.80,9.80] |
| Lead · FA7 · start 2 | **8.50** [8.50,8.50] | **8.50** [8.50,8.50] | **8.50** [8.50,8.50] | **8.50** [8.50,8.50] | **8.50** [8.50,8.50] |
| Lead · JAK2 · start 0 | 9.83 [9.50,10.20] | 8.20 [7.70,9.20] | 9.63 [9.40,9.80] | **10.27** [9.60,10.60] | 7.80 [7.70,7.90] |
| Lead · JAK2 · start 1 | 9.97 [9.70,10.10] | 8.60 [8.00,9.80] | 9.30 [9.30,9.30] | **10.87** [10.40,11.30] | 8.13 [8.00,8.30] |
| Lead · JAK2 · start 2 | 8.93 [8.60,9.60] | 8.60 [8.60,8.60] | 10.13 [9.80,10.70] | **10.20** [9.80,11.00] | 8.60 [8.60,8.60] |
| Lead · PARP1 · start 2 | 9.60 [8.20,10.30] | 8.87 [8.20,10.20] | **12.03** [11.90,12.30] | 9.97 [8.20,11.70] | 8.20 [8.20,8.20] |
| Specificity · JAK1 JH2 | 3.45 [3.14,3.79] | 2.28 [2.07,2.47] | 4.47 [3.91,4.88] | **5.21** [3.91,6.70] | 2.98 [2.84,3.09] |
| Specificity · JAK1 JH1 | 2.40 [1.94,2.91] | 1.90 [1.78,1.97] | 2.85 [2.73,3.05] | **4.31** [4.04,4.65] | 2.14 [2.11,2.20] |
| Specificity · JAK2 JH1 | 2.06 [1.73,2.26] | 1.96 [1.86,2.04] | 2.80 [2.64,3.08] | **3.72** [3.32,3.94] | 2.14 [2.08,2.24] |

</details>

## Install

```bash
git clone <this-repo>
cd PMO-Dock
export PROJECT_ROOT=$PWD
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
pip install -e '.[benchmark-core]'
```

**Per-algorithm conda env** (create only what you need):

```bash
conda env create -f genetic_chemllama/env/environment.yml   # env name: cheml
bash genmol/env/setup.sh                                      # genmol
bash saturn/setup.sh                                         # saturn
# genetic_gfn: see genetic_gfn/multi_objective/README.md
sbatch reinvent4/slurm/setup.slurm                            # reinvent4 (v4.5.11 + priors; must go via SLURM)
```

**Assets not in git:** `genmol/model.ckpt`, Saturn Mamba prior, GFN `Prior.ckpt` — set paths via env vars below.

RDKit and **Open Babel 3.1.1** are required for docking. Pin this version in every env that runs the docking oracle (inline or HTTP): different Open Babel builds can change 3D conformers and therefore QuickVina scores. Method env files already pin it (e.g. `genetic_chemllama/env/environment.yml`: `openbabel=3.1.1`); the docking service (`./benchmark/docking_oracle/start_oracle.sh`) uses `ORACLE_CONDA_ENV` (default `cheml`), which must provide the same pin.

## Structure and usage

| Path | Role |
|------|------|
| **`benchmark/`** | Shipped library: property computers, docking, tasks, `actives.csv`, `experiment_utils` |
| **`genetic_chemllama/`** | ChemLlama + genetic pool optimization |
| **`genmol/`** | Discrete diffusion (GenMol) |
| **`saturn/`** | Mamba/RNN RL with memory |
| **`genetic_gfn/`** | GA + GFlowNet multi-objective search |
| **`reinvent4/`** | REINVENT4 staged RL: one de novo SMILES-RNN across hit, lead and spec |

Run `*_runner.py` from the repo root. Results go under `$OUT_DIR/<method>/...` (default `$PROJECT_ROOT/results`).

**Using the library:**

```python
from benchmark.computers import QED, SA, SIMILARITY, select_prop_computer
from benchmark.docking_oracle import DockingOracle
from benchmark.paths import get_project_root, resolve_from_project_root
from benchmark.experiment_utils import get_log_dir, get_job_dir
```

**Docking oracle — two modes**

| Mode | When | How |
|------|------|-----|
| **Inline** (default) | Single run | Import `benchmark.docking_oracle.DockingOracle` in-process. |
| **HTTP service** | Many parallel jobs (e.g. hparam sweep) | Shared QuickVina server; set `DOCKING_VINA_URL` and pass `--vina_url` / `--oracle_url` to runners. |

```bash
export DOCKING_VINA_URL=http://127.0.0.1:5050
./benchmark/docking_oracle/start_oracle.sh
```

For a single experiment, inline docking is usually enough. Use the HTTP service when several processes dock at once.

**Environment variables**

| Variable | Meaning |
|----------|---------|
| `PROJECT_ROOT` | Repo root for configs and assets |
| `OUT_DIR` | Where experiment logs are written (default: `$PROJECT_ROOT/results`) |
| `PYTHONPATH` | Should include `$PROJECT_ROOT` when running algorithm code |
| `DOCKING_VINA_URL` | QuickVina HTTP service URL; unset → inline docking |
| `ORACLE_HOST`, `ORACLE_PORT` | Bind address for `start_oracle.sh` (default `127.0.0.1:5050`) |
| `ORACLE_CONDA_ENV` | Conda env for the docking service (default `cheml`) |
| `SATURN_PRIOR_PATH` | Path to Saturn Mamba checkpoint |
| `GENMOL_MODEL_PATH` | Path to GenMol `model.ckpt` |
| `GENMOL_ROOT` | GenMol tree root (default `$PROJECT_ROOT/genmol`) |
| `WEKA_ROOT` | Large-asset root (default `/mnt/weka/$USER`) |
| `REINVENT4_SRC` | REINVENT4 checkout (default `$WEKA_ROOT/large-assets/reinvent4/src`) |
| `REINVENT_PRIOR_BASE` | REINVENT4 priors (default `$REINVENT4_SRC/priors`) |
| `REINVENT4_ENV` | REINVENT4 conda env prefix (default `$WEKA_ROOT/envs/reinvent4`) |

## Tasks

**Hit** — Design new molecules from scratch that fit a protein pocket and pass basic drug-likeness filters.

**Lead** — Start from a known active and evolve it: stay similar to the seed while improving properties; score the best binders among molecules that still look like viable leads.

**Specificity (spec)** — Bind strongly to one target (6nzp) but weakly to related off-targets — selective ligands, not promiscuous binders.

<table>
  <thead>
    <tr>
      <th align="left">Task</th>
      <th align="left" width="36%">Properties</th>
      <th align="left">Oracle budget</th>
      <th align="left">Seeds</th>
      <th align="left" width="36%">Objective</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>hit</strong></td>
      <td>QED ∈ <strong>[0.5, 1]</strong>, SA ∈ <strong>[1, 5]</strong><br>Docking ≥ target-specific floor</td>
      <td>3000</td>
      <td>0–9</td>
      <td><strong>Hit rate</strong> — share of oracle calls that yield molecules meeting all property cutoffs</td>
    </tr>
    <tr>
      <td><strong>lead</strong></td>
      <td>Similarity ≥ <strong>0.6</strong><br>QED ∈ <strong>[0.6, 1]</strong>, SA ∈ <strong>[1, 4]</strong><br>Docking ≥ target-specific floor</td>
      <td>1000</td>
      <td>0–2</td>
      <td><strong>Best docking score</strong> among molecules that satisfy lead constraints (<code>lead.&lt;protein&gt;_06_0</code> … <code>_06_2</code>; see <code>benchmark/tasks.py</code>)</td>
    </tr>
    <tr>
      <td><strong>spec</strong></td>
      <td>QED ∈ <strong>[0.4, 1]</strong>, SA ∈ <strong>[1, 4]</strong><br>Docking ≥ target-specific floor</td>
      <td>3000</td>
      <td>0–2</td>
      <td><strong>Mean top-10 margin</strong> — average of the ten largest (target docking − antitarget docking) gaps among constraint-passing molecules (<code>spec.6nzp_7uyt</code>, …); see <code>benchmark/metrics/task_metrics.py</code> (<code>k=10</code>)</td>
    </tr>
  </tbody>
</table>

Constraint details: `benchmark/tasks.py`, `benchmark/spec_tasks.py`. Metrics: `benchmark/metrics/task_metrics.py`.

## Algorithms

| Method | Runner(s) | Conda env |
|--------|-----------|-----------|
| **genetic_chemllama** | `genetic_chemllama/genetic_runner.py` | `cheml` |
| **genmol** | `genmol/genmol_hit_runner.py`, `genmol_lead_runner.py` | `genmol` |
| **saturn** | `saturn/saturn_hit_runner.py`, `saturn_lead_runner.py` | `saturn` |
| **genetic_gfn** | `genetic_gfn/multi_objective/gen_gfn_hit_runner.py`, `gen_gfn_lead_runner.py` | `genetic_gfn` |
| **reinvent4** | `reinvent4/reinvent_hit_runner.py`, `reinvent_lead_runner.py` | `reinvent4` |

| Method | Idea |
|--------|------|
| **genetic_chemllama** | ChemLlama proposes SMILES; a genetic pool keeps diverse high-scoring molecules; oracle scores QED/SA/docking each round |
| **genmol** | Discrete diffusion model samples and mutates molecules; fragment vocabulary for hit/lead |
| **saturn** | Prior/agent Mamba with RL, experience replay, and optional memory; JSON configs per task |
| **genetic_gfn** | Genetic algorithm + GFlowNet over molecular graphs; multi-objective vector (docking, QED, SA, …) |
| **reinvent4** | REINVENT4 staged RL (DAP augmented likelihood). One de novo SMILES-RNN across all three task families; on lead the known active reaches the agent through inception's experience replay and the similarity constraint is carried by the reward. Requires the docking HTTP service. See `reinvent4/README.md` |

**Category-best hyperparameters** (source of truth, including `exp-N` → grid mapping): **[`BEST_HPARAMS.md`](BEST_HPARAMS.md)**. Do not infer the freeze from a `best_*.yaml` filename.

**Examples**

Single run (hit, genetic_chemllama) using the frozen values from that table:

```bash
export PROJECT_ROOT=$PWD PYTHONPATH=$PWD
conda activate cheml
python genetic_chemllama/genetic_runner.py \
  --config_file genetic_chemllama/genetic/configs/best_hit.yaml \
  --task_name hit.parp1 --reward_type hit \
  --seeds 0 1 2 3 4 5 6 7 8 9 --max_oracle_calls 3000
```

Convenience copies of the table (hit/spec budget **3000**, lead **1000**): ChemLlama `genetic/configs/best_{hit,lead,spec}.yaml`, GenMol `genmol_*_best.yaml`, GFN `hparams_best_{hit,lead,spec}.yaml`, Saturn `*_best.json`. If a copy disagrees with `BEST_HPARAMS.md`, the table wins.

Hparam sweep (spec, Saturn) — start the docking service first, then launch parallel jobs over a grid defined in `saturn/spec/hparams.yaml` (`sigma`, memory on/off, reward type, …):

```bash
# terminal 1
export DOCKING_VINA_URL=http://127.0.0.1:5050
./benchmark/docking_oracle/start_oracle.sh

# terminal 2
export PROJECT_ROOT=$PWD PYTHONPATH=$PWD OUT_DIR=$PWD/results
export SATURN_PRIOR_PATH=$PROJECT_ROOT/saturn/experimental_reproduction/checkpoint_models/zinc-250k-mamba-epoch-50.prior
conda activate saturn
CUDA_VISIBLE_DEVICES=0,1 python saturn/saturn_hit_runner.py \
  --config_file saturn/spec/spec_best.json \
  --oracle_name 6nzp_7uyt \
  --seeds 0 1 2 \
  --max_oracle_calls 3000 \
  --hparam_config spec/hparams.yaml \
  --oracle_url "$DOCKING_VINA_URL" \
  --max_workers 4 --n_gpus 2
```

Use `--search_range 0 2` to run only the first few hparam combinations while debugging. Other runners accept `--hparam_config` the same way (flat YAML for GenMol/GFN; nested YAML for Saturn).

Result layout: `$OUT_DIR/<method>/<task>/<date>/exp-N/<target>/seed-K/` (hparam runs append `-hparam` to the experiment folder name).

## Related upstream projects

- **Saturn** — [github.com/schwallergroup/saturn](https://github.com/schwallergroup/saturn)
- **GenMol** — [github.com/NVIDIA-Digital-Bio/genmol](https://github.com/NVIDIA-Digital-Bio/genmol)
- **Genetic GFN** — [github.com/GFNOrg/gflownet](https://github.com/GFNOrg/gflownet)
- **REINVENT4** — [github.com/MolecularAI/REINVENT4](https://github.com/MolecularAI/REINVENT4) (pinned to `v4.5.11`)

## License

Apache-2.0 (see `pyproject.toml`).
