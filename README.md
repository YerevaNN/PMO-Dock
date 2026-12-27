# PMO-Dock

**A benchmark for docking-based molecular optimization.**
[Paper (arXiv:2610.19011)](https://arxiv.org/abs/2610.19011)

Given a protein target, a method must search chemical space for small molecules that bind
the pocket, look drug-like, and are realistic to synthesize. Every task caps the number of
oracle calls, because the docking simulation is the expensive part: the question is not
only what a method can find, but how much docking it needs to find it.

This repository ships the benchmark as an installable `benchmark` package — docking, QED,
SA and similarity oracles, task definitions and experiment helpers — together with five
generative methods adapted to run against it.

## Tasks

PMO-Dock has 25 tasks in three families. Eleven are validation tasks, for development and
hyperparameter tuning. The other fourteen are held out and used only for the leaderboard.

<img src="assets/pmo-dock-tasks.png" width="760" alt="The 25 PMO-Dock tasks, grouped by family and coloured by split">

## Held-out test leaderboard

Every method uses hyperparameters selected on validation tasks within each category and frozen for the 14 held-out tasks. Scores are means with 95% bootstrap confidence intervals in brackets. Higher is better within each row. Bold marks the highest reported mean, including ties.

The first four columns are the paper's: [Paper, Figure 3](https://arxiv.org/html/2610.19011v2#S3.F3). **The REINVENT4-RNN column was measured in this repository**, not taken from the paper.

| Category average | GenMol | Genetic-guided GFN | Saturn | ChemLlama | REINVENT4-RNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hit generation | 0.25 [0.24,0.27] | 0.01 [0.01,0.01] | **0.56** [0.50,0.61] | 0.40 [0.37,0.43] | 0.06 [0.06,0.07] |
| Lead optimization | 9.57 [9.49,9.67] | 9.01 [8.81,9.23] | **9.91** [9.87,9.94] | 9.90 [9.74,10.21] | 8.84 [8.82,8.86] † |
| Specificity | 2.64 [2.49,2.86] | 2.05 [1.96,2.14] | 3.37 [3.11,3.67] | **4.41** [3.95,4.96] | 2.42 [2.37,2.47] |

† **The REINVENT4-RNN lead cell measures its starting molecules, not its output.** Across
all 27 held-out lead runs the reported score never came from a molecule the model
generated: 23 runs produced nothing that satisfied QED, SA and similarity at once, and in
the other 4 the best passer scored no better than the start. See `BEST_HPARAMS.md` for the
hyperparameters and `reinvent4/README.md` for the attribution breakdown.

<details>
<summary>Scores for all 14 held-out tasks</summary>

Hit generation reports hit rate. Lead optimization reports the best valid docking score for each starting molecule. Specificity reports the mean top-10 docking margin between TYK2 JH2 and the indicated off-target pocket.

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
git clone https://github.com/YerevaNN/PMO-Dock.git
cd PMO-Dock
export PROJECT_ROOT=$PWD
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH
pip install -e '.[benchmark-core]'
```

**Per-algorithm conda env** (create only what you need):

```bash
conda env create -f genetic_chemllama/env/environment.yml  # env name: cheml
bash genmol/env/setup.sh                                   # genmol
bash saturn/setup.sh                                       # saturn
# genetic_gfn: see genetic_gfn/multi_objective/README.md
bash reinvent4/env/setup.sh                                # reinvent4 (v4.5.11 + priors)
```

**Assets not in git:** `genmol/model.ckpt`, Saturn Mamba prior, GFN `Prior.ckpt` — set paths via env vars below.

RDKit and **Open Babel 3.1.1** are required for docking. Pin this version in every env that runs the docking oracle (inline or HTTP): different Open Babel builds can change 3D conformers and therefore QuickVina scores. Method env files already pin it (e.g. `genetic_chemllama/env/environment.yml`: `openbabel=3.1.1`); the docking service (`./benchmark/docking_oracle/start_oracle.sh`) uses `ORACLE_CONDA_ENV` (default `cheml`), which must provide the same pin.

## Task specifications

| Task | Properties | Oracle budget | Seeds | Objective |
|---|---|:---:|:---:|---|
| **hit generation** | QED 0.5–1.0 · SA 1–5 · docking above the target's floor | 3000 | 0–9 | **Hit rate** — the share of oracle calls that return a molecule meeting every cutoff |
| **lead optimization** | QED 0.6–1.0 · SA 1–4 · similarity to the seed ≥ 0.6 | 1000 | 0–2 | **Best docking score** among the molecules that meet every cutoff |
| **specificity** | QED 0.4–1.0 · SA 1–4 · docking ≥ 10.67 against 6nzp | 3000 | 0–2 | **Mean top-10 margin** — the average of the ten largest on-target minus off-target gaps |

**Docking floors.** Scores are positive and higher is better. Hit generation sets a
different minimum for each target:

| | PARP1 | FA7 | 5-HT1B | BRAF | JAK2 |
|---|---:|---:|---:|---:|---:|
| Minimum docking score | 10.00 | 8.50 | 8.7845 | 10.30 | 9.10 |

Lead optimization has **no** docking floor. Its score is the best docking among molecules
that meet the similarity, QED and SA constraints, falling back to the seed molecule's own
score when none of them beats it.

Constraints: [`benchmark/tasks.py`](benchmark/tasks.py), [`benchmark/spec_tasks.py`](benchmark/spec_tasks.py).
Metrics: [`benchmark/metrics/task_metrics.py`](benchmark/metrics/task_metrics.py).
Budgets, seeds and the validation/test split: [`benchmark/splits.py`](benchmark/splits.py),
which launchers read directly rather than restating (`python -m benchmark.splits budget hit.parp1`).
Task names in code are `hit.<target>`, `lead.<target>_06_<seed>` and `spec.6nzp_<antitarget>`.

## Structure and usage

| Path | Role |
|------|------|
| **`benchmark/`** | Shipped library: property computers, docking, tasks, `actives.csv`, `experiment_utils` |
| `genetic_chemllama/`, `genmol/`, `saturn/`, `genetic_gfn/`, `reinvent4/` | One directory per method — runners, configs and tests. See [Methods](#methods). |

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
| `SCRATCH_ROOT` | Where large assets go — checkouts, priors and conda envs. Point it at a filesystem with room for them; `reinvent4/env/setup.sh` writes everything else relative to it. |
| `REINVENT4_SRC` | REINVENT4 checkout (default `$SCRATCH_ROOT/large-assets/reinvent4/src`) |
| `REINVENT_PRIOR_BASE` | REINVENT4 priors (default `$REINVENT4_SRC/priors`) |
| `REINVENT4_ENV` | REINVENT4 conda env prefix (default `$SCRATCH_ROOT/envs/reinvent4`) |

## Methods

| Method | What it does | Runners (`conda env`) |
|---|---|---|
| **genetic_chemllama** | ChemLlama proposes SMILES; a genetic pool keeps diverse high-scoring molecules; the oracle scores QED/SA/docking each round | `genetic_runner.py` (`cheml`) |
| **genmol** | Discrete diffusion model samples and mutates molecules; fragment vocabulary for hit and lead | `genmol_{hit,lead}_runner.py` (`genmol`) |
| **saturn** | Prior/agent Mamba with RL, experience replay and optional memory; JSON configs per task | `saturn_{hit,lead}_runner.py` (`saturn`) |
| **genetic_gfn** | Genetic algorithm + GFlowNet over molecular graphs; multi-objective vector (docking, QED, SA, …) | `multi_objective/gen_gfn_{hit,lead}_runner.py` (`genetic_gfn`) |
| **reinvent4** | REINVENT4 staged RL (DAP augmented likelihood): one de novo SMILES-RNN across all three families. On lead the known active reaches the agent through inception's experience replay, and the similarity constraint is carried by the reward. Needs the docking HTTP service — see [`reinvent4/README.md`](reinvent4/README.md) | `reinvent_{hit,lead}_runner.py` (`reinvent4`) |

**Category-best hyperparameters** (source of truth, including the `exp-N` → grid mapping): **[`BEST_HPARAMS.md`](BEST_HPARAMS.md)**. Each method also keeps convenience copies — ChemLlama `genetic/configs/best_{hit,lead,spec}.yaml`, GenMol `genmol_*_best.yaml`, GFN `hparams_best_{hit,lead,spec}.yaml`, Saturn `*_best.json` — but never infer the freeze from a filename: if a copy disagrees with the table, the table wins.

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

Hyperparameter sweep (specificity, Saturn) — start the docking service as shown above, then in a second
shell launch parallel jobs over a grid defined in `saturn/spec/hparams.yaml` (`sigma`,
memory on/off, reward type, …):

```bash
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

## Citation

```bibtex
@article{pmodock2026,
  title   = {PMO-Dock: Benchmarking Docking, Specificity, and Generalization
             in Molecular Optimization},
  author  = {Simonyan, Gor and Abrahamyan, Tatevik and Abelyan, Narek and
             Fahradyan, Tigran and Khachatrian, Hrant},
  journal = {arXiv preprint arXiv:2610.19011},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.19011}
}
```

## Related upstream projects

- **Saturn** — [github.com/schwallergroup/saturn](https://github.com/schwallergroup/saturn)
- **GenMol** — [github.com/NVIDIA-Digital-Bio/genmol](https://github.com/NVIDIA-Digital-Bio/genmol)
- **Genetic GFN** — [github.com/GFNOrg/gflownet](https://github.com/GFNOrg/gflownet)
- **REINVENT4** — [github.com/MolecularAI/REINVENT4](https://github.com/MolecularAI/REINVENT4) (pinned to `v4.5.11`)

## License

Apache-2.0 (see `pyproject.toml`).
