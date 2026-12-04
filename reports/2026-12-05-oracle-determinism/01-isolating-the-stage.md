# 01 — Isolating the stage

**Machine:** `arubani`. **Jobs:** `500350`, `500353`.

## The two candidates

`DockingOracle._process_single_molecule` does exactly two things that could carry
randomness:

| Stage | Code | Seeded? |
|---|---|---|
| 3D geometry | `gen_3d` → `obabel -:<SMILES> --gen3D -O ligand.mol` | **no** |
| docking | `docking` → `qvina02 ... --seed <seed>` | yes, `--seed` |

Two causes were already ruled out before this work and were not re-derived: filename
collisions (ligand files are `ligand_{thread_id}_{idx}.mol` under a per-oracle-instance
temp dir) and `--cpu` / `NUM_CPU_DOCK` (on job `500325` the treatment effect sat entirely
inside the control noise).

## Separating them

`benchmark/tests/probe_oracle_determinism.py` has one stage per candidate, over the same
16 ligands as `probe_num_cpu_dock.py` so magnitudes are comparable with job `500325`.

**`gen3d`** — run `obabel --gen3D` three times on each SMILES and diff the `.mol` atom
block. Atom order is fixed by the SMILES, so a per-atom coordinate comparison needs no
alignment: the question is whether obabel wrote the same file, not whether the two
conformers are the same shape.

**`dock`** — generate the `.mol` once, then dock *that one file* three times at `seed=0`.

## Result

| Stage | parp1 (exh. 1) | 6nzp (exh. 8, `--cpu 2`) |
|---|---|---|
| `gen3d`, bit-identical across 3 repeats | **3 of 16** (job `500350`); 3 of 16 (`500353`) | — |
| `gen3d`, mean worst-atom displacement | **6.09–6.91 Å**, max 18.0 Å | — |
| `dock`, molecules whose score moved | **0 of 16** | **0 of 16** |

The `dock` verdict is from two independent jobs, `500350` and `500353`.

**That is the whole finding.** qvina02 at a fixed seed and a fixed input is exactly
reproducible — including at exhaustiveness 8 with `--cpu 2`, where a thread race was the
plausible worry. Everything job `500325` saw came from `gen_3d` handing it a different
starting structure each call.

## Why a different starting structure changes the score at all

Worth stating, because the obvious objection is that Vina re-samples the ligand anyway.
It does — but only the **torsions**. Bond lengths, bond angles and ring conformations
come from the input structure and are held rigid through the whole Monte-Carlo run. Open
Babel's conformer search lands in a different local minimum each call, so each dock
starts from different rigid internal geometry, and that is enough to move the final
affinity by up to 1.5 kcal/mol.

It also explains the one number that looks odd: `--seed` *was* working the entire time.
It pinned everything downstream of a structure that was never the same twice.

## The one-line bug

`gen_3d` took no seed. `predict(seed=s)` threaded `s` as far as `--seed` on qvina02 and
no further, so the geometry was unseeded no matter what the caller passed. It now takes
one (`gen_3d(self, smi, ligand_mol_file, seed=0)`), honoured by the rdkit backend; Open
Babel has no seed to give it. `test_predict_seed_reaches_gen_3d` pins the wiring.
