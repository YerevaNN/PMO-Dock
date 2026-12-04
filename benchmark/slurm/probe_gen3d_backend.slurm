#!/bin/bash
# What does a deterministic --gen3D cost, end to end?
#   sbatch benchmark/slurm/probe_gen3d_level_cost.slurm
#
# Job 500350 showed that `obabel --gen3D` is the oracle's unseeded stage. Its follow-up
# killed the easy fix: NO accepted --gen3D speed setting on this Open Babel 3.1.0 is
# reproducible, and the two that looked like it (`fast`, `fastest`) are silently ignored
# by the binary -- it writes a hydrogen-less all-zero-coordinate file and exits 0. The
# deterministic backend is RDKit's ETKDGv3 at a fixed seed, which reproduces across
# processes. This job asks the two questions that decide whether to adopt it:
#
#   1. Does the WHOLE oracle reproduce at a deterministic level -- real temp files,
#      thread pool, semaphore, qvina02 and all -- or is there a second noise source?
#   2. What does it cost: seconds per molecule, and how far the scores MOVE away from
#      the default (a benchmark-wide change to every method's numbers).
#
# Two backends x 2 runs x 2 targets, same 16 ligands and seed=0 throughout. The obabel
# arm is also run twice: it is the control, and its spread is what the rdkit arm's shift
# has to be read against.
#
# CPU-only: no --gres. In-process DockingOracle, so no oracle service and no port.
#SBATCH --job-name=probe_gen3d_backend
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The oracle's own pool is sized off this allocation (1.5x cores). 8 matches job 500350
# so the per-molecule timings here are comparable with it.
#SBATCH --cpus-per-task=8
# qvina02 is ~25 MiB RSS each; obabel's gen3D is the memory-heavy step. Explicit because
# DefMemPerCPU here is 4000 MB.
#SBATCH --mem=12G
# 2 backends x 2 runs x (16 parp1 + 16 6nzp). The obabel arm measured 8.2 s (parp1) and
# 38.2 s (6nzp) a run on job 500351; rdkit embeds in-process and holds the GIL, which is
# exactly what this measures. 1 h is generous.
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_gen3d_backend/%j.out
#SBATCH --error=/nfs/dgx/raid/chem/%u/results/slurm_logs/probe_gen3d_backend/%j.err

set -euo pipefail

export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/projects/PMO-Dock}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-${WEKA_ROOT:-/nfs/dgx/raid/chem/$USER}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

ORACLE_PY="${ORACLE_PY:-$HOME/miniforge3/envs/genmol/bin/python}"
export PATH="$(dirname "$ORACLE_PY"):$PATH"

OUT="$SCRATCH_ROOT/results/probes/gen3d_backend/${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$PROJECT_ROOT"

echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}  cpus: ${SLURM_CPUS_PER_TASK:-?}"
echo "out:  $OUT"
echo

# obabel is the backend the whole benchmark was produced under, and is the control arm.
for LABEL in obabel rdkit; do
  echo "=== DOCKING_GEN3D_BACKEND=$LABEL ==="
  start=$(date +%s)
  DOCKING_GEN3D_BACKEND="$LABEL" "$ORACLE_PY" \
    benchmark/tests/probe_oracle_determinism.py e2e 2 \
    > "$OUT/$LABEL.csv" 2> "$OUT/$LABEL.log"
  echo "  wall=$(( $(date +%s) - start ))s  -> $OUT/$LABEL.csv"
  cat "$OUT/$LABEL.log"
  echo
done

echo "=== run-to-run reproducibility within each level ==="
# Per level and target: how many of the 16 molecules changed between run 0 and run 1,
# and by how much. The obabel arm is the control -- job 500325 put it at 11/16 on parp1
# and 6/16 on 6nzp, and anything claiming to be deterministic has to show 0/16 here.
for LABEL in obabel rdkit; do
  awk -F, -v lab="$LABEL" '
    $1 ~ /^#/ || $1=="backend" {next}
    {k=$2","$4; if ($3==0) a[k]=$5; else {d=$5-a[k]; if (d<0) d=-d;
       n[$2]++; s[$2]+=d; if (d>m[$2]) m[$2]=d; if (d>0) c[$2]++}}
    END {for (t in n) printf "  %-8s %-6s n=%d changed=%d mean|delta|=%.4f max|delta|=%.4f\n", \
         lab, t, n[t], c[t], s[t]/n[t], m[t]}' "$OUT/$LABEL.csv"
done

echo
echo "=== how far the rdkit backend MOVES the score away from obabel ==="
# obabel run 0 against rdkit run 0. This is the price of the change in the unit that
# matters, and it has to be read against the obabel arm's own spread printed above.
for LABEL in rdkit; do
  awk -F, -v lab="$LABEL" '
    NR==FNR {if ($1!~/^#/ && $1!="backend" && $3==0) a[$2","$4]=$5; next}
    $1~/^#/ || $1=="backend" || $3!=0 {next}
    {d=$5-a[$2","$4]; if (d<0) d=-d; n[$2]++; s[$2]+=d; if (d>m[$2]) m[$2]=d; if (d>0) c[$2]++}
    END {for (t in n) printf "  %-8s %-6s n=%d changed=%d mean|delta|=%.4f max|delta|=%.4f\n", \
         lab, t, n[t], c[t], s[t]/n[t], m[t]}' "$OUT/obabel.csv" "$OUT/$LABEL.csv"
done

echo
echo "=== does the backend change the RANKING, or only the level? ==="
# A uniform shift rebases every method's numbers but still measures the same chemistry.
# A shift that reorders molecules changes what the benchmark rewards, which is a much
# larger claim. Spearman over the 16, per target, obabel run 0 vs rdkit run 0.
"$ORACLE_PY" - "$OUT/obabel.csv" "$OUT/rdkit.csv" <<'PY'
import csv, sys


def load(path):
    out = {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or row[0] == "backend":
                continue
            _, target, run, idx, aff = row
            if run == "0":
                out.setdefault(target, {})[int(idx)] = float(aff)
    return out


def rank(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):  # average ties, which docking scores have plenty of
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


a, b = load(sys.argv[1]), load(sys.argv[2])
for target in sorted(a):
    idxs = sorted(set(a[target]) & set(b.get(target, {})))
    x, y = [a[target][i] for i in idxs], [b[target][i] for i in idxs]
    rx, ry = rank(x), rank(y)
    n = len(idxs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n))) ** 0.5
    rho = num / den if den else float("nan")
    print(f"  {target:<6} n={n}  spearman={rho:.3f}  "
          f"mean obabel={sum(x) / n:.3f}  mean rdkit={sum(y) / n:.3f}  "
          f"shift={sum(y) / n - sum(x) / n:+.3f}")
PY

echo
echo "=== how to read this ==="
echo "changed=0 for rdkit -> the oracle reproduces end to end on that backend, and"
echo "  gen_3d was the only unseeded stage."
echo "changed>0 for rdkit -> a SECOND noise source survives a fixed geometry, and"
echo "  pinning the geometry alone will not make the oracle reproducible."
echo "The 'moves away from obabel' block is the price of adopting it. It will NOT be"
echo "  small -- a different geometry generator is a different starting structure -- so"
echo "  the number to read is how it compares with the obabel arm's own spread, and"
echo "  whether the RANKING over molecules survives. A score shift that is uniform"
echo "  rebases the benchmark; one that reorders molecules changes what it measures."
