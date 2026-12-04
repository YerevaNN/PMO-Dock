"""Where does the docking oracle stop going faster, and what is saturated when it does?

Every throughput number this benchmark has was taken from a *sweep* -- one allocation
shape, one client, whatever concurrency the runner happened to use. That cannot find a
ceiling, because it only ever samples one point. This is the instrument that samples the
curve: fixed allocation, fixed molecules, varying load, measuring where throughput stops
rising.

It talks to the oracle over HTTP exactly as the runners do (`POST /predict/<target>`), so
it measures the thing in production rather than a reimplementation of it. It changes
nothing in `docking.py` -- deliberately, because the two concurrency knobs it is probing
live there and a probe that edits what it measures is worthless:

  * `MAX_CONCURRENT_DOCKING` -- a semaphore around `qvina02` only
    (`docking.py`, acquired inside `docking()`).
  * the per-request thread pool -- `max_workers = min(len(smiles_list), 200)`, so it is
    sized by the CALLER's batch, and `gen_3d` runs inside it but *outside* the semaphore.

Those two facts together predict a convoy: a batch of 64 starts 64 unthrottled `obabel
--gen3D` processes on however many cores the job has, and only then queues them through a
much smaller docking semaphore. `--sample-processes` in the SLURM wrapper tests that
prediction by counting `obabel` and `qvina02` processes once a second, which needs no code
change and no instrumentation inside the oracle.

Output is one CSV row per load point on stdout, so points from different runs concatenate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

# Reused from probe_num_cpu_dock.py on purpose: gen_3d cost varies a lot by molecule, so
# holding the molecule set fixed is what makes two load points comparable.
SMILES_POOL = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "COc1cc2c(cc1OC)C(=O)C(C)CC2",
    "Clc1ccccc1C1=NCC(=O)Nc2ccc(Cl)cc12",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",
    "OC(=O)c1ccccc1O",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "Cc1ccc(cc1)S(=O)(=O)NC(=O)NCCCC",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "Nc1nc(=O)n(cc1)C1OC(CO)C(O)C1",
    "CCOC(=O)c1ccccc1NC(=O)c1ccccc1",
    "O=C(Nc1ccccc1)Nc1ccccc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
]


def load_pool(path: str | None) -> list[str]:
    """The molecule pool, optionally read from a run's `history.csv`.

    This matters more than it looks. `gen_3d` is roughly half the cost of an oracle call
    and its cost scales with molecular complexity, so a throughput measured on the
    built-in pool of small drug molecules is NOT comparable with one measured on what
    REINVENT4 actually generates. Pointing this at a finished sweep's `history.csv` is
    what makes a load point and a real run the same measurement.
    """
    if not path:
        return list(SMILES_POOL)
    import csv

    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    col = next(
        (c for c in ("smiles", "SMILES", "Smiles") if rows and c in rows[0]),
        None,
    )
    if col is None:
        raise SystemExit(f"{path}: no smiles column found in {list(rows[0]) if rows else []}")
    pool = [r[col].strip() for r in rows if r.get(col, "").strip()]
    if not pool:
        raise SystemExit(f"{path}: no molecules read")
    return pool


def batch_for(index: int, size: int, pool: list[str] | None = None) -> list[str]:
    """Deterministic batch `index` of `size` molecules, cycling the pool."""
    p = pool if pool else SMILES_POOL
    return [p[(index * size + k) % len(p)] for k in range(size)]


def post_batch(url: str, target: str, smiles: list[str], seed: int, timeout: float):
    payload = json.dumps({"smiles": smiles, "seed": seed}).encode()
    req = urllib.request.Request(
        f"{url}/predict/{target}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode())
    return body.get("scores") or []


def run_point(url, target, clients, batch_size, calls, seed, timeout, pool=None):
    """One load point: `clients` threads posting batches until `calls` are issued."""
    batches_total = max(1, calls // batch_size)
    counter = {"next": 0}
    counter_lock = threading.Lock()
    latencies: list[float] = []
    lat_lock = threading.Lock()
    failures = {"n": 0}

    def worker():
        while True:
            with counter_lock:
                i = counter["next"]
                if i >= batches_total:
                    return
                counter["next"] = i + 1
            smiles = batch_for(i, batch_size, pool)
            t0 = time.time()
            try:
                scores = post_batch(url, target, smiles, seed, timeout)
                ok = len(scores) == batch_size
            except (urllib.error.URLError, OSError, ValueError) as exc:
                print(f"  ! batch {i} failed: {str(exc)[:120]}", file=sys.stderr)
                ok = False
            dt = time.time() - t0
            with lat_lock:
                latencies.append(dt)
                if not ok:
                    failures["n"] += 1

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(clients)]
    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    issued = batches_total * batch_size
    lat_sorted = sorted(latencies)

    def pct(p):
        if not lat_sorted:
            return 0.0
        return lat_sorted[min(len(lat_sorted) - 1, int(p * len(lat_sorted)))]

    return {
        "clients": clients,
        "batch_size": batch_size,
        "in_flight": clients * batch_size,
        "calls": issued,
        "elapsed_s": round(elapsed, 2),
        "calls_per_s": round(issued / elapsed, 3) if elapsed > 0 else 0.0,
        "s_per_call": round(elapsed / issued, 4) if issued else 0.0,
        "batch_p50_s": round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0,
        "batch_p95_s": round(pct(0.95), 2),
        "failed_batches": failures["n"],
    }


FIELDS = [
    "label",
    "clients",
    "batch_size",
    "in_flight",
    "calls",
    "elapsed_s",
    "calls_per_s",
    "s_per_call",
    "batch_p50_s",
    "batch_p95_s",
    "failed_batches",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Not `required`, so `--header` can be used on its own to seed a CSV file.
    ap.add_argument("--url")
    ap.add_argument("--target", default="parp1")
    ap.add_argument("--clients", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--calls", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--smiles-file",
        help="a run's history.csv, to load against the molecules a method really generates",
    )
    ap.add_argument("--header", action="store_true", help="print the CSV header and exit")
    args = ap.parse_args()

    if args.header:
        print(",".join(FIELDS))
        return 0

    missing = [n for n in ("url", "clients", "batch_size") if getattr(args, n) is None]
    if missing:
        ap.error("required unless --header: " + ", ".join("--" + m.replace("_", "-") for m in missing))

    pool = load_pool(args.smiles_file)
    print(f"# pool: {len(pool)} molecules from {args.smiles_file or 'built-in'}", file=sys.stderr)
    row = run_point(
        args.url, args.target, args.clients, args.batch_size, args.calls, args.seed,
        args.timeout, pool,
    )
    row["label"] = args.label
    print(",".join(str(row[f]) for f in FIELDS), flush=True)
    return 1 if row["failed_batches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
