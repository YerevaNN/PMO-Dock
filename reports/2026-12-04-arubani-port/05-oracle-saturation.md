# Where the oracle's ceiling actually is, and why the job shape barely moves it

**Machine:** `arubani` (see `../MACHINES.md`). 2026-12-05.

**Status: measured**, jobs `500352`, `500357`, `500359`, `500361`, against array `500310`.

**This supersedes `04-resource-utilisation.md` §3.** That section recommended repacking the
sweep into 4 tasks × 32 CPUs to get all 12 grid combinations into one wave. The
reasoning was sound and the conclusion is wrong: the throughput it assumed would follow
from more docking slots does not. The shape change is harmless but pointless, and §3's
own caveat — *"the projection 'if throughput tracks slots' is the same assumption that was
wrong once already"* — turned out to be the operative sentence.

---

## The headline

**~16 oracle calls/s on ~128 cores is the ceiling for the molecules this benchmark
generates, and almost nothing about how the cores are carved changes it.**

| Shape | cores | calls/s |
|---|---|---|
| 1 oracle process, one allocation | 120 | **13.9** |
| 2 oracle processes, one allocation | 120 | **16.0** |
| 4 oracle processes, one allocation | 120 | **16.0** |
| 8 oracle processes, one allocation | 120 | **16.2** |
| 8 separate 16-CPU jobs (array `500310`, real sweep) | 128 | **16.18** |

Every row but the first is the same number. The only shape that costs anything is
running a **single** oracle process, which is 14% down, and two processes recovers all of
it. The eight-job array we already run is, within noise, optimal.

So the question "one big job or many small ones?" has the answer "it does not matter" —
which is only worth knowing because three plausible-sounding arguments said otherwise,
and two of them were mine.

---

## 1. The saturation curve

Job `500352`, repeated as `500357` (the two agree within 4%). One oracle, 128 CPUs, no
GPU — the oracle never touches the card, and measuring it alone is what makes the ceiling
a number rather than an inference.

| clients × batch | molecules in flight | calls/s |
|---|---|---|
| 1 × 64 | 64 | 19.0 |
| 2 × 64 | 128 | 29.4 |
| 4 × 64 | 256 | **34.0** |
| 8 × 64 | 512 | 35.2 |
| 16 × 64 | 1024 | 36.2 |

Flat from ~256 molecules in flight. `load1` peaked at 137 on 128 cores, so it is
CPU-bound at the knee: past that point more concurrency buys nothing.

**Only the product matters.** The same in-flight count reached by more clients or by
bigger batches gives the same throughput — 8×64 = 35.2 against 4×128 = 34.9; 1×64 = 19.0
against 4×16 = 20.7. This was worth testing because `docking.py` has two concurrency
knobs that do not line up (`MAX_CONCURRENT_DOCKING` wraps `qvina02` only, while the
per-request pool is `min(len(smiles_list), 200)` and `gen_3d` runs inside it but outside
the semaphore), so a convoy was plausible. There is no convoy. **One knob, not two.**

---

## 2. The measurement that changed every conclusion

The curve above was taken on 16 small drug molecules. Repeating the same load points on
**molecules REINVENT4 actually generated** (a shard's `history.csv`, job `500357`):

| load point | built-in pool | real generated | ratio |
|---|---|---|---|
| 8 clients × 64 | 35.2 calls/s | **15.8** | 2.2× |
| 3 clients × 64 | 33.2 calls/s | **13.0** | 2.6× |

`gen_3d` is roughly half an oracle call and its cost scales with molecular complexity, so
a throughput measured on aspirin and caffeine is not a throughput. **Every comparison
with a real run has to use real molecules**, and `loadtest_oracle.py --smiles-file` exists
so that this is the easy thing to do.

---

## 3. Two hypotheses tested and killed

**"The node is over-committed, so fewer docking slots would be faster."** Job `500359`
swept the semaphore from 0.5× to 2.0× cores on real molecules:

| slots | calls/s | load peak |
|---|---|---|
| 30 | 8.2 | 98 |
| 45 | 11.0 | 103 |
| 60 | 12.1 | 114 |
| 75 | 14.2 | 127 |
| 90 (the default) | 14.3 | 135 |
| 120 | 15.4 | 148 |

It plateaus from ~75 on and never turns over; the best point ran at load 148 on 120
cores. Over-commitment is not costing anything, **the 1.5× default is already in the
plateau, and the slot count is not a lever.** A corollary: dropping `NUM_CPU_DOCK` to 1
to double the slots — floated on the strength of the `--cpu` measurement in `04` §1 —
would buy nothing, because it extrapolates past a curve that is already flat.

**"One Flask process is the ceiling, because eight allocations meant eight GILs."** Job
`500361` varied *only* the number of oracle processes inside one allocation, holding
cores (120), total docking slots (90) and molecules in flight (512) constant:

| oracle processes | slots each | calls/s |
|---|---|---|
| 1 | 90 | 13.9 |
| 2 | 45 | 16.0 |
| 4 | 22 | 16.0 |
| 8 | 11 | 16.2 |

Partly true and much smaller than claimed: the interpreter costs **14%**, all of it
recovered by the second process, nothing after. Not the 1.23× the array appeared to have.

---

## 4. The arithmetic error that created the puzzle

The array's throughput was quoted in this session's analysis as **19.4 calls/s**, from
per-shard 2.42 calls/s × 8 shards. That is wrong. The eight shards started together but
finished **15 minutes apart** (`sacct -j 500310 --format=Start,End`): 20:35:11 to
20:50:34. Multiplying a per-shard rate by the shard count assumes all eight ran for the
whole window, and they did not.

```
8 shards × 9000 calls = 72,000 calls
window 19:36:25 → 20:50:34 = 4449 s
true aggregate = 16.18 calls/s
```

Against the measured 16.20 calls/s for 8 oracle processes in one allocation. The gap that
three jobs were spent chasing did not exist: **it was an artefact of dividing by the wrong
wall time.**

The general form of the mistake is worth keeping, because it is easy to repeat: **a
per-task rate times a task count is not an aggregate throughput unless the tasks are
concurrent for the whole window.** Use total work over total wall clock, from `Start` and
`End`, never `Elapsed` of one task.

---

## 5. What to actually do

**Leave the job shape alone.** The current array is at the ceiling. `04` §3's repacking
into 4 × 32 CPUs is neither better nor worse; it is already committed and not worth
reverting, but nothing should be rebuilt around it.

**If a job ever does run one consolidated oracle, give it two processes.** That is the
only free 14% found here.

**Do not request the full 128-CPU cap for anything routine.** Job `500357` sat at
`QOSMaxCpuPerUserLimit` behind an 8-CPU probe from another session, because 128 + 8 > 128.
At 120 CPUs the same experiment (`500359`) ran alongside that session's jobs and cost 6%
of the cores. The cap is shared across everything the account runs, sessions included.

**The real lever is the cost of a call, not the shape of the job.** At ~16 calls/s a
108,000-call sweep is ~1.9 h of oracle time whatever the layout. The things that move
that number are making calls cheaper — the seeded RDKit `gen_3d` backend measured at
5–13% faster in `../2026-12-05-oracle-determinism/` is the live candidate — or issuing
fewer of them.

---

## Files

| File | What |
|---|---|
| `benchmark/tests/loadtest_oracle.py` | HTTP load generator; `--smiles-file` reads a run's `history.csv` so load points and real runs are the same measurement |
| `benchmark/slurm/oracle_saturation.slurm` | The curve: clients arm, batch arm, real-molecule arm, plus a per-second `obabel`/`qvina02`/load trace sliced per load point |
| `benchmark/slurm/oracle_slots.slurm` | `MAX_CONCURRENT_DOCKING` swept 0.5×–2.0× cores on real molecules |
| `benchmark/slurm/oracle_processes.slurm` | Oracle process count varied at constant cores, slots and in-flight load |

**A bug in the first instrument, for the record.** `pgrep -c` prints `0` *and* exits 1
when nothing matches, so a `|| echo 0` fallback fires as well and splits the record across
two lines. Job `500352`'s trace lost 348 of 416 rows to it. The throughput numbers were
never affected — they are measured client-side — but a stage-concurrency conclusion drawn
from that first trace would have been drawn from 16% of the data without saying so.
