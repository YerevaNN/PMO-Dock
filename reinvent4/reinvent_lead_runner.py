#!/usr/bin/env python
"""Run REINVENT4's de-novo RNN on PMO-Dock lead tasks.

The lead task asks for molecules that stay within a Tanimoto radius of a known active
while docking better. This runner uses the same ``.reinvent`` RNN that produces the hit
and spec rows, so REINVENT4 appears on the leaderboard as one algorithm across all three
task families, as every other method in the benchmark does.

The RNN is de novo: it takes no seed as model input. The lead reaches it only through
``inception``'s experience-replay memory, and the similarity constraint is carried
entirely by the reward. The prior's 34-token vocabulary cannot spell every lead, so
``reinvent4/inception_seed.py`` decides what is actually seeded and each run records the
outcome in its own ``inception_seed.json``.

Directory layout matches ``saturn/saturn_lead_runner.py``, with the similarity threshold
as the outermost sweep level because it changes the task rather than a hyper-parameter:
``<log_dir>/sim_thr-T/start_mol_idx-K/<protein>/seed-N/``. The ``sim_thr-`` naming
follows ``genmol/genmol_lead_runner.py``.

Example:

    python reinvent4/reinvent_lead_runner.py \
      --config_file reinvent4/configs/lead_reinvent.json \
      --oracle_name parp1 --start_mol_idx 0 1 2 --seeds 0 1 2 \
      --sim_thresholds 0.6 --max_oracle_calls 1000
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.actives_loader import lead_seed_smiles  # noqa: E402
from reinvent4.inception_seed import (  # noqa: E402
    SEED_OMITTED,
    inception_seed_for,
)
from benchmark.experiment_utils import get_job_dir, get_log_dir  # noqa: E402
from reinvent4.runner_common import (  # noqa: E402
    MAX_STEPS_SLACK,
    apply_warmup_stage,
    check_budget_spent,
    expand_hparams,
    infer_n_gpus,
    pmodock_params,
    round_robin_device,
    run_all,
    set_budget,
    write_config,
)

def prior_path(prior_file: str) -> str:
    """Absolute path of a REINVENT prior named the way a config names it.

    REINVENT4 resolves a dotted key such as ``.reinvent`` through its own
    ``prior_registry``, and the mapping is not a simple string transform. Reading the
    registry means our pre-run checks load exactly the checkpoint the run will load.
    """
    if not prior_file.startswith("."):
        return prior_file
    from reinvent.utils.prior_registry import prior_registry

    try:
        return str(prior_registry[prior_file])
    except KeyError:
        raise SystemExit(
            f"unknown prior key {prior_file!r}; REINVENT4 knows {sorted(prior_registry)}"
        ) from None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True, type=str)
    parser.add_argument("--oracle_name", nargs="+", required=True, type=str)
    parser.add_argument("--start_mol_idx", nargs="+", required=True, type=int)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument(
        "--sim_thresholds",
        nargs="+",
        type=float,
        default=[0.6],
        help="Minimum Tanimoto similarity to the lead; one run per value (default: 0.6).",
    )
    parser.add_argument("--max_oracle_calls", required=True, type=int)
    parser.add_argument("--reward_type", type=str, default="geam", choices=["geam", "hit"])
    parser.add_argument("--hparam_config", type=str, default=None)
    parser.add_argument("--oracle_url", type=str, default=None)
    parser.add_argument("--n_gpus", type=int, default=None)
    parser.add_argument("--max_workers", type=int, default=15)
    parser.add_argument("--search_range", type=int, nargs=2, default=None)
    parser.add_argument(
        "--max_steps_slack",
        type=int,
        default=None,
        help=(
            "Override the sampled-batches-per-budget-batch ceiling that bounds "
            "max_steps. Default: MAX_STEPS_SLACK. Raise it only to redo "
            "runs that the ceiling TRUNCATED -- a run that reaches its budget is "
            "budget-limited either way, so the ceiling does not change its result; a "
            "run that does not is not comparable with one that does. SLURM walltime is "
            "then the only runaway guard, so pair this with an explicit --time."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    oracle_url = args.oracle_url or os.environ.get("DOCKING_VINA_URL")
    if not oracle_url:
        raise SystemExit(
            "Set --oracle_url or DOCKING_VINA_URL. Start the service with "
            "./benchmark/docking_oracle/start_oracle.sh"
        )

    project_root = os.environ.get("PROJECT_ROOT") or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
    config_path = args.config_file
    if not os.path.isabs(config_path):
        config_path = os.path.join(project_root, config_path)
    with open(config_path, "r", encoding="utf-8") as fh:
        base_config = json.load(fh)

    if args.hparam_config:
        hparam_path = args.hparam_config
        if not os.path.isabs(hparam_path):
            hparam_path = os.path.join(project_root, "reinvent4", hparam_path)
        configs = expand_hparams(base_config, hparam_path)
    else:
        configs = [base_config]

    if args.search_range is not None:
        configs = configs[args.search_range[0] : args.search_range[1]]

    get_job_dir(args.hparam_config is not None, cat="reinvent4-lead")
    n_gpus = infer_n_gpus(args.n_gpus)

    model_name = os.path.splitext(os.path.basename(args.config_file))[0]
    # (config path, seed): the seed cannot live in the config -- REINVENT4's
    # ReinventConfig forbids the key. See reinvent4/reinvent_launch.py.
    jobs: list[tuple[str, int]] = []
    device_counter = 0

    for config in configs:
        log_dir = get_log_dir(
            method="reinvent4",
            model_name=model_name,
            exp_name="exp",
            suffix="-hparam" if args.hparam_config else "",
        )
        os.makedirs(log_dir, exist_ok=True)

        for sim_thr in args.sim_thresholds:
            if not 0.0 <= sim_thr <= 1.0:
                raise SystemExit(f"--sim_thresholds must lie in [0, 1], got {sim_thr}")
            thr_dir = os.path.join(log_dir, f"sim_thr-{sim_thr}")
            os.makedirs(thr_dir, exist_ok=True)

            for start_mol_idx in args.start_mol_idx:
                idx_dir = os.path.join(thr_dir, f"start_mol_idx-{start_mol_idx}")
                os.makedirs(idx_dir, exist_ok=True)

                for oracle in args.oracle_name:
                    lead = lead_seed_smiles(oracle, start_mol_idx)
                    oracle_dir = os.path.join(idx_dir, oracle)
                    os.makedirs(oracle_dir, exist_ok=True)

                    for seed in args.seeds:
                        seed_dir = os.path.join(oracle_dir, f"seed-{seed}")
                        os.makedirs(seed_dir, exist_ok=True)

                        cfg = copy.deepcopy(config)
                        # The RNN never reads this file as model input -- the lead is
                        # handed to inception below -- but it is written so that every
                        # run directory records the lead it was given.
                        smiles_name = "seed.smi"
                        seed_input = lead
                        smiles_path = os.path.join(seed_dir, smiles_name)
                        with open(smiles_path, "w", encoding="utf-8") as fh:
                            fh.write(seed_input + "\n")

                        cfg["device"] = round_robin_device(device_counter, n_gpus)
                        device_counter += 1
                        cfg["tb_logdir"] = os.path.join(seed_dir, "tb")
                        cfg["parameters"]["summary_csv_prefix"] = os.path.join(seed_dir, "summary")
                        # De novo: the RNN takes no seed as INPUT. The lead reaches it
                        # only through inception's experience-replay memory, which
                        # run_staged_learning.py:290 honours for the Reinvent model and
                        # ignores for every other one. It must NOT go to
                        # `parameters.smiles_file`: the Reinvent parameters section does
                        # not declare that key and the config is extra="forbid".
                        #
                        # The prior's 34-token vocabulary cannot spell every lead, and
                        # inception.py:129 RAISES rather than skipping one it cannot
                        # tokenize -- so this choice decides whether the run starts at
                        # all. See reinvent4/inception_seed.py for the rule and the
                        # measurements behind it (job 435135).
                        seed_smiles, disposition, missing = inception_seed_for(
                            lead, prior_path(cfg["parameters"]["prior_file"])
                        )
                        # Self-describing run directory: whatever happened to the
                        # inception seed is recorded beside the config, so no analysis
                        # can later assume a run was seeded when it was not.
                        with open(
                            os.path.join(seed_dir, "inception_seed.json"),
                            "w",
                            encoding="utf-8",
                        ) as fh:
                            json.dump(
                                {
                                    "lead": lead,
                                    "disposition": disposition,
                                    "missing_tokens": missing,
                                    "seeded_with": seed_smiles,
                                },
                                fh,
                                indent=2,
                            )
                        if disposition == SEED_OMITTED:
                            # Run without inception rather than crash or neutralise.
                            # `purge_memories` is irrelevant here; the key is simply
                            # absent, which REINVENT4 treats as "no replay memory".
                            logging.warning(
                                "%s mol %d: lead needs tokens %s that the prior lacks "
                                "and stereo-stripping does not fix; running WITHOUT "
                                "inception seeding",
                                oracle,
                                start_mol_idx,
                                missing,
                            )
                            cfg.pop("inception", None)
                        else:
                            inception_path = os.path.join(
                                seed_dir, "inception_seed.smi"
                            )
                            with open(
                                inception_path, "w", encoding="utf-8"
                            ) as fh:
                                fh.write(seed_smiles + "\n")
                            cfg.setdefault("inception", {})[
                                "smiles_file"
                            ] = inception_path
                        cfg["stage"][-1]["chkpt_file"] = os.path.join(seed_dir, "agent.chkpt")

                        params = pmodock_params(cfg)
                        params["target"] = oracle
                        params["oracle_url"] = oracle_url
                        params["history_path"] = os.path.join(seed_dir, "history.csv")
                        params["vina_seed"] = seed
                        # The reward measures similarity to the lead itself.
                        params["lead_smiles"] = lead
                        params["sim_thr"] = sim_thr
                        if not args.hparam_config:
                            params["reward_type"] = args.reward_type
                        # The de-novo RNN takes the slack the hit sweep measured.
                        set_budget(
                            cfg,
                            args.max_oracle_calls,
                            steps_slack=(
                                args.max_steps_slack
                                if args.max_steps_slack is not None
                                else MAX_STEPS_SLACK
                            ),
                        )
                        # AFTER set_budget, which assumes the last stage is the scoring
                        # one. Always called, enabled or not: it also strips the reserved
                        # `_warmup` key, which REINVENT4's extra="forbid" config would
                        # otherwise reject.
                        apply_warmup_stage(cfg, lead)

                        jobs.append((write_config(cfg, os.path.join(seed_dir, "config.json")), seed))

    logging.info("Running %d jobs with up to %d parallel workers", len(jobs), args.max_workers)
    failed = run_all(jobs, max_workers=args.max_workers)
    logging.info("Completed %d jobs, %d failed", len(jobs), failed)

    # A run that stops early exits 0 and writes a plausible history.csv, so the
    # only way to catch it is to count the rows. Job 500401 produced six such runs -- at
    # 16-54% of budget -- without one error between them.
    short = [
        c
        for cfg_path, _ in jobs
        if (c := check_budget_spent(
            os.path.join(os.path.dirname(cfg_path), "history.csv"), args.max_oracle_calls
        ))
    ]
    for complaint in short:
        logging.error("BUDGET NOT SPENT: %s", complaint)
    if short:
        logging.error(
            "%d of %d runs did not spend their oracle budget. Their metrics are computed "
            "over fewer calls than the benchmark specifies and are NOT comparable with "
            "runs that did.",
            len(short),
            len(jobs),
        )
    if failed or short:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
