from __future__ import annotations

import os
import secrets
import time


def generate_random_hash(n_bytes: int = 8) -> str:
    """Short, filesystem-friendly random id."""
    n_bytes = int(n_bytes)
    if n_bytes <= 0:
        n_bytes = 8
    return secrets.token_hex(n_bytes)


def _next_exp_dir(parent_dir: str, prefix: str = "exp") -> str:
    os.makedirs(parent_dir, exist_ok=True)
    i = 0
    while True:
        candidate = os.path.join(parent_dir, f"{prefix}-{i}")
        if not os.path.exists(candidate):
            return candidate
        i += 1


def get_log_dir(
    method: str,
    model_name: str = "",
    exp_name: str = "exp",
    suffix: str = "",
    task_type: str | None = None,
    **_: object,
) -> str:
    """
    Standard log layout used across runners.

    Logs under:
      ${OUT_DIR}/<method>/<task_type>/<YYYY-MM-DD><suffix>/<exp-N>[/<model_name>]

    So a hyperparameter sweep writes ``.../hit/2026-12-04-hparam/exp-0/parp1/seed-0/``.

    ``suffix`` marks the *run mode* and so belongs to the date, matching ``get_job_dir``
    just below, which has always written ``<YYYY-MM-DD>-{hparam}``. It used to sit after
    the experiment number instead, where -- because every caller leaves ``model_name``
    empty by the remap below -- it produced a directory named literally ``-hparam``:
      ``.../hit/2026-12-04/exp-0/-hparam/parp1/seed-0/``

    One consequence worth knowing: ``exp-N`` numbering is per *date directory*, so sweeps
    and ordinary runs on the same day no longer share a counter and each starts at
    ``exp-0``. That is the intended reading -- a sweep's ``exp-3`` is a grid combination,
    an ordinary run's ``exp-3`` is the fourth run of the day, and they were never the
    same kind of thing.

    ``OUT_DIR`` defaults to ``$PROJECT_ROOT/results`` when set in the environment.

    Callers may pass only ``model_name`` (legacy runners) or explicit ``task_type``.
    """
    if task_type is None:
        task_type = model_name or "default"
        model_name = ""
    out_dir = os.environ.get("OUT_DIR", ".")
    date_str = time.strftime("%Y-%m-%d")
    base = os.path.join(out_dir, str(method), str(task_type), f"{date_str}{suffix}")
    exp_dir = _next_exp_dir(base, prefix=exp_name)
    model_name = str(model_name).strip()
    return os.path.join(exp_dir, model_name) if model_name else exp_dir


def get_job_dir(is_hparam_search: bool, cat: str = "jobs") -> str:
    """
    Directory for submitit / orchestration logs.

    Layout:
      ${OUT_DIR}/job_dirs/<cat>/<YYYY-MM-DD>-{hparam}/<hash>
    """
    out_dir = os.environ.get("OUT_DIR", ".")
    date_str = time.strftime("%Y-%m-%d")
    mode = "hparam" if is_hparam_search else ""
    base = os.path.join(out_dir, "job_dirs", str(cat), f"{date_str}-{mode}")
    return os.path.join(base, generate_random_hash(6))
