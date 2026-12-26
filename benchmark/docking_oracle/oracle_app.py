#!/usr/bin/env python3

"""
Flask service for DockingOracle predictions.

Moved under `benchmark/docking_oracle/` so the benchmark owns the oracle.
"""

import traceback
import resource
from flask import Flask, request, jsonify

from benchmark.docking_oracle.docking import (
    ANTITARGET_RECEPTORS,
    TARGET_BOX,
    DockingOracle,
    antitarget_dock_settings,
)


try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print(f"Current file descriptor limits: soft={soft}, hard={hard}")
    target_limit = min(65536, hard) if hard > 0 else 65536
    resource.setrlimit(resource.RLIMIT_NOFILE, (target_limit, hard))
    new_soft, new_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print(f"File descriptor limit set to: soft={new_soft}, hard={new_hard}")
except (ValueError, OSError) as e:
    print(f"Warning: Could not increase file descriptor limit: {e}")
except Exception as e:
    print(f"Warning: Unexpected error setting file descriptor limit: {e}")


app = Flask(__name__)
oracles = {}
TARGETS = sorted(TARGET_BOX.keys())


# Why a target failed to initialize, so /health can say so instead of only omitting it.
init_failures: dict[str, str] = {}


def initialize_oracles(exhaustiveness=None):
    global oracles
    if exhaustiveness is not None:
        print(f"Initializing oracles with exhaustiveness={exhaustiveness}")
    init_failures.clear()
    for target in TARGETS:
        try:
            oracles[target] = DockingOracle(target, exhaustiveness)
            print(f"Initialized {target} oracle")
        except Exception as e:
            init_failures[target] = f"{type(e).__name__}: {e}"
            print(f"Error initializing {target}: {e}")
            traceback.print_exc()
    print(f"Oracle service ready: {len(oracles)} targets initialized")

    # ADDED 2026-12-09. This loop swallows a per-target failure on purpose -- one bad
    # receptor should not deny the other ten -- but when EVERY target fails it used to
    # serve anyway, and /health answered 200 because it reports the process, not the
    # receptors. Job 432161 drove such an oracle for three seconds and recorded 160 HTTP
    # 400s per load point as throughput data: 14,311 calls/s from an oracle that had
    # nothing loaded. An empty oracle can serve no request it will ever be sent, so it
    # refuses to start instead, where the launchers' existing "oracle died during
    # startup" gate catches it.
    if not oracles:
        detail = "\n".join(f"  {t}: {why}" for t, why in sorted(init_failures.items()))
        raise RuntimeError(
            "refusing to serve: 0 of "
            f"{len(TARGETS)} targets initialized. Every receptor failed:\n{detail}\n"
            "A common cause is docking scratch: it is built under OUT_DIR (or "
            "DOCKING_TMP_DIR). See DockingOracle._make_temp_dir."
        )


@app.route("/health", methods=["GET"])
def health():
    repeats, agg = antitarget_dock_settings()
    return jsonify(
        {
            # "healthy" means the process is up AND at least one receptor loaded;
            # initialize_oracles refuses to start with none. `failed_targets` is here so a
            # caller can tell a PARTIAL failure from a complete load without reading the
            # oracle's log -- the case /health could not previously express.
            "status": "healthy" if not init_failures else "degraded",
            "initialized_targets": list(oracles.keys()),
            "failed_targets": dict(sorted(init_failures.items())),
            "antitarget_receptors": sorted(ANTITARGET_RECEPTORS),
            "antitarget_dock_repeats": repeats,
            "antitarget_dock_agg": agg,
            "exhaustiveness_by_target": {
                t: oracles[t].exhaustiveness for t in sorted(oracles.keys())
            },
        }
    )


@app.route("/predict/<target>", methods=["POST"])
def predict(target):
    if target not in oracles:
        return (
            jsonify(
                {"error": f"Target {target} not available. Available targets: {list(oracles.keys())}"}
            ),
            400,
        )

    try:
        data = request.get_json()
        if not data or "smiles" not in data:
            return jsonify({'error': 'Missing "smiles" key in request body'}), 400

        smiles_list = data["smiles"]
        if not isinstance(smiles_list, list):
            return jsonify({"error": '"smiles" must be a list'}), 400

        seed = data.get("seed", 0)
        oracle = oracles[target]
        print(f"[oracle_app] Received batch for target {target}: {len(smiles_list)} molecules, seed={seed}")
        scores = oracle.predict(smiles_list, seed)
        print(f"[oracle_app] Completed batch for target {target}: {len(smiles_list)} molecules scored")
        return jsonify({"target": target, "scores": scores, "count": len(scores)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


@app.route("/targets", methods=["GET"])
def list_targets():
    return jsonify({"targets": list(oracles.keys())})


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="DockingOracle Flask Service")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--exhaustiveness", type=int, default=None)
    args = parser.parse_args()
    initialize_oracles(exhaustiveness=args.exhaustiveness)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()

