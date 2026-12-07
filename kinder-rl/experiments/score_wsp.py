"""Score an export from export_wsp.py on the RoboCode-parity held-out suite.

Uses the parity runs' settings: 100 episodes, random suite from the master seed file.
Run from weight-modeling's environment:
    cd $WM_ROOT && uv run python <this file> TASK EXPORT_DIR [--master-seed-file PATH]
"""

import argparse
import json
from pathlib import Path

from weight_modeling.offline_evaluation import evaluate_offline, evaluation_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("export", type=Path)
    parser.add_argument(
        "--master-seed-file", default="~/.config/weight-modeling/robocode-eval-master-seed"
    )
    parser.add_argument("--engine", default="docker")
    args = parser.parse_args()
    config = evaluation_config(
        args.task,
        architecture_file=args.export / "architecture.py",
        task_description="robocode",
        eval_episodes=100,
        eval_suite="random",
        eval_master_seed_file=args.master_seed_file,
        evaluation_timeout_s=14400,
        container_engine=args.engine,
    )
    result = evaluate_offline(config, args.export / "heldout", weights=args.export / "weights.npz")
    metrics = (result.get("evaluation") or {}).get("metrics", {})
    print(json.dumps({
        "status": result["status"],
        "error": result.get("error"),
        "successes": metrics.get("successes"),
        "episodes": metrics.get("episodes"),
    }))


if __name__ == "__main__":
    main()
