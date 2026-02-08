#!/usr/bin/env python
"""Benchmark Random, Greedy and trained IDQN and PS-DQN agents on the same evaluation episodes.

Examples::

    for seed in 0 1 2; do python scripts/train.py --seed $seed; done
    python scripts/evaluate.py
    python scripts/evaluate.py --algorithms random greedy --episodes 20

Results, CSV tables and charts go to the evaluation config's ``output_dir``.
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from evaluation import load_benchmark_config, run_benchmark

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options left out keep the values from the YAML files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment-config", type=Path, default=CONFIG_DIR / "environment.yaml")
    parser.add_argument("--evaluation-config", type=Path, default=CONFIG_DIR / "evaluation.yaml")
    parser.add_argument("--algorithms", nargs="+", help="override evaluation.algorithms")
    parser.add_argument("--runs", nargs="+", help="override evaluation.runs (glob patterns)")
    parser.add_argument("--checkpoint", help="override evaluation.checkpoint")
    parser.add_argument("--episodes", type=int, help="override evaluation.num_episodes")
    parser.add_argument("--seed", type=int, help="override evaluation.seed")
    parser.add_argument("--device", help="override evaluation.device")
    parser.add_argument("--output-dir", help="override evaluation.output_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the configuration, apply command-line overrides and run the benchmark."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    environment, config = load_benchmark_config(args.environment_config, args.evaluation_config)
    overrides = {
        "algorithms": args.algorithms,
        "runs": args.runs,
        "checkpoint": args.checkpoint,
        "num_episodes": args.episodes,
        "seed": args.seed,
        "device": args.device,
        "output_dir": args.output_dir,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    config = replace(config, **overrides)
    result = run_benchmark(environment, config)
    logging.info("Results written to %s", result.output_dir)


if __name__ == "__main__":
    main()
