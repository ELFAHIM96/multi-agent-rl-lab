#!/usr/bin/env python
"""Train Independent or Parameter-Sharing DQN on GridWorld from YAML configuration files.

The agent config picks the algorithm: ``parameter_sharing: true`` trains PS-DQN.

Examples::

    python scripts/train.py
    python scripts/train.py --episodes 50 --seed 1 --device cpu --output-dir results/quick

To rerun a finished experiment, pass its saved ``config.yaml`` as all three files.
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from training import ExperimentConfig, Trainer

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line; options left out keep the values from the YAML files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment-config", type=Path, default=CONFIG_DIR / "environment.yaml")
    parser.add_argument("--agent-config", type=Path, default=CONFIG_DIR / "dqn.yaml")
    parser.add_argument("--training-config", type=Path, default=CONFIG_DIR / "training.yaml")
    parser.add_argument("--episodes", type=int, help="override training.num_episodes")
    parser.add_argument("--seed", type=int, help="override training.seed")
    parser.add_argument("--device", help="override training.device")
    parser.add_argument("--output-dir", help="override training.output_dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the configuration, apply command-line overrides and train."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = ExperimentConfig.from_yaml(
        args.environment_config, args.agent_config, args.training_config
    )
    overrides = {
        "num_episodes": args.episodes,
        "seed": args.seed,
        "device": args.device,
        "output_dir": args.output_dir,
    }
    training = replace(
        config.training, **{key: value for key, value in overrides.items() if value is not None}
    )
    trainer = Trainer(replace(config, training=training))
    history = trainer.train()

    final = history[-1]
    logging.info(
        "Finished %d episodes: success rate %.2f over the last %d episodes; results in %s",
        final.episode,
        final.success_rate,
        min(training.success_window, final.episode),
        trainer.output_dir,
    )


if __name__ == "__main__":
    main()
