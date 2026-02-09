#!/usr/bin/env python
"""Record GridWorld episodes of Random, Greedy or trained DQN agents and animate them.

Examples::

    python scripts/visualize.py greedy
    python scripts/visualize.py idqn --run results/idqn_grid_world/seed_0 --episodes 3
    python scripts/visualize.py ps_dqn --run results/ps_dqn/seed_0
    python scripts/visualize.py random --show --no-gif

Episodes use evaluation seeds, which training never uses, so a trained policy is
shown on episodes it has not seen. Trained agents act greedily and do not learn.
"""

import argparse
import logging
from pathlib import Path

from algorithms import algorithm_family, algorithm_key
from environments.grid_world import GridWorld
from evaluation.policies import (
    ALGORITHMS,
    BASELINES,
    load_run_config,
    load_trained_run,
    make_baseline,
)
from evaluation.runner import evaluation_seeds
from training.config import ENVIRONMENT_SECTION, load_yaml_section
from training.trainer import LATEST
from utils.device import select_device
from visualization import record_episodes, save_gif, show

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
OUTPUT_DIR = Path("results") / "visualizations"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument(
        "--run", type=Path, help="training run directory (required for idqn and ps_dqn)"
    )
    parser.add_argument("--checkpoint", default=LATEST, help="'latest' or a checkpoint file name")
    parser.add_argument("--environment-config", type=Path, default=CONFIG_DIR / "environment.yaml")
    parser.add_argument("--episodes", type=int, default=1, help="episodes to record")
    parser.add_argument("--seed", type=int, default=0, help="seed of the evaluation episodes")
    parser.add_argument("--fps", type=int, default=4, help="animation frames per second")
    parser.add_argument("--device", default="cpu", help="device of a trained policy")
    parser.add_argument("--gif", type=Path, help=f"GIF path (default {OUTPUT_DIR}/<name>.gif)")
    parser.add_argument("--no-gif", action="store_true", help="do not write a GIF")
    parser.add_argument("--show", action="store_true", help="play in an interactive window")
    args = parser.parse_args(argv)
    if args.algorithm not in BASELINES and args.run is None:
        parser.error(f"--run is required to visualise {args.algorithm}")
    if args.no_gif and not args.show:
        parser.error("nothing to do: use --show, or drop --no-gif")
    return args


def main(argv: list[str] | None = None) -> None:
    """Record the requested episodes, then save and/or show their animation."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    environment = load_yaml_section(args.environment_config, ENVIRONMENT_SECTION)
    env = GridWorld(**environment)
    if args.algorithm not in BASELINES:
        agent_config = load_run_config(args.run).agent
        family = algorithm_family(agent_config)
        if family != args.algorithm:
            raise SystemExit(f"{args.run} is a {family} run, not {args.algorithm}")
        policy = load_trained_run(
            args.run, environment, args.checkpoint, select_device(args.device)
        )
        algorithm = algorithm_key(agent_config)
        name = f"{algorithm}_{args.run.name}"
    else:
        policy = make_baseline(args.algorithm, env.possible_agents)
        algorithm = name = args.algorithm

    seeds = evaluation_seeds(args.seed, args.episodes)
    trajectories = record_episodes(env, policy, seeds, algorithm)
    for trajectory in trajectories:
        logging.info(
            "Episode %d: %s after %d steps, reward %.2f",
            trajectory.episode,
            trajectory.final.status,
            trajectory.length,
            trajectory.final.reward,
        )

    if not args.no_gif:
        path = save_gif(trajectories, args.gif or OUTPUT_DIR / f"{name}.gif", fps=args.fps)
        logging.info("Animation written to %s", path)
    if args.show:
        show(trajectories, fps=args.fps)


if __name__ == "__main__":
    main()
