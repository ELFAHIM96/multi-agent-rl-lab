"""Benchmark the baselines and trained IDQN and PS-DQN runs on the same evaluation episodes."""

import glob
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import pandas as pd
import yaml

from algorithms import MultiAgentDQN, algorithm_family, algorithm_key
from environments.grid_world import GridWorld
from evaluation.metrics import episodes_frame, summarize_algorithms, summarize_runs
from evaluation.plots import plot_comparison, plot_learning_curves
from evaluation.policies import (
    ALGORITHM_LABELS,
    ALGORITHMS,
    BASELINES,
    TRAINED_VARIANTS,
    load_run_config,
    load_trained_run,
    make_baseline,
)
from evaluation.runner import EpisodeResult, evaluate, evaluation_seeds
from training.config import ENVIRONMENT_SECTION, load_yaml_section
from training.trainer import CONFIG_FILE, LATEST, METRICS_FILE, resolve_checkpoint
from utils.device import select_device

logger = logging.getLogger(__name__)

EVALUATION_SECTION = "evaluation"
EPISODES_FILE = "episodes.csv"
RUNS_FILE = "runs.csv"
SUMMARY_FILE = "summary.csv"
COMPARISON_CHART = "comparison.png"
LEARNING_CURVES_CHART = "learning_curves.png"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Parameters of a benchmark; see ``configs/evaluation.yaml``."""

    num_episodes: int = 100
    seed: int = 0
    algorithms: tuple[str, ...] = ALGORITHMS
    runs: tuple[str, ...] = ("results/idqn_grid_world/seed_*",)
    checkpoint: str = LATEST
    device: str = "cpu"
    learning_curve_window: int = 20
    output_dir: str = "results/benchmark"

    def __post_init__(self) -> None:
        object.__setattr__(self, "algorithms", tuple(self.algorithms))
        object.__setattr__(self, "runs", tuple(self.runs))
        unknown = sorted(set(self.algorithms) - set(ALGORITHMS))
        checks = {
            "num_episodes must be positive": self.num_episodes > 0,
            "seed must be non-negative": self.seed >= 0,
            "algorithms must not be empty": bool(self.algorithms),
            f"unknown algorithms {unknown}; expected some of {list(ALGORITHMS)}": not unknown,
            "algorithms must not repeat": len(set(self.algorithms)) == len(self.algorithms),
            "learning_curve_window must be positive": self.learning_curve_window > 0,
        }
        for message, valid in checks.items():
            if not valid:
                raise ValueError(message)

    @classmethod
    def from_yaml(cls, path: str | Path, section: str = EVALUATION_SECTION) -> Self:
        """Load the ``section`` key of a YAML file; unknown keys raise ``TypeError``."""
        return cls(**load_yaml_section(path, section))

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a YAML-ready dictionary."""
        data = asdict(self)
        data["algorithms"] = list(self.algorithms)
        data["runs"] = list(self.runs)
        return data


@dataclass(frozen=True)
class BenchmarkResult:
    """Tables produced by :func:`run_benchmark`, also saved as CSV in ``output_dir``."""

    episodes: pd.DataFrame
    runs: pd.DataFrame
    summary: pd.DataFrame
    output_dir: Path


def find_runs(patterns: Sequence[str]) -> list[Path]:
    """Return the training run directories matching glob ``patterns``, sorted.

    A run directory is one holding a saved training ``config.yaml``. Runs are named
    after their directory, so two matched runs may not share a directory name.
    """
    runs = sorted(
        {
            Path(match)
            for pattern in patterns
            for match in glob.glob(pattern)
            if (Path(match) / CONFIG_FILE).is_file()
        }
    )
    if not runs:
        raise FileNotFoundError(f"no training runs match {list(patterns)}")
    names = [run.name for run in runs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"several runs share the directory names {duplicates}")
    return runs


def run_benchmark(
    environment: Mapping[str, Any],
    config: BenchmarkConfig,
    output_dir: str | Path | None = None,
) -> BenchmarkResult:
    """Evaluate every configured algorithm and write results, tables and charts.

    Every algorithm, and every training run, plays the same episodes: one per seed
    from :func:`evaluation.runner.evaluation_seeds`. Trained runs are restored from
    their checkpoints in evaluation mode, so they act greedily and do not learn. A
    run is benchmarked when its family, ``idqn`` or ``ps_dqn``, is among
    ``config.algorithms``, and reported under the variant it was trained as.

    Writes into ``output_dir`` (default ``config.output_dir``):

    - ``episodes.csv``: one row per algorithm, run and episode;
    - ``runs.csv``: metrics of each algorithm and run;
    - ``summary.csv``: metrics of each algorithm across its runs;
    - ``comparison.png``: a chart comparing the algorithms;
    - ``learning_curves.png``: training curves of the trained runs, if any;
    - ``config.yaml``: the environment, the benchmark config and the checkpoints used.
    """
    output_dir = Path(output_dir or config.output_dir)
    env = GridWorld(**environment)
    seeds = evaluation_seeds(config.seed, config.num_episodes)
    device = select_device(config.device)
    # Each benchmarked run's checkpoint, variant key, family and restored policy.
    checkpoints: dict[str, Path] = {}
    run_algorithms: dict[str, str] = {}
    trained: dict[Path, tuple[str, MultiAgentDQN]] = {}
    if any(algorithm in TRAINED_VARIANTS for algorithm in config.algorithms):
        for run in find_runs(config.runs):
            agent_config = load_run_config(run).agent
            family = algorithm_family(agent_config)
            if family not in config.algorithms:
                logger.info("Skipping %s: %s is not benchmarked", run.name, family)
                continue
            checkpoints[run.name] = resolve_checkpoint(run, config.checkpoint)
            run_algorithms[run.name] = algorithm_key(agent_config)
            policy = load_trained_run(run, environment, checkpoints[run.name].name, device)
            trained[run] = (family, policy)

    results: list[EpisodeResult] = []
    for algorithm in config.algorithms:
        if algorithm in BASELINES:
            policy = make_baseline(algorithm, env.possible_agents)
            results += evaluate(env, policy, seeds, algorithm)
            continue
        for run, (family, policy) in trained.items():
            if family != algorithm:
                continue
            logger.info(
                "Evaluating %s run %s from %s",
                ALGORITHM_LABELS[run_algorithms[run.name]],
                run.name,
                checkpoints[run.name],
            )
            results += evaluate(env, policy, seeds, run_algorithms[run.name], run=run.name)

    # Report in the configured order, with trained runs grouped by their variant.
    order = [
        name
        for algorithm in config.algorithms
        for name in TRAINED_VARIANTS.get(algorithm, (algorithm,))
    ]
    rank = {name: index for index, name in enumerate(order)}
    results.sort(key=lambda result: rank[result.algorithm])
    episodes = episodes_frame(results)
    runs = summarize_runs(episodes)
    summary = summarize_algorithms(episodes)

    output_dir.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(output_dir / EPISODES_FILE, index=False)
    runs.to_csv(output_dir / RUNS_FILE, index=False)
    summary.to_csv(output_dir / SUMMARY_FILE, index=False)
    with (output_dir / CONFIG_FILE).open("w", encoding="utf-8") as file:
        saved = {
            ENVIRONMENT_SECTION: dict(environment),
            EVALUATION_SECTION: config.to_dict(),
            "checkpoints": {name: str(path) for name, path in checkpoints.items()},
        }
        yaml.safe_dump(saved, file, sort_keys=False)

    plot_comparison(summary, runs, output_dir / COMPARISON_CHART)
    if trained:
        plot_learning_curves(
            {run.name: pd.read_csv(run / METRICS_FILE) for run in trained},
            output_dir / LEARNING_CURVES_CHART,
            config.learning_curve_window,
            algorithms=run_algorithms,
        )
    logger.info("Benchmark summary:\n%s", summary.to_string(index=False))
    return BenchmarkResult(episodes, runs, summary, output_dir)


def load_benchmark_config(
    environment_path: str | Path, evaluation_path: str | Path
) -> tuple[dict[str, Any], BenchmarkConfig]:
    """Load the evaluation environment and benchmark config from YAML files."""
    environment = load_yaml_section(environment_path, ENVIRONMENT_SECTION)
    return environment, BenchmarkConfig.from_yaml(evaluation_path)
