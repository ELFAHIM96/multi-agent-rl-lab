"""Episode loop that trains a multi-agent DQN (IDQN or PS-DQN) on GridWorld."""

import logging
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from algorithms import MultiAgentDQN, algorithm_name, count_parameters, make_algorithm
from environments.grid_world import GridWorld
from environments.rollout import Step, play_episode
from training.config import ExperimentConfig
from training.metrics import CSVMetricsWriter, EpisodeMetrics
from utils.device import select_device
from utils.seeding import TRAINING_SEED_BOUND, seed_everything

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.yaml"
METRICS_FILE = "metrics.csv"
CHECKPOINT_DIR = "checkpoints"
LATEST = "latest"
_CHECKPOINT_PATTERN = re.compile(r"episode_(\d+)\.pt")


class Trainer:
    """Run training episodes and record their metrics, config and checkpoints.

    The trainer only moves data between the environment and the algorithm: action
    selection, transition storage and learning updates all happen inside the
    algorithm chosen by the agent config (:func:`algorithms.make_algorithm`), Independent
    or Parameter-Sharing DQN, and its :class:`DQNAgent` learners.

    One seed controls the whole run. Agent learners and environment resets each get
    their own seed stream derived from it, so the same configuration reproduces the
    same metrics and weights on the same machine and device.

    Typical use::

        trainer = Trainer(ExperimentConfig.from_yaml(env_path, dqn_path, training_path))
        history = trainer.train()

    ``train`` writes into the output directory:

    - ``config.yaml``: the resolved configuration, reusable as all three config files;
    - ``metrics.csv``: one :class:`EpisodeMetrics` row per episode;
    - ``checkpoints/episode_<n>.pt``: every ``checkpoint_interval`` episodes and at
      the end, with each learner's networks, optimiser and counters.

    After :meth:`train`, ``training_time_s`` holds the wall-clock time it took.
    """

    def __init__(self, config: ExperimentConfig, output_dir: str | Path | None = None) -> None:
        """Build the environment and the algorithm's learners.

        Args:
            config: The experiment to run.
            output_dir: Where to write results; defaults to ``config.training.output_dir``
                with any ``{seed}`` placeholder replaced by the run's seed.
        """
        self.config = config
        self.output_dir = Path(
            output_dir or config.training.output_dir.format(seed=config.training.seed)
        )
        self.device = select_device(config.training.device)

        seed = config.training.seed
        if seed is not None:
            seed_everything(seed)
        agent_seed, environment_seed = np.random.SeedSequence(seed).spawn(2)

        self.env = GridWorld(**config.environment)
        self.algorithm: MultiAgentDQN = make_algorithm(
            self.env,
            config.agent,
            seed=int(agent_seed.generate_state(1)[0]),
            device=self.device,
        )
        self._environment_rng = np.random.default_rng(environment_seed)
        self._recent_successes: deque[bool] = deque(maxlen=config.training.success_window)
        self.total_steps = 0
        self.episodes_completed = 0
        self.training_time_s = 0.0

    def train(self) -> list[EpisodeMetrics]:
        """Run every configured episode and return their metrics, in order."""
        if self.episodes_completed:
            raise RuntimeError("train has already run; create a new Trainer")
        settings = self.config.training
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_config()
        self.algorithm.train()
        logger.info(
            "Training %d agents with %s (%d parameters) on %s for %d episodes; writing to %s",
            len(self.algorithm.agents),
            algorithm_name(self.config.agent),
            count_parameters(self.algorithm),
            self.device,
            settings.num_episodes,
            self.output_dir,
        )

        start = time.perf_counter()
        history = []
        interval = settings.checkpoint_interval
        with CSVMetricsWriter(self.output_dir / METRICS_FILE, self.env.possible_agents) as writer:
            for episode in range(1, settings.num_episodes + 1):
                metrics = self.run_episode()
                writer.write(metrics)
                history.append(metrics)

                if episode % settings.log_interval == 0:
                    self._log(metrics)
                if (interval and episode % interval == 0) or episode == settings.num_episodes:
                    self.save_checkpoint()
        self.training_time_s = time.perf_counter() - start
        logger.info("Trained %d episodes in %.1f s", settings.num_episodes, self.training_time_s)
        return history

    def run_episode(self) -> EpisodeMetrics:
        """Play one training episode, storing transitions and learning as it goes."""
        train_frequency = self.config.training.train_frequency
        losses: list[float] = []

        def learn(step: Step) -> None:
            self.algorithm.observe(
                step.observations,
                step.actions,
                step.rewards,
                step.next_observations,
                step.terminations,
                step.truncations,
            )
            self.total_steps += 1
            if self.total_steps % train_frequency == 0:
                losses.extend(loss for loss in self.algorithm.update().values() if loss is not None)

        seed = int(self._environment_rng.integers(TRAINING_SEED_BOUND))
        outcome = play_episode(self.env, self.algorithm.act, seed, on_step=learn)

        self._recent_successes.append(outcome.success)
        self.episodes_completed += 1
        return EpisodeMetrics(
            episode=self.episodes_completed,
            total_steps=self.total_steps,
            episode_length=outcome.length,
            episode_reward=outcome.reward,
            agent_rewards=outcome.returns,
            loss=sum(losses) / len(losses) if losses else math.nan,
            epsilon=float(np.mean([agent.epsilon for agent in self.algorithm.learners.values()])),
            success=outcome.success,
            success_rate=sum(self._recent_successes) / len(self._recent_successes),
        )

    def save_config(self) -> Path:
        """Write the resolved configuration to ``config.yaml`` and return its path."""
        path = self.output_dir / CONFIG_FILE
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.config.to_dict(), file, sort_keys=False)
        return path

    def save_checkpoint(self) -> Path:
        """Save every learner's state after the current episode and return the file path."""
        path = self.output_dir / CHECKPOINT_DIR / checkpoint_name(self.episodes_completed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "episode": self.episodes_completed,
                "total_steps": self.total_steps,
                "config": self.config.to_dict(),
                "agents": self.algorithm.state_dict(),
            },
            path,
        )
        return path

    def _log(self, metrics: EpisodeMetrics) -> None:
        logger.info(
            "episode %d | steps %d | length %d | reward %.2f | success rate %.2f "
            "| loss %.4f | epsilon %.3f",
            metrics.episode,
            metrics.total_steps,
            metrics.episode_length,
            metrics.episode_reward,
            metrics.success_rate,
            metrics.loss,
            metrics.epsilon,
        )


def load_checkpoint(
    path: str | Path, algorithm: MultiAgentDQN, device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """Load a checkpoint saved by :meth:`Trainer.save_checkpoint` into ``algorithm``.

    Returns the whole checkpoint, so callers can read its episode, step count and
    configuration.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    algorithm.load_state_dict(checkpoint["agents"])
    return checkpoint


def checkpoint_name(episode: int) -> str:
    """Return the file name of the checkpoint saved after ``episode``."""
    return f"episode_{episode:06d}.pt"


def latest_checkpoint(run_dir: str | Path) -> Path:
    """Return the checkpoint of a training run with the highest episode number."""
    checkpoints = {
        int(match.group(1)): path
        for path in (Path(run_dir) / CHECKPOINT_DIR).glob("episode_*.pt")
        if (match := _CHECKPOINT_PATTERN.fullmatch(path.name))
    }
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoints in {Path(run_dir) / CHECKPOINT_DIR}")
    return checkpoints[max(checkpoints)]


def resolve_checkpoint(run_dir: str | Path, checkpoint: str = LATEST) -> Path:
    """Return ``run_dir``'s latest checkpoint, or the one named ``checkpoint``."""
    if checkpoint == LATEST:
        return latest_checkpoint(run_dir)
    path = Path(run_dir) / CHECKPOINT_DIR / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path
