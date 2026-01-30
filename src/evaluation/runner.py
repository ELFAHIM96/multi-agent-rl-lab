"""Evaluation episodes: run a fixed policy on a fixed list of environment seeds."""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from environments.grid_world import GridWorld
from evaluation.policies import MultiAgentPolicy
from training.trainer import TRAINING_SEED_BOUND


def evaluation_seeds(seed: int, num_episodes: int) -> list[int]:
    """Return ``num_episodes`` distinct environment seeds derived from ``seed``.

    The seeds lie in ``[TRAINING_SEED_BOUND, 2 * TRAINING_SEED_BOUND)``, a range that
    training never draws from, so no evaluation episode repeats a training episode.
    Every algorithm and run in a benchmark is evaluated on this same list.
    """
    if num_episodes < 1:
        raise ValueError("num_episodes must be positive")
    rng = np.random.default_rng(seed)
    offsets = rng.choice(TRAINING_SEED_BOUND, size=num_episodes, replace=False)
    return [TRAINING_SEED_BOUND + int(offset) for offset in offsets]


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome of one evaluation episode.

    Attributes:
        algorithm: Name of the evaluated algorithm, such as ``"greedy"``.
        run: Training run the policy comes from; ``"baseline"`` for untrained policies.
        episode: Index of the episode in the evaluation, starting at 0.
        seed: Environment seed of the episode.
        reward: Return averaged over agents.
        length: Environment steps taken.
        success: Whether every agent's episode terminated rather than being truncated.
        duration_s: Wall-clock time of the episode, action selection included.
    """

    algorithm: str
    run: str
    episode: int
    seed: int
    reward: float
    length: int
    success: bool
    duration_s: float

    def to_row(self) -> dict[str, object]:
        """Return the result as one CSV row."""
        return asdict(self)


@dataclass(frozen=True)
class Step:
    """One simultaneous environment step, as passed to a ``run_episode`` callback."""

    observations: Mapping[str, np.ndarray]
    actions: Mapping[str, int]
    rewards: Mapping[str, float]
    next_observations: Mapping[str, np.ndarray]
    terminations: Mapping[str, bool]
    truncations: Mapping[str, bool]


StepCallback = Callable[[Step], None]


def run_episode(
    env: GridWorld,
    policy: MultiAgentPolicy,
    seed: int,
    on_step: StepCallback | None = None,
) -> tuple[float, int, bool]:
    """Play one episode without learning and return its reward, length and success.

    ``policy`` is reset with the episode's seed, so a stochastic policy such as the
    random baseline makes the same choices whenever the same seed comes back.
    ``on_step``, if given, receives every :class:`Step`, for example to record a
    trajectory; it observes the episode without changing it.
    """
    observations, _ = env.reset(seed=seed)
    policy.reset(seed=seed)
    returns = dict.fromkeys(env.possible_agents, 0.0)
    terminated_agents: set[str] = set()
    length = 0

    while env.agents:
        actions = policy.act({agent: observations[agent] for agent in env.agents})
        next_observations, rewards, terminations, truncations, _ = env.step(actions)
        if on_step is not None:
            on_step(
                Step(observations, actions, rewards, next_observations, terminations, truncations)
            )
        observations = next_observations
        length += 1
        for agent, reward in rewards.items():
            returns[agent] += reward
        terminated_agents.update(agent for agent, done in terminations.items() if done)

    success = terminated_agents == set(env.possible_agents)
    return sum(returns.values()) / len(returns), length, success


def evaluate(
    env: GridWorld,
    policy: MultiAgentPolicy,
    seeds: Sequence[int],
    algorithm: str,
    run: str = "baseline",
) -> list[EpisodeResult]:
    """Run one episode per seed and return the result of each, in seed order."""
    results = []
    for episode, seed in enumerate(seeds):
        start = time.perf_counter()
        reward, length, success = run_episode(env, policy, seed)
        duration = time.perf_counter() - start
        results.append(
            EpisodeResult(algorithm, run, episode, seed, reward, length, success, duration)
        )
    return results
