"""Evaluation helpers for the random and greedy GridWorld baselines."""

from collections.abc import Sequence
from dataclasses import dataclass

from environments.grid_world import GridWorld
from evaluation.policies import BASELINES, make_baseline
from evaluation.runner import evaluate


@dataclass(frozen=True)
class EvaluationResult:
    """Mean per-episode metrics for one policy across a set of seeds."""

    mean_cumulative_reward: float
    mean_episode_length: float
    success_rate: float


def evaluate_baselines(
    episode_seeds: Sequence[int],
    grid_size: int = 5,
    num_agents: int = 2,
    max_cycles: int = 100,
) -> dict[str, EvaluationResult]:
    """Compare both baselines using the same environment seed for each episode.

    Cumulative reward is averaged across agents within each episode, then averaged
    across episodes. For CSV export, several runs and charts, use
    :func:`evaluation.benchmark.run_benchmark`.
    """
    if not episode_seeds:
        raise ValueError("episode_seeds must contain at least one seed")

    env = GridWorld(grid_size=grid_size, num_agents=num_agents, max_cycles=max_cycles)
    results = {}
    for name in BASELINES:
        episodes = evaluate(env, make_baseline(name, env.possible_agents), episode_seeds, name)
        count = len(episodes)
        results[name] = EvaluationResult(
            mean_cumulative_reward=sum(episode.reward for episode in episodes) / count,
            mean_episode_length=sum(episode.length for episode in episodes) / count,
            success_rate=sum(episode.success for episode in episodes) / count,
        )
    return results


def main() -> None:
    """Run a small reproducible baseline comparison."""
    results = evaluate_baselines(range(20))
    for name, result in results.items():
        print(
            f"{name}: reward={result.mean_cumulative_reward:.2f}, "
            f"length={result.mean_episode_length:.2f}, "
            f"success_rate={result.success_rate:.0%}"
        )


if __name__ == "__main__":
    main()
