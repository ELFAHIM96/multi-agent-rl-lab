"""Evaluation helpers for the random and greedy GridWorld baselines."""

from collections.abc import Sequence
from dataclasses import dataclass

from agents.base_agent import BaseAgent
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from environments.grid_world import GridWorld


@dataclass(frozen=True)
class EvaluationResult:
    """Mean per-episode metrics for one policy across a set of seeds."""

    mean_cumulative_reward: float
    mean_episode_length: float
    success_rate: float


def _evaluate_policy(
    agent_type: type[BaseAgent],
    episode_seeds: Sequence[int],
    grid_size: int,
    num_agents: int,
    max_cycles: int,
) -> EvaluationResult:
    env = GridWorld(grid_size=grid_size, num_agents=num_agents, max_cycles=max_cycles)
    policies = {agent: agent_type() for agent in env.possible_agents}
    cumulative_rewards: list[float] = []
    episode_lengths: list[int] = []
    successes = 0

    for seed in episode_seeds:
        observations, _ = env.reset(seed=seed)
        for index, agent in enumerate(env.possible_agents):
            policies[agent].reset(seed=seed + index)

        episode_reward = 0.0
        episode_length = 0
        succeeded = False
        while env.agents:
            actions = {
                agent: policies[agent].act(observations[agent]) for agent in env.agents
            }
            observations, rewards, terminations, _, _ = env.step(actions)
            episode_reward += sum(rewards.values()) / len(rewards)
            episode_length += 1
            succeeded = all(terminations.values())

        cumulative_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        successes += int(succeeded)

    episode_count = len(episode_seeds)
    return EvaluationResult(
        mean_cumulative_reward=sum(cumulative_rewards) / episode_count,
        mean_episode_length=sum(episode_lengths) / episode_count,
        success_rate=successes / episode_count,
    )


def evaluate_baselines(
    episode_seeds: Sequence[int],
    grid_size: int = 5,
    num_agents: int = 2,
    max_cycles: int = 100,
) -> dict[str, EvaluationResult]:
    """Compare both baselines using the same environment seed for each episode.

    Cumulative reward is averaged across agents within each episode, then averaged
    across episodes.
    """
    if not episode_seeds:
        raise ValueError("episode_seeds must contain at least one seed")

    return {
        "random": _evaluate_policy(
            RandomAgent,
            episode_seeds,
            grid_size,
            num_agents,
            max_cycles,
        ),
        "greedy": _evaluate_policy(
            GreedyAgent,
            episode_seeds,
            grid_size,
            num_agents,
            max_cycles,
        ),
    }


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
