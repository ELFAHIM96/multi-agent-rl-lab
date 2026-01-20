import numpy as np
import pytest

from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from environments.grid_world import GridWorld


def test_random_agent_actions_are_valid_and_reproducible():
    first = RandomAgent(seed=7)
    second = RandomAgent(seed=7)
    observation = np.asarray([0, 0, 2, 2], dtype=np.int32)
    env = GridWorld()

    first_actions = [first.act(observation) for _ in range(50)]
    second_actions = [second.act(observation) for _ in range(50)]

    assert first_actions == second_actions
    assert all(env.action_space("agent_0").contains(action) for action in first_actions)


@pytest.mark.parametrize(
    ("observation", "expected_action"),
    [
        ([0, 0, 0, 2], 4),
        ([2, 2, 0, 2], 1),
        ([1, 1, 1, 1], 0),
    ],
)
def test_greedy_agent_reduces_manhattan_distance(observation, expected_action):
    agent = GreedyAgent()
    state = np.asarray(observation, dtype=np.int32)

    assert agent.act(state) == expected_action


def test_greedy_agents_reach_all_goals():
    env = GridWorld(grid_size=5, num_agents=2, max_cycles=10)
    policies = {agent: GreedyAgent() for agent in env.possible_agents}
    observations, _ = env.reset(seed=23)

    while env.agents:
        actions = {
            agent: policies[agent].act(observations[agent]) for agent in env.agents
        }
        observations, _, terminations, _, _ = env.step(actions)

    assert all(terminations.values())
