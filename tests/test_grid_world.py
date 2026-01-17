import numpy as np
import pytest

from environments.grid_world import GridWorld


def test_reset_is_reproducible_and_spaces_match_observations():
    env = GridWorld(grid_size=4, num_agents=2)
    observations, infos = env.reset(seed=17)
    repeated_observations, _ = env.reset(seed=17)

    assert infos == {"agent_0": {}, "agent_1": {}}
    for agent in env.possible_agents:
        np.testing.assert_array_equal(observations[agent], repeated_observations[agent])
        assert env.observation_space(agent).contains(observations[agent])
        assert env.action_space(agent).n == 5


@pytest.mark.parametrize(
    ("action", "expected_position"),
    [
        (0, (1, 1)),
        (1, (0, 1)),
        (2, (2, 1)),
        (3, (1, 0)),
        (4, (1, 2)),
    ],
)
def test_actions_move_agents_in_the_expected_direction(action, expected_position):
    env = GridWorld(grid_size=3, num_agents=1)
    env.reset(seed=0)
    env._positions["agent_0"] = (1, 1)

    env.step({"agent_0": action})

    assert env._positions["agent_0"] == expected_position


def test_movement_is_clamped_at_grid_boundaries():
    env = GridWorld(grid_size=3, num_agents=1)
    env.reset(seed=0)
    env._positions["agent_0"] = (0, 0)

    env.step({"agent_0": 1})
    env.step({"agent_0": 3})

    assert env._positions["agent_0"] == (0, 0)


def test_all_agents_receive_shared_reward_and_terminate_at_their_goals():
    env = GridWorld(grid_size=2, num_agents=2)
    env.reset(seed=0)
    env._positions = {"agent_0": (1, 1), "agent_1": (1, 0)}

    _, rewards, terminations, truncations, _ = env.step(
        {"agent_0": 3, "agent_1": 4}
    )

    assert rewards == {"agent_0": 1.0, "agent_1": 1.0}
    assert terminations == {"agent_0": True, "agent_1": True}
    assert truncations == {"agent_0": False, "agent_1": False}
    assert env.agents == []


def test_max_cycles_truncates_an_incomplete_episode():
    env = GridWorld(grid_size=3, num_agents=1, max_cycles=1)
    env.reset(seed=0)
    env._positions["agent_0"] = (0, 0)

    _, rewards, terminations, truncations, _ = env.step({"agent_0": 0})

    assert rewards == {"agent_0": 0.0}
    assert terminations == {"agent_0": False}
    assert truncations == {"agent_0": True}
    assert env.agents == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"grid_size": 0}, "grid_size"),
        ({"num_agents": 0}, "num_agents"),
        ({"grid_size": 1, "num_agents": 2}, "num_agents"),
        ({"max_cycles": 0}, "max_cycles"),
    ],
)
def test_invalid_configuration_raises_value_error(kwargs, message):
    with pytest.raises(ValueError, match=message):
        GridWorld(**kwargs)
