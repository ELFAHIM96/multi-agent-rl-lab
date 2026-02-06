import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from gymnasium import spaces

from agents.dqn_agent import DQNAgent, DQNConfig
from algorithms.idqn import IndependentDQN
from environments.grid_world import GridWorld
from models import DuelingQNetwork, QNetwork
from utils.prioritized_replay_buffer import PrioritizedReplayBuffer

CONFIG = DQNConfig(
    hidden_sizes=(16,),
    batch_size=4,
    buffer_capacity=100,
    learning_starts=0,
    epsilon_decay_steps=10,
    target_update_interval=1_000,
)
OBSERVATION_DIM = 4
NUM_ACTIONS = 5


DUELING_DOUBLE_CONFIG = replace(CONFIG, dueling=True, double_dqn=True, stream_hidden_sizes=(8,))
PER_CONFIG = replace(CONFIG, prioritized_replay=True)


def make_idqn(
    num_agents: int = 2, seed: int | None = 0, config: DQNConfig = CONFIG, **kwargs
) -> IndependentDQN:
    return IndependentDQN.from_env(GridWorld(num_agents=num_agents), config, seed=seed, **kwargs)


def observation(value: int) -> np.ndarray:
    return np.full(OBSERVATION_DIM, value, dtype=np.int32)


def observe_step(
    idqn: IndependentDQN,
    agents: list[str],
    rewards: dict[str, float] | None = None,
    terminations: dict[str, bool] | None = None,
    truncations: dict[str, bool] | None = None,
) -> None:
    """Store one transition for each of ``agents``; observations encode the agent index."""
    idqn.observe(
        observations={agent: observation(index) for index, agent in enumerate(agents)},
        actions={agent: index for index, agent in enumerate(agents)},
        rewards=rewards or dict.fromkeys(agents, 0.0),
        next_observations={agent: observation(index + 1) for index, agent in enumerate(agents)},
        terminations=terminations or dict.fromkeys(agents, False),
        truncations=truncations or dict.fromkeys(agents, False),
    )


def parameters(module: torch.nn.Module) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in module.parameters()]


def all_equal(first: list[torch.Tensor], second: list[torch.Tensor]) -> bool:
    return all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


class _StubEnv:
    """Minimal environment exposing only the spaces IndependentDQN.from_env reads."""

    possible_agents = ("agent_0",)

    def __init__(self, observation_space: spaces.Space, action_space: spaces.Space) -> None:
        self._observation_space = observation_space
        self._action_space = action_space

    def observation_space(self, _agent: str) -> spaces.Space:
        return self._observation_space

    def action_space(self, _agent: str) -> spaces.Space:
        return self._action_space


# Construction


@pytest.mark.parametrize("num_agents", [1, 2, 3])
def test_creates_one_learner_per_environment_agent(num_agents):
    env = GridWorld(num_agents=num_agents)

    idqn = IndependentDQN.from_env(env, CONFIG, seed=0)

    assert idqn.agents == env.possible_agents
    for agent in idqn.agents:
        assert isinstance(idqn[agent], DQNAgent)
        assert idqn[agent].num_actions == NUM_ACTIONS
        assert idqn[agent].online_network.observation_dim == OBSERVATION_DIM
        assert idqn[agent].config is CONFIG


def test_rejects_empty_learners():
    with pytest.raises(ValueError, match="learners"):
        IndependentDQN({})


@pytest.mark.parametrize(
    ("observation_space", "action_space", "message"),
    [
        (spaces.Box(0, 1, shape=(4,)), spaces.Box(0, 1, shape=(2,)), "Discrete"),
        (spaces.Box(0, 1, shape=(2, 2)), spaces.Discrete(3), "one-dimensional Box"),
    ],
)
def test_rejects_unsupported_spaces(observation_space, action_space, message):
    with pytest.raises(ValueError, match=message):
        IndependentDQN.from_env(_StubEnv(observation_space, action_space), CONFIG)


# Parameter independence


@pytest.mark.parametrize(
    ("config", "network_type"), [(CONFIG, QNetwork), (DUELING_DOUBLE_CONFIG, DuelingQNetwork)]
)
def test_learners_own_separate_networks_optimizers_and_buffers(config, network_type):
    idqn = make_idqn(num_agents=2, config=config)
    first, second = idqn["agent_0"], idqn["agent_1"]

    assert all(isinstance(idqn[agent].online_network, network_type) for agent in idqn.agents)
    for attribute in ("online_network", "target_network", "optimizer", "replay_buffer"):
        assert getattr(first, attribute) is not getattr(second, attribute), attribute
    optimizer_parameters = {
        id(p) for group in first.optimizer.param_groups for p in group["params"]
    }
    assert optimizer_parameters == {id(p) for p in first.online_network.parameters()}


def test_each_learner_keeps_its_own_prioritized_replay():
    idqn = make_idqn(num_agents=2, config=PER_CONFIG)
    for _ in range(8):
        observe_step(idqn, idqn.agents)

    idqn.update()

    first, second = (idqn[agent].replay_buffer for agent in idqn.agents)
    assert isinstance(first, PrioritizedReplayBuffer)
    assert isinstance(second, PrioritizedReplayBuffer)
    assert first is not second
    assert first.num_samples == second.num_samples == 1
    # Each learner's TD errors set only its own priorities.
    assert not np.array_equal(first.probabilities(), second.probabilities())


@pytest.mark.parametrize("config", [CONFIG, DUELING_DOUBLE_CONFIG])
def test_learners_start_from_different_weights(config):
    idqn = make_idqn(num_agents=2, config=config)

    assert not all_equal(
        parameters(idqn["agent_0"].online_network), parameters(idqn["agent_1"].online_network)
    )


def test_same_seed_reproduces_every_learner():
    first, second = make_idqn(num_agents=3, seed=5), make_idqn(num_agents=3, seed=5)
    observations = {agent: observation(1) for agent in first.agents}

    for agent in first.agents:
        assert all_equal(
            parameters(first[agent].online_network), parameters(second[agent].online_network)
        )
    assert [first.act(observations) for _ in range(20)] == [
        second.act(observations) for _ in range(20)
    ]
    assert not all_equal(
        parameters(first["agent_0"].online_network),
        parameters(make_idqn(num_agents=3, seed=6)["agent_0"].online_network),
    )


# Action selection


def test_act_returns_a_valid_action_for_each_given_agent():
    idqn = make_idqn(num_agents=3)

    actions = idqn.act({"agent_0": observation(0), "agent_2": observation(2)})

    assert set(actions) == {"agent_0", "agent_2"}
    assert all(isinstance(action, int) and 0 <= action < NUM_ACTIONS for action in actions.values())


def test_each_agent_acts_on_its_own_observation():
    idqn = IndependentDQN.from_env(GridWorld(num_agents=2), DQNConfig(hidden_sizes=()))
    for agent in idqn.agents:
        # Q(o, a) = o[a] for a < 4, so the greedy action is the index of the largest entry.
        output_layer = idqn[agent].online_network.layers[-1]
        with torch.no_grad():
            output_layer.weight.copy_(torch.eye(NUM_ACTIONS, OBSERVATION_DIM))
            output_layer.bias.zero_()
    observations = {
        "agent_0": np.array([1, 0, 0, 0], dtype=np.int32),
        "agent_1": np.array([0, 0, 1, 0], dtype=np.int32),
    }

    assert idqn.eval().act(observations) == {"agent_0": 0, "agent_1": 2}


def test_evaluation_mode_is_greedy_for_every_agent():
    idqn = make_idqn(num_agents=2).eval()
    observations = {agent: observation(3) for agent in idqn.agents}

    for _ in range(10):
        assert idqn.act(observations) == {
            agent: idqn[agent].greedy_action(observations[agent]) for agent in idqn.agents
        }


def test_train_and_eval_switch_every_learner():
    idqn = make_idqn(num_agents=3)

    assert idqn.eval() is idqn
    assert not any(idqn[agent].training for agent in idqn.agents)
    assert idqn.train() is idqn
    assert all(idqn[agent].training for agent in idqn.agents)


def test_reset_with_seed_makes_exploration_repeatable():
    idqn = make_idqn(num_agents=2)
    observations = {agent: observation(0) for agent in idqn.agents}

    idqn.reset(seed=9)
    first = [idqn.act(observations) for _ in range(20)]
    idqn.reset(seed=9)
    idqn.reset()  # without a seed, exploration state is left untouched

    assert [idqn.act(observations) for _ in range(20)] == first


# Transition storage


def test_each_agent_stores_its_own_transition_reward_and_flags():
    idqn = make_idqn(num_agents=2)

    observe_step(
        idqn,
        ["agent_0", "agent_1"],
        rewards={"agent_0": 0.5, "agent_1": -1.0},
        terminations={"agent_0": True, "agent_1": False},
        truncations={"agent_0": False, "agent_1": True},
    )

    first = idqn["agent_0"].replay_buffer.sample(1)
    second = idqn["agent_1"].replay_buffer.sample(1)
    assert torch.equal(first.observations[0], torch.zeros(OBSERVATION_DIM))
    assert torch.equal(second.observations[0], torch.ones(OBSERVATION_DIM))
    assert (first.actions.item(), second.actions.item()) == (0, 1)
    assert (first.rewards.item(), second.rewards.item()) == (0.5, -1.0)
    assert (first.terminated.item(), first.truncated.item()) == (1.0, 0.0)
    assert (second.terminated.item(), second.truncated.item()) == (0.0, 1.0)


def test_only_acting_agents_store_transitions():
    idqn = make_idqn(num_agents=3)

    observe_step(idqn, ["agent_1"])

    assert [len(idqn[agent].replay_buffer) for agent in idqn.agents] == [0, 1, 0]
    assert [idqn[agent].num_steps for agent in idqn.agents] == [0, 1, 0]


def test_termination_stops_bootstrapping_only_for_the_terminated_agent():
    idqn = make_idqn(num_agents=2)
    observe_step(
        idqn,
        ["agent_0", "agent_1"],
        rewards={"agent_0": 1.0, "agent_1": 1.0},
        terminations={"agent_0": True, "agent_1": False},
        truncations={"agent_0": False, "agent_1": True},
    )

    terminated_target = idqn["agent_0"].compute_targets(idqn["agent_0"].replay_buffer.sample(1))
    truncated_batch = idqn["agent_1"].replay_buffer.sample(1)
    truncated_target = idqn["agent_1"].compute_targets(truncated_batch)

    assert terminated_target.item() == pytest.approx(1.0)
    next_value = idqn["agent_1"].target_network(truncated_batch.next_observations).max()
    assert truncated_target.item() == pytest.approx(1.0 + CONFIG.gamma * next_value.item())


# Learning updates


def test_update_returns_none_until_each_agent_has_enough_transitions():
    idqn = IndependentDQN.from_env(
        GridWorld(num_agents=2), DQNConfig(batch_size=4, learning_starts=4), seed=0
    )
    for _ in range(4):
        observe_step(idqn, ["agent_0"])

    losses = idqn.update()

    assert losses["agent_1"] is None
    assert isinstance(losses["agent_0"], float)


def test_update_changes_only_the_learner_that_learned():
    idqn = IndependentDQN.from_env(
        GridWorld(num_agents=2), DQNConfig(batch_size=4, learning_starts=4), seed=0
    )
    for _ in range(4):
        observe_step(idqn, ["agent_0"])
    before = {agent: parameters(idqn[agent].online_network) for agent in idqn.agents}

    idqn.update()

    assert not all_equal(before["agent_0"], parameters(idqn["agent_0"].online_network))
    assert all_equal(before["agent_1"], parameters(idqn["agent_1"].online_network))


def test_update_trains_every_agent_independently():
    idqn = make_idqn(num_agents=3)
    for _ in range(8):
        observe_step(idqn, idqn.agents)
    online_before = {agent: parameters(idqn[agent].online_network) for agent in idqn.agents}
    target_before = {agent: parameters(idqn[agent].target_network) for agent in idqn.agents}

    losses = idqn.update()

    assert set(losses) == set(idqn.agents)
    for agent in idqn.agents:
        assert math.isfinite(losses[agent])
        assert idqn[agent].num_updates == 1
        assert not all_equal(online_before[agent], parameters(idqn[agent].online_network))
        assert all_equal(target_before[agent], parameters(idqn[agent].target_network))


def test_acts_and_learns_on_device(device):
    idqn = make_idqn(num_agents=2, device=device)
    for _ in range(4):
        observe_step(idqn, idqn.agents)

    losses = idqn.update()

    assert all(loss is not None for loss in losses.values())
    assert all(
        next(idqn[agent].online_network.parameters()).device.type == device for agent in idqn.agents
    )


# Integration with GridWorld


@pytest.mark.parametrize(
    "config",
    [
        CONFIG,
        replace(CONFIG, double_dqn=True),
        DUELING_DOUBLE_CONFIG,
        PER_CONFIG,
    ],
    ids=["dqn", "double", "dueling_double", "per"],
)
@pytest.mark.parametrize("num_agents", [2, 3])
def test_learns_from_grid_world_episodes(num_agents, config):
    env = GridWorld(grid_size=3, num_agents=num_agents, max_cycles=15)
    idqn = IndependentDQN.from_env(env, config, seed=0)
    total_steps = 0

    for episode in range(3):
        observations, _ = env.reset(seed=episode)
        while env.agents:
            actions = idqn.act(observations)
            next_observations, rewards, terminations, truncations, _ = env.step(actions)
            idqn.observe(
                observations, actions, rewards, next_observations, terminations, truncations
            )
            losses = idqn.update()
            observations = next_observations
            total_steps += 1

    for agent in env.possible_agents:
        assert len(idqn[agent].replay_buffer) == total_steps
        assert idqn[agent].num_updates == total_steps - CONFIG.batch_size + 1
        assert math.isfinite(losses[agent])


def test_evaluation_episode_runs_greedily_without_storing():
    env = GridWorld(grid_size=3, num_agents=2, max_cycles=10)
    idqn = IndependentDQN.from_env(env, CONFIG, seed=0).eval()
    observations, _ = env.reset(seed=0)

    while env.agents:
        observations, _, _, _, _ = env.step(idqn.act(observations))

    assert all(len(idqn[agent].replay_buffer) == 0 for agent in idqn.agents)


# Checkpoints


def test_state_dict_restores_every_learner():
    trained = make_idqn(num_agents=2, seed=0)
    for _ in range(4):
        observe_step(trained, trained.agents)
    trained.update()
    restored = make_idqn(num_agents=2, seed=1)

    restored.load_state_dict(trained.state_dict())

    for agent in trained.agents:
        assert all_equal(
            parameters(restored[agent].online_network), parameters(trained[agent].online_network)
        )
        assert restored[agent].num_updates == 1


def test_load_state_dict_rejects_different_agents():
    state = make_idqn(num_agents=2).state_dict()

    with pytest.raises(ValueError, match="do not match"):
        make_idqn(num_agents=3).load_state_dict(state)
