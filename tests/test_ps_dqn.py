import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from gymnasium import spaces
from helpers import (
    NUM_ACTIONS,
    OBSERVATION_DIM,
    StubEnv,
    all_equal,
    observation,
    observe_step,
    parameters,
)

from agents.dqn_agent import DQNAgent, DQNConfig
from algorithms import (
    IndependentDQN,
    ParameterSharingDQN,
    algorithm_key,
    algorithm_name,
    count_parameters,
    make_algorithm,
)
from algorithms.ps_dqn import SHARED
from environments.grid_world import GridWorld
from models import DuelingQNetwork, QNetwork
from utils.prioritized_replay_buffer import PrioritizedReplayBuffer
from utils.replay_buffer import ReplayBuffer

CONFIG = DQNConfig(
    hidden_sizes=(16,),
    batch_size=4,
    buffer_capacity=200,
    learning_starts=0,
    epsilon_decay_steps=10,
    target_update_interval=1_000,
    parameter_sharing=True,
)
ONE_HOT_CONFIG = replace(CONFIG, agent_id_encoding="one_hot")


def make_ps(
    num_agents: int = 2, seed: int | None = 0, config: DQNConfig = CONFIG, **kwargs
) -> ParameterSharingDQN:
    return ParameterSharingDQN.from_env(
        GridWorld(num_agents=num_agents), config, seed=seed, **kwargs
    )


def filled_ps(**kwargs) -> ParameterSharingDQN:
    """A :func:`make_ps` learner whose buffer holds four steps of every agent."""
    ps = make_ps(**kwargs)
    for _ in range(4):
        observe_step(ps, ps.agents)
    return ps


def make_idqn(num_agents: int = 2) -> IndependentDQN:
    """Independent DQN with the same settings, for comparison."""
    return IndependentDQN.from_env(
        GridWorld(num_agents=num_agents), replace(CONFIG, parameter_sharing=False), seed=0
    )


def stored(ps: ParameterSharingDQN):
    """Every transition in the shared buffer, as one batch sorted by reward."""
    batch = ps.learner.replay_buffer.sample(len(ps.learner.replay_buffer))
    order = torch.argsort(batch.rewards)
    return type(batch)(*(field[order] for field in batch[:6]))


# Parameter sharing


def test_every_agent_shares_one_learner():
    ps = make_ps(num_agents=3)

    assert ps.agents == ["agent_0", "agent_1", "agent_2"]
    assert ps.learners == {SHARED: ps.learner}


def test_shared_parameters_do_not_grow_with_the_number_of_agents():
    two, four = make_ps(num_agents=2), make_ps(num_agents=4)
    independent = make_idqn(num_agents=4)
    single = sum(p.numel() for p in two.learner.online_network.parameters())

    assert count_parameters(two) == count_parameters(four) == single
    assert count_parameters(independent) == 4 * single


def test_one_hot_identity_widens_only_the_input_layer():
    plain, identified = make_ps(num_agents=3), make_ps(num_agents=3, config=ONE_HOT_CONFIG)

    assert plain.learner.online_network.observation_dim == OBSERVATION_DIM
    assert identified.learner.online_network.observation_dim == OBSERVATION_DIM + 3
    # Three more input weights per first-layer unit (16), nothing else.
    assert count_parameters(identified) - count_parameters(plain) == 3 * 16


def test_encode_appends_each_agents_one_hot_index():
    ps = make_ps(num_agents=3, config=ONE_HOT_CONFIG)

    encoded = ps.encode(["agent_2", "agent_0"], [observation(7), observation(8)])

    np.testing.assert_array_equal(encoded, [[7, 7, 7, 7, 0, 0, 1], [8, 8, 8, 8, 1, 0, 0]])
    assert encoded.dtype == np.float32


def test_encode_without_identity_keeps_observations():
    encoded = make_ps().encode(["agent_1"], [observation(3)])

    np.testing.assert_array_equal(encoded, [[3, 3, 3, 3]])


def test_rejects_agents_with_different_spaces():
    env = StubEnv(
        {
            agent: (spaces.Box(0, 4, shape=(size,), dtype=np.int32), spaces.Discrete(5))
            for agent, size in (("agent_0", 4), ("agent_1", 6))
        }
    )

    with pytest.raises(ValueError, match="identical observation and action spaces"):
        ParameterSharingDQN.from_env(env, CONFIG)


@pytest.mark.parametrize(("agents", "message"), [([], "empty"), (["a", "a"], "unique")])
def test_rejects_empty_or_repeated_agents(agents, message):
    learner = DQNAgent(OBSERVATION_DIM, NUM_ACTIONS, CONFIG)

    with pytest.raises(ValueError, match=message):
        ParameterSharingDQN(agents, learner)


# Action selection


def test_act_evaluates_all_agents_in_one_forward_pass():
    ps = make_ps(num_agents=3).eval()
    calls = []
    ps.learner.online_network.register_forward_hook(
        lambda module, inputs, output: calls.append(inputs[0].shape)
    )

    actions = ps.act({agent: observation(index) for index, agent in enumerate(ps.agents)})

    assert calls == [torch.Size([3, OBSERVATION_DIM])]
    assert set(actions) == set(ps.agents)
    assert all(0 <= action < NUM_ACTIONS for action in actions.values())


@pytest.mark.parametrize("config", [CONFIG, ONE_HOT_CONFIG], ids=["none", "one_hot"])
def test_greedy_actions_follow_the_shared_network_on_each_local_observation(config):
    ps = make_ps(num_agents=3, config=config).eval()
    observations = {agent: observation(index) for index, agent in enumerate(ps.agents)}

    actions = ps.act(observations)

    inputs = torch.as_tensor(ps.encode(ps.agents, list(observations.values())))
    expected = ps.learner.online_network(inputs).argmax(dim=1).tolist()
    assert list(actions.values()) == expected


def test_without_identity_agents_with_the_same_observation_act_alike():
    ps = make_ps(num_agents=3).eval()

    actions = ps.act(dict.fromkeys(ps.agents, observation(2)))

    assert len(set(actions.values())) == 1


def test_act_only_for_agents_given_and_nothing_for_none():
    ps = make_ps(num_agents=3)

    assert set(ps.act({"agent_1": observation(0)})) == {"agent_1"}
    assert ps.act({}) == {}


def test_full_exploration_skips_the_forward_pass():
    ps = make_ps(num_agents=3)  # epsilon starts at 1: every agent explores
    calls = []
    ps.learner.online_network.register_forward_hook(lambda *_: calls.append(1))

    ps.act({agent: observation(0) for agent in ps.agents})

    assert calls == []


def test_agents_explore_independently():
    ps = make_ps(num_agents=2, config=replace(CONFIG, epsilon_start=1.0, epsilon_end=1.0))
    observations = dict.fromkeys(ps.agents, observation(1))

    steps = [ps.act(observations) for _ in range(50)]

    assert any(step["agent_0"] != step["agent_1"] for step in steps)


def test_same_seed_gives_same_weights_and_actions():
    first, second, other = (
        make_ps(seed=seed, config=replace(CONFIG, epsilon_end=0.5)) for seed in (3, 3, 4)
    )
    observations = {agent: observation(index) for index, agent in enumerate(first.agents)}

    assert all_equal(
        parameters(first.learner.online_network), parameters(second.learner.online_network)
    )
    assert [first.act(observations) for _ in range(20)] == [
        second.act(observations) for _ in range(20)
    ]
    assert not all_equal(
        parameters(first.learner.online_network), parameters(other.learner.online_network)
    )


def test_reset_with_seed_makes_exploration_repeatable():
    ps = make_ps(config=replace(CONFIG, epsilon_end=0.5))
    observations = dict.fromkeys(ps.agents, observation(1))

    ps.reset(seed=11)
    first = [ps.act(observations) for _ in range(20)]
    ps.reset(seed=11)

    assert [ps.act(observations) for _ in range(20)] == first


# Transition collection


def test_observe_stores_each_acting_agents_transition_in_the_shared_buffer():
    ps = make_ps(num_agents=3)

    observe_step(ps, ps.agents)
    observe_step(ps, ["agent_0", "agent_2"])

    assert len(ps.learner.replay_buffer) == 5
    assert ps.learner.num_steps == 2
    observe_step(ps, [])  # no acting agent: nothing stored, no step counted
    assert (len(ps.learner.replay_buffer), ps.learner.num_steps) == (5, 2)


def test_stored_transitions_keep_each_agents_data_and_identity():
    ps = make_ps(num_agents=2, config=ONE_HOT_CONFIG)

    observe_step(
        ps,
        ps.agents,
        terminations={"agent_0": True, "agent_1": False},
        truncations={"agent_0": False, "agent_1": True},
    )

    batch = stored(ps)  # agent_0 (reward 0) first, then agent_1 (reward 1)
    np.testing.assert_array_equal(batch.observations, [[0, 0, 0, 0, 1, 0], [1, 1, 1, 1, 0, 1]])
    np.testing.assert_array_equal(batch.next_observations[:, :4], [[1] * 4, [2] * 4])
    np.testing.assert_array_equal(batch.next_observations[:, 4:], [[1, 0], [0, 1]])
    np.testing.assert_array_equal(batch.actions, [0, 1])
    np.testing.assert_array_equal(batch.terminated, [1.0, 0.0])
    np.testing.assert_array_equal(batch.truncated, [0.0, 1.0])


def test_epsilon_decays_per_environment_step_like_idqn():
    ps = make_ps(num_agents=3)
    idqn = make_idqn(num_agents=3)

    for _ in range(4):
        observe_step(ps, ps.agents)
        observe_step(idqn, idqn.agents)

    assert ps.learner.epsilon == pytest.approx(idqn["agent_0"].epsilon)
    assert ps.learner.epsilon < CONFIG.epsilon_start


# Learning updates


def test_update_waits_for_enough_shared_transitions():
    ps = make_ps(num_agents=2, config=replace(CONFIG, learning_starts=6))

    observe_step(ps, ps.agents)
    observe_step(ps, ps.agents)

    assert ps.update() == {SHARED: None}
    observe_step(ps, ps.agents)  # 6 transitions from 3 steps
    assert ps.update()[SHARED] is not None


def test_update_trains_the_shared_online_network_once():
    ps = filled_ps(num_agents=3)
    online_before = parameters(ps.learner.online_network)
    target_before = parameters(ps.learner.target_network)

    losses = ps.update()

    assert set(losses) == {SHARED}
    assert math.isfinite(losses[SHARED])
    assert ps.learner.num_updates == 1
    assert not all_equal(online_before, parameters(ps.learner.online_network))
    assert all_equal(target_before, parameters(ps.learner.target_network))


@pytest.mark.parametrize(
    ("overrides", "network_type", "buffer_type"),
    [
        ({}, QNetwork, ReplayBuffer),
        ({"double_dqn": True}, QNetwork, ReplayBuffer),
        ({"dueling": True, "stream_hidden_sizes": (8,)}, DuelingQNetwork, ReplayBuffer),
        ({"prioritized_replay": True}, QNetwork, PrioritizedReplayBuffer),
        (
            {"dueling": True, "double_dqn": True, "prioritized_replay": True},
            DuelingQNetwork,
            PrioritizedReplayBuffer,
        ),
    ],
    ids=["dqn", "double", "dueling", "per", "per_dueling_double"],
)
def test_supports_every_dqn_variant(overrides, network_type, buffer_type):
    ps = filled_ps(config=replace(ONE_HOT_CONFIG, **overrides))

    loss = ps.update()[SHARED]

    assert type(ps.learner.online_network) is network_type
    assert type(ps.learner.replay_buffer) is buffer_type
    assert math.isfinite(loss)
    if buffer_type is PrioritizedReplayBuffer:
        assert ps.learner.replay_buffer.num_samples == 1


def test_one_hot_identity_lets_agents_learn_different_actions_from_one_network():
    """Both agents see the same observation but are rewarded for different actions."""
    config = replace(ONE_HOT_CONFIG, learning_rate=0.01, batch_size=16, gamma=0.0)
    ps = make_ps(num_agents=2, seed=1, config=config)
    rewarded = {"agent_0": 1, "agent_1": 3}
    same = observation(1)
    for step in range(100):
        actions = {agent: step % NUM_ACTIONS for agent in ps.agents}
        ps.observe(
            observations=dict.fromkeys(ps.agents, same),
            actions=actions,
            rewards={agent: float(actions[agent] == rewarded[agent]) for agent in ps.agents},
            next_observations=dict.fromkeys(ps.agents, same),
            terminations=dict.fromkeys(ps.agents, True),
            truncations=dict.fromkeys(ps.agents, False),
        )
    for _ in range(400):
        ps.update()

    assert ps.eval().act(dict.fromkeys(ps.agents, same)) == rewarded


# Checkpoints and devices


def test_state_dict_restores_the_shared_learner():
    trained = filled_ps(config=ONE_HOT_CONFIG)
    trained.update()
    restored = make_ps(seed=1, config=ONE_HOT_CONFIG)

    restored.load_state_dict(trained.state_dict())

    assert list(trained.state_dict()) == [SHARED]
    assert all_equal(
        parameters(restored.learner.online_network), parameters(trained.learner.online_network)
    )
    assert (restored.learner.num_steps, restored.learner.num_updates) == (4, 1)


def test_checkpoints_do_not_mix_shared_and_independent_learners():
    ps, idqn = make_ps(), make_idqn()

    with pytest.raises(ValueError, match="one shared learner"):
        ps.load_state_dict(idqn.state_dict())
    with pytest.raises(ValueError, match="do not match"):
        idqn.load_state_dict(ps.state_dict())


def test_acts_and_learns_on_device(device):
    ps = filled_ps(config=ONE_HOT_CONFIG, device=device)

    actions = ps.act({agent: observation(0) for agent in ps.agents})
    loss = ps.update()[SHARED]

    assert set(actions) == set(ps.agents)
    assert loss is not None
    assert next(ps.learner.online_network.parameters()).device.type == device


# Building and naming algorithms


@pytest.mark.parametrize(
    ("parameter_sharing", "algorithm_type"),
    [(False, IndependentDQN), (True, ParameterSharingDQN)],
)
def test_make_algorithm_follows_the_parameter_sharing_setting(parameter_sharing, algorithm_type):
    config = replace(CONFIG, parameter_sharing=parameter_sharing)

    algorithm = make_algorithm(GridWorld(num_agents=2), config, seed=0)

    assert type(algorithm) is algorithm_type
    assert algorithm.agents == ["agent_0", "agent_1"]


@pytest.mark.parametrize(
    ("overrides", "key", "name"),
    [
        ({}, "idqn", "IDQN"),
        ({"double_dqn": True}, "iddqn", "Double IDQN"),
        (
            {"prioritized_replay": True, "dueling": True, "double_dqn": True},
            "per_dueling_iddqn",
            "PER Dueling Double IDQN",
        ),
        ({"parameter_sharing": True}, "ps_dqn", "PS-DQN"),
        ({"parameter_sharing": True, "double_dqn": True}, "ps_ddqn", "Double PS-DQN"),
        (
            {"parameter_sharing": True, "agent_id_encoding": "one_hot", "prioritized_replay": True},
            "per_ps_dqn_id",
            "PER PS-DQN + ID",
        ),
    ],
)
def test_algorithms_are_named_after_their_configuration(overrides, key, name):
    config = DQNConfig(**overrides)

    assert (algorithm_key(config), algorithm_name(config)) == (key, name)
