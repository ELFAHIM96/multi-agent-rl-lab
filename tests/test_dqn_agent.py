import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from agents.dqn_agent import DQNAgent, DQNConfig
from environments.grid_world import GridWorld
from models import DuelingQNetwork, QNetwork
from utils.prioritized_replay_buffer import PrioritizedReplayBuffer
from utils.replay_buffer import ReplayBatch, ReplayBuffer

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "dqn.yaml"
OBSERVATION_DIM = 4
NUM_ACTIONS = 3
SMALL_CONFIG = DQNConfig(
    hidden_sizes=(16,),
    batch_size=4,
    buffer_capacity=100,
    learning_starts=0,
    epsilon_decay_steps=10,
    target_update_interval=1_000,
)


def make_agent(seed: int = 0, device: str = "cpu", **overrides) -> DQNAgent:
    config = replace(SMALL_CONFIG, **overrides)
    return DQNAgent(OBSERVATION_DIM, NUM_ACTIONS, config=config, seed=seed, device=device)


def fill(agent: DQNAgent, count: int, reward: float = 1.0) -> None:
    for index in range(count):
        observation = np.full(OBSERVATION_DIM, index % 5, dtype=np.int32)
        agent.observe(observation, index % NUM_ACTIONS, reward, observation, False, False)


def make_batch(
    rewards: list[float], terminated: list[float], truncated: list[float]
) -> ReplayBatch:
    size = len(rewards)
    return ReplayBatch(
        observations=torch.zeros(size, OBSERVATION_DIM),
        actions=torch.zeros(size, dtype=torch.int64),
        rewards=torch.tensor(rewards),
        next_observations=torch.zeros(size, OBSERVATION_DIM),
        terminated=torch.tensor(terminated),
        truncated=torch.tensor(truncated),
    )


def set_constant_q_values(network: torch.nn.Module, q_values: list[float]) -> None:
    """Make a standard or dueling network output ``q_values`` for every input."""
    q = torch.tensor(q_values)
    if isinstance(network, DuelingQNetwork):
        # Q = V + A - mean(A), so V = mean(q) and A = q give Q = q.
        heads = [(network.value_stream[-1], q.mean()), (network.advantage_stream[-1], q)]
    else:
        heads = [(network.layers[-1], q)]
    with torch.no_grad():
        for layer, bias in heads:
            layer.weight.zero_()
            layer.bias.copy_(bias)


def parameters_equal(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    return all(
        torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )


# Configuration


def test_config_file_loads_with_expected_values():
    config = DQNConfig.from_yaml(CONFIG_PATH)

    assert config.hidden_sizes == (64, 64)
    assert config.gamma == 0.99
    assert config.batch_size == 64
    assert config.target_update_interval == 500
    assert config.tau == 1.0
    assert config.double_dqn is False
    assert config.dueling is False
    assert config.stream_hidden_sizes == ()
    assert config.prioritized_replay is False
    assert (config.priority_alpha, config.priority_beta) == (0.6, 0.4)
    assert config.priority_beta_annealing_steps == 10_000
    assert config.priority_epsilon == 1e-6
    assert config.parameter_sharing is False
    assert config.agent_id_encoding == "none"


def test_config_file_keeps_defaults_for_missing_keys_and_rejects_unknown_keys(tmp_path):
    partial = tmp_path / "partial.yaml"
    partial.write_text("dqn:\n  gamma: 0.5\n")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("dqn:\n  gama: 0.5\n")

    assert DQNConfig.from_yaml(partial) == DQNConfig(gamma=0.5)
    with pytest.raises(TypeError, match="gama"):
        DQNConfig.from_yaml(unknown)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"learning_rate": 0}, "learning_rate"),
        ({"gamma": 1.5}, "gamma"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_grad_norm": 0}, "max_grad_norm"),
        ({"buffer_capacity": 2, "batch_size": 4}, "buffer_capacity"),
        ({"epsilon_start": 2}, "epsilon_start"),
        ({"epsilon_end": -0.1}, "epsilon_end"),
        ({"target_update_interval": 0}, "target_update_interval"),
        ({"tau": 0}, "tau"),
        ({"double_dqn": "false"}, "double_dqn"),
        ({"dueling": 1}, "dueling"),
        ({"stream_hidden_sizes": (8,)}, "stream_hidden_sizes needs dueling"),
        ({"prioritized_replay": "true"}, "prioritized_replay"),
        ({"parameter_sharing": 1}, "parameter_sharing"),
        ({"parameter_sharing": True, "agent_id_encoding": "index"}, "agent_id_encoding must be"),
        ({"agent_id_encoding": "one_hot"}, "agent_id_encoding needs parameter_sharing"),
    ],
)
def test_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        DQNConfig(**overrides)


@pytest.mark.parametrize("overrides", [{}, {"dueling": True, "stream_hidden_sizes": [32]}])
def test_config_round_trips_through_yaml_ready_dict(overrides):
    config = replace(DQNConfig.from_yaml(CONFIG_PATH), **overrides)

    as_dict = config.to_dict()

    assert DQNConfig(**as_dict) == config
    assert yaml.safe_load(yaml.safe_dump(as_dict)) == as_dict


@pytest.mark.parametrize(
    ("overrides", "variant"),
    [
        ({}, "DQN"),
        ({"double_dqn": True}, "Double DQN"),
        ({"dueling": True}, "Dueling DQN"),
        ({"dueling": True, "double_dqn": True}, "Dueling Double DQN"),
        ({"prioritized_replay": True}, "PER DQN"),
        (
            {"prioritized_replay": True, "dueling": True, "double_dqn": True},
            "PER Dueling Double DQN",
        ),
    ],
)
def test_config_names_its_variant(overrides, variant):
    assert DQNConfig(**overrides).variant == variant


# Architecture


def test_standard_architecture_is_the_default():
    agent = make_agent()

    assert type(agent.online_network) is QNetwork
    assert type(agent.target_network) is QNetwork


def test_dueling_architecture_is_enabled_from_yaml(tmp_path):
    path = tmp_path / "dueling.yaml"
    path.write_text("dqn:\n  hidden_sizes: [32]\n  dueling: true\n  stream_hidden_sizes: [16]\n")
    config = DQNConfig.from_yaml(path)

    agent = DQNAgent(OBSERVATION_DIM, NUM_ACTIONS, config=config, seed=0)

    assert (config.dueling, config.stream_hidden_sizes) == (True, (16,))
    for network in (agent.online_network, agent.target_network):
        assert isinstance(network, DuelingQNetwork)
        assert (network.hidden_sizes, network.stream_hidden_sizes) == ((32,), (16,))


# Replay


def test_uniform_replay_is_the_default():
    assert type(make_agent().replay_buffer) is ReplayBuffer


def test_prioritized_replay_is_enabled_from_yaml(tmp_path):
    path = tmp_path / "per.yaml"
    path.write_text(
        "dqn:\n  prioritized_replay: true\n  priority_alpha: 0.7\n  priority_beta: 0.5\n"
        "  priority_beta_annealing_steps: 200\n  priority_epsilon: 0.01\n"
    )

    buffer = DQNAgent(OBSERVATION_DIM, NUM_ACTIONS, DQNConfig.from_yaml(path)).replay_buffer

    assert isinstance(buffer, PrioritizedReplayBuffer)
    assert (buffer.alpha, buffer.beta, buffer.epsilon) == (0.7, 0.5, 0.01)
    assert buffer.beta_annealing_steps == 200


def test_invalid_priority_settings_are_rejected_when_the_agent_is_built():
    with pytest.raises(ValueError, match="alpha must be non-negative"):
        make_agent(prioritized_replay=True, priority_alpha=-1.0)


def test_prioritized_update_sets_priorities_from_the_batch_td_errors():
    agent = make_agent(prioritized_replay=True, priority_alpha=1.0, priority_epsilon=0.01)
    fill(agent, 20)
    buffer = agent.replay_buffer
    before = copy.deepcopy(agent)  # the networks as they are when the TD errors are measured
    batch = copy.deepcopy(buffer).sample(agent.config.batch_size)  # what update will draw

    agent.update()

    _, td_errors = before.compute_loss(batch)
    # Transitions not in the batch keep the initial priority of 1; scale to match it.
    untouched = np.setdiff1d(np.arange(20), batch.indices)
    priorities = buffer.probabilities() / buffer.probabilities()[untouched[0]]
    np.testing.assert_allclose(priorities[untouched], 1.0)
    np.testing.assert_allclose(
        priorities[batch.indices], np.abs(td_errors.numpy()) + 0.01, rtol=1e-5
    )
    assert buffer.num_samples == agent.num_updates == 1


def test_prioritized_update_weights_the_loss_and_anneals_beta():
    agent = make_agent(prioritized_replay=True, priority_beta=0.5, priority_beta_annealing_steps=2)
    fill(agent, 20)

    losses = [agent.update() for _ in range(3)]

    assert all(np.isfinite(loss) for loss in losses)
    assert agent.replay_buffer.beta == 1.0


# Action selection


def test_epsilon_decays_linearly_with_stored_transitions():
    agent = make_agent(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=10)
    assert agent.epsilon == pytest.approx(1.0)

    fill(agent, 5)
    assert agent.epsilon == pytest.approx(0.55)

    fill(agent, 5)
    assert agent.epsilon == pytest.approx(0.1)

    fill(agent, 10)
    assert agent.epsilon == pytest.approx(0.1)


def test_zero_decay_steps_uses_final_epsilon_immediately():
    assert make_agent(epsilon_end=0.2, epsilon_decay_steps=0).epsilon == pytest.approx(0.2)


def test_full_exploration_samples_every_valid_action():
    agent = make_agent(epsilon_start=1.0, epsilon_end=1.0)
    observation = np.zeros(OBSERVATION_DIM, dtype=np.int32)

    actions = [agent.act(observation) for _ in range(200)]

    assert set(actions) == set(range(NUM_ACTIONS))
    assert all(isinstance(action, int) for action in actions)


def test_zero_epsilon_selects_highest_q_value():
    agent = make_agent(hidden_sizes=(), epsilon_start=0.0, epsilon_end=0.0)
    set_constant_q_values(agent.online_network, [0.0, 2.0, 1.0])

    assert agent.act(np.zeros(OBSERVATION_DIM)) == 1


def test_batched_greedy_actions_match_single_greedy_actions():
    agent = make_agent().eval()
    observations = np.arange(6 * OBSERVATION_DIM, dtype=np.int32).reshape(6, OBSERVATION_DIM)

    actions = agent.act_batch(observations)

    assert actions.dtype == np.int64
    assert actions.tolist() == [agent.greedy_action(row) for row in observations]


def test_batched_actions_explore_each_row_independently():
    agent = make_agent(epsilon_start=1.0, epsilon_end=1.0)

    actions = agent.act_batch(np.zeros((200, OBSERVATION_DIM), dtype=np.int32))

    assert set(actions.tolist()) == set(range(NUM_ACTIONS))


def test_batched_actions_are_greedy_on_rows_that_do_not_explore():
    agent = make_agent(hidden_sizes=(), epsilon_start=0.5, epsilon_end=0.5)
    set_constant_q_values(agent.online_network, [0.0, 0.0, 5.0])

    actions = agent.act_batch(np.zeros((1_000, OBSERVATION_DIM), dtype=np.int32))

    # Half the rows explore (a third of them still pick 2); the rest are greedy.
    assert set(actions.tolist()) == set(range(NUM_ACTIONS))
    assert np.mean(actions == 2) == pytest.approx(0.5 + 0.5 / NUM_ACTIONS, abs=0.05)


def test_batched_observations_store_every_row_and_count_one_step():
    agent = make_agent(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=10)
    observations = np.arange(3 * OBSERVATION_DIM, dtype=np.int32).reshape(3, OBSERVATION_DIM)

    agent.observe_batch(
        observations,
        [0, 1, 2],
        [0.0, 1.0, 2.0],
        observations + 1,
        [True, False, False],
        [False, False, True],
    )

    batch = agent.replay_buffer.sample(3)
    order = torch.argsort(batch.rewards)
    np.testing.assert_array_equal(batch.observations[order], observations)
    np.testing.assert_array_equal(batch.actions[order], [0, 1, 2])
    np.testing.assert_array_equal(batch.terminated[order], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(batch.truncated[order], [0.0, 0.0, 1.0])
    assert agent.num_steps == 1
    assert agent.epsilon == pytest.approx(0.91)


def test_evaluation_mode_is_greedy_and_training_mode_explores():
    agent = make_agent(hidden_sizes=(), epsilon_start=1.0, epsilon_end=1.0)
    set_constant_q_values(agent.online_network, [0.0, 0.0, 5.0])
    observation = np.zeros(OBSERVATION_DIM)

    assert agent.eval() is agent
    assert not agent.training
    assert not agent.online_network.training
    assert {agent.act(observation) for _ in range(50)} == {2}

    agent.train()
    assert agent.training
    assert agent.online_network.training
    assert len({agent.act(observation) for _ in range(50)}) > 1


@pytest.mark.parametrize("dueling", [False, True])
def test_same_seed_gives_same_weights_and_actions(dueling):
    first, second, other = (
        make_agent(seed=seed, epsilon_end=0.5, dueling=dueling) for seed in (3, 3, 4)
    )
    observation = np.ones(OBSERVATION_DIM, dtype=np.int32)

    assert parameters_equal(first.online_network, second.online_network)
    assert [first.act(observation) for _ in range(30)] == [
        second.act(observation) for _ in range(30)
    ]
    assert not parameters_equal(first.online_network, other.online_network)


def test_reset_with_seed_makes_exploration_repeatable():
    agent = make_agent(epsilon_start=1.0, epsilon_end=1.0)
    observation = np.zeros(OBSERVATION_DIM)

    agent.reset(seed=11)
    first = [agent.act(observation) for _ in range(20)]
    agent.reset(seed=11)

    assert [agent.act(observation) for _ in range(20)] == first


# Bellman targets and loss


def test_bellman_targets_stop_bootstrapping_only_on_termination():
    agent = make_agent(hidden_sizes=(), gamma=0.9)
    set_constant_q_values(agent.target_network, [1.0, 3.0, 2.0])
    batch = make_batch(
        rewards=[1.0, 1.0, 1.0, 0.5],
        terminated=[0.0, 1.0, 0.0, 1.0],
        truncated=[0.0, 0.0, 1.0, 1.0],
    )

    targets = agent.compute_targets(batch)

    # max_a' Q_target = 3.0; truncated transitions still bootstrap.
    torch.testing.assert_close(targets, torch.tensor([3.7, 1.0, 3.7, 0.5]))
    assert not targets.requires_grad


def test_bellman_targets_use_target_network_not_online_network():
    agent = make_agent(hidden_sizes=(), gamma=1.0)
    set_constant_q_values(agent.target_network, [1.0, 1.0, 1.0])
    set_constant_q_values(agent.online_network, [9.0, 9.0, 9.0])

    targets = agent.compute_targets(make_batch([0.0], [0.0], [0.0]))

    torch.testing.assert_close(targets, torch.tensor([1.0]))


def test_double_dqn_is_enabled_from_yaml(tmp_path):
    path = tmp_path / "ddqn.yaml"
    path.write_text("dqn:\n  double_dqn: true\n")

    assert DQNConfig.from_yaml(path).double_dqn is True


@pytest.mark.parametrize("dueling", [False, True])
def test_double_dqn_targets_select_with_online_network_and_evaluate_with_target(dueling):
    agent = make_agent(hidden_sizes=(), gamma=0.9, double_dqn=True, dueling=dueling)
    set_constant_q_values(agent.online_network, [1.0, 5.0, 2.0])  # selects action 1
    set_constant_q_values(agent.target_network, [10.0, 3.0, 7.0])  # values it at 3
    batch = make_batch(
        rewards=[1.0, 1.0, 1.0, 0.5],
        terminated=[0.0, 1.0, 0.0, 1.0],
        truncated=[0.0, 0.0, 1.0, 1.0],
    )

    targets = agent.compute_targets(batch)

    # Q_target(s', argmax_a Q_online(s', a)) = 3.0, not max_a Q_target(s', a) = 10.0;
    # terminated transitions stop bootstrapping, truncated ones still bootstrap.
    torch.testing.assert_close(targets, torch.tensor([3.7, 1.0, 3.7, 0.5]))
    assert not targets.requires_grad


def test_standard_dqn_targets_use_the_target_maximum_for_the_same_networks():
    agent = make_agent(hidden_sizes=(), gamma=0.9, double_dqn=False)
    set_constant_q_values(agent.online_network, [1.0, 5.0, 2.0])
    set_constant_q_values(agent.target_network, [10.0, 3.0, 7.0])

    targets = agent.compute_targets(make_batch([1.0], [0.0], [0.0]))

    torch.testing.assert_close(targets, torch.tensor([1.0 + 0.9 * 10.0]))


def test_double_dqn_selects_the_next_action_of_each_transition():
    agent = make_agent(hidden_sizes=(), gamma=1.0, double_dqn=True)
    online_layer = agent.online_network.layers[-1]
    with torch.no_grad():
        # Q_online(s', a) = s'[a]: the selected action is the hot entry of s'.
        online_layer.weight.copy_(torch.eye(NUM_ACTIONS, OBSERVATION_DIM))
        online_layer.bias.zero_()
    set_constant_q_values(agent.target_network, [10.0, 3.0, 7.0])
    batch = make_batch(rewards=[0.0, 0.0], terminated=[0.0, 0.0], truncated=[0.0, 0.0])._replace(
        next_observations=torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
    )

    targets = agent.compute_targets(batch)

    torch.testing.assert_close(targets, torch.tensor([3.0, 7.0]))


def test_double_dqn_equals_dqn_while_both_networks_agree():
    double = make_agent(seed=3, double_dqn=True)
    standard = make_agent(seed=3, double_dqn=False)
    batch = make_batch(rewards=[0.5] * 8, terminated=[0.0] * 8, truncated=[0.0] * 8)._replace(
        next_observations=torch.randn(
            8, OBSERVATION_DIM, generator=torch.Generator().manual_seed(0)
        ),
    )

    # A fresh target network is a copy of the online network, so both pick the same
    # next action and Double DQN's target equals the standard maximum.
    torch.testing.assert_close(double.compute_targets(batch), standard.compute_targets(batch))


@pytest.mark.parametrize("dueling", [False, True])
def test_double_dqn_update_trains_the_online_network(dueling):
    agent = make_agent(double_dqn=True, dueling=dueling)
    fill(agent, 20)
    target_before = [parameter.clone() for parameter in agent.target_network.parameters()]
    online_before = [parameter.clone() for parameter in agent.online_network.parameters()]

    loss = agent.update()

    assert loss is not None
    assert np.isfinite(loss)
    online_after = list(agent.online_network.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(online_before, online_after, strict=True))
    for before, after in zip(target_before, agent.target_network.parameters(), strict=True):
        assert torch.equal(before, after)


def test_loss_is_huber_on_chosen_action():
    agent = make_agent(hidden_sizes=())
    set_constant_q_values(agent.online_network, [0.0, 0.0, 0.0])
    batch = make_batch(rewards=[0.5, 3.0], terminated=[1.0, 1.0], truncated=[0.0, 0.0])

    loss, td_errors = agent.compute_loss(batch)

    # Quadratic below 1 (0.5 * 0.5**2), linear above (3.0 - 0.5).
    assert loss.item() == pytest.approx((0.125 + 2.5) / 2)
    torch.testing.assert_close(td_errors, torch.tensor([-0.5, -3.0]))
    assert not td_errors.requires_grad


def test_importance_weights_scale_each_transition_loss():
    agent = make_agent(hidden_sizes=())
    set_constant_q_values(agent.online_network, [0.0, 0.0, 0.0])
    batch = make_batch(rewards=[0.5, 3.0], terminated=[1.0, 1.0], truncated=[0.0, 0.0])

    loss, _ = agent.compute_loss(batch._replace(weights=torch.tensor([1.0, 0.2])))

    assert loss.item() == pytest.approx((0.125 + 0.2 * 2.5) / 2)


# Learning updates


def test_update_waits_for_enough_transitions():
    agent = make_agent(batch_size=4, learning_starts=10)

    fill(agent, 9)
    assert agent.update() is None
    assert agent.num_updates == 0

    fill(agent, 1)
    assert isinstance(agent.update(), float)
    assert agent.num_updates == 1


def test_update_uses_adam_and_changes_only_online_network():
    agent = make_agent()
    online_before = [parameter.clone() for parameter in agent.online_network.parameters()]
    target_before = [parameter.clone() for parameter in agent.target_network.parameters()]
    fill(agent, 20)

    agent.update()

    assert isinstance(agent.optimizer, torch.optim.Adam)
    assert agent.optimizer.param_groups[0]["lr"] == SMALL_CONFIG.learning_rate
    for before, after in zip(online_before, agent.online_network.parameters(), strict=True):
        assert not torch.equal(before, after)
    for before, after in zip(target_before, agent.target_network.parameters(), strict=True):
        assert torch.equal(before, after)
        assert not after.requires_grad


def test_gradients_are_clipped_to_max_norm():
    agent = make_agent(max_grad_norm=0.01)
    fill(agent, 20, reward=1_000.0)

    agent.update()

    gradients = [parameter.grad for parameter in agent.online_network.parameters()]
    total_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
    assert total_norm.item() <= 0.01 * (1 + 1e-4)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"double_dqn": True},
        {"dueling": True},
        {"dueling": True, "double_dqn": True},
        {"prioritized_replay": True},
        {"prioritized_replay": True, "dueling": True, "double_dqn": True},
    ],
)
def test_agent_learns_rewarding_action_in_one_step_task(overrides):
    agent = make_agent(seed=1, learning_rate=0.01, batch_size=16, **overrides)
    observation = np.array([1, 0, 0, 0], dtype=np.int32)
    for index in range(60):
        action = index % NUM_ACTIONS
        agent.observe(observation, action, float(action == 2), observation, True, False)

    for _ in range(300):
        agent.update()

    q_values = agent.online_network(torch.as_tensor(observation)).detach()
    assert agent.eval().act(observation) == 2
    torch.testing.assert_close(q_values, torch.tensor([0.0, 0.0, 1.0]), atol=0.1, rtol=0)


# Target network synchronisation


@pytest.mark.parametrize("dueling", [False, True])
def test_target_network_starts_as_copy_of_online_network(dueling):
    agent = make_agent(dueling=dueling)

    assert parameters_equal(agent.online_network, agent.target_network)
    assert agent.online_network is not agent.target_network


def test_hard_sync_happens_every_target_update_interval():
    agent = make_agent(target_update_interval=3, tau=1.0)
    fill(agent, 20)

    agent.update()
    agent.update()
    assert not parameters_equal(agent.online_network, agent.target_network)

    agent.update()
    assert parameters_equal(agent.online_network, agent.target_network)


def test_soft_sync_moves_target_by_tau():
    agent = make_agent(target_update_interval=1, tau=0.25)
    fill(agent, 20)
    target_before = [parameter.clone() for parameter in agent.target_network.parameters()]

    agent.update()

    for before, target, online in zip(
        target_before,
        agent.target_network.parameters(),
        agent.online_network.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(target, before + 0.25 * (online - before))


# Checkpoints


@pytest.mark.parametrize("dueling", [False, True])
def test_state_dict_restores_learned_state_into_another_agent(dueling):
    trained = make_agent(seed=0, target_update_interval=2, dueling=dueling)
    fill(trained, 20)
    for _ in range(3):
        trained.update()
    restored = make_agent(seed=1, target_update_interval=2, dueling=dueling)

    restored.load_state_dict(trained.state_dict())

    assert parameters_equal(restored.online_network, trained.online_network)
    assert parameters_equal(restored.target_network, trained.target_network)
    assert (restored.num_steps, restored.num_updates) == (20, 3)
    assert restored.epsilon == trained.epsilon
    assert restored.optimizer.state_dict()["state"][0]["step"] == 3
    assert len(restored.replay_buffer) == 0


# Integration


@pytest.mark.parametrize("dueling", [False, True])
def test_acts_and_learns_on_device(device, dueling):
    agent = make_agent(device=device, dueling=dueling)
    fill(agent, 20)

    action = agent.act(np.zeros(OBSERVATION_DIM, dtype=np.int32))
    loss = agent.update()

    assert 0 <= action < NUM_ACTIONS
    assert loss is not None
    assert next(agent.online_network.parameters()).device.type == device


def test_runs_a_grid_world_episode():
    env = GridWorld(grid_size=3, num_agents=1, max_cycles=20)
    agent = DQNAgent(
        observation_dim=env.observation_space("agent_0").shape[0],
        num_actions=env.action_space("agent_0").n,
        config=replace(SMALL_CONFIG, hidden_sizes=(32,)),
        seed=0,
    )
    observations, _ = env.reset(seed=0)

    while env.agents:
        observation = observations["agent_0"]
        action = agent.act(observation)
        observations, rewards, terminations, truncations, _ = env.step({"agent_0": action})
        agent.observe(
            observation,
            action,
            rewards["agent_0"],
            observations["agent_0"],
            terminations["agent_0"],
            truncations["agent_0"],
        )
        agent.update()

    assert agent.num_steps == len(agent.replay_buffer) > 0
