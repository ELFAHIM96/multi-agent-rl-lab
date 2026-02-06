import numpy as np
import pytest
import torch

from environments.grid_world import GridWorld
from utils.replay_buffer import MultiAgentReplayBuffer, ReplayBatch, ReplayBuffer

OBSERVATION_SHAPE = (4,)


def make_observation(value: float) -> np.ndarray:
    return np.full(OBSERVATION_SHAPE, value, dtype=np.int32)


def fill(buffer: ReplayBuffer, count: int, start: int = 0) -> None:
    """Add ``count`` transitions whose fields all encode their insertion index."""
    for index in range(start, start + count):
        buffer.add(
            observation=make_observation(index),
            action=index % 5,
            reward=float(index),
            next_observation=make_observation(index + 1),
            terminated=index % 2 == 0,
            truncated=index % 3 == 0,
        )


def assert_batches_equal(first: ReplayBatch, second: ReplayBatch) -> None:
    for name, first_field, second_field in zip(ReplayBatch._fields, first, second, strict=True):
        if isinstance(first_field, torch.Tensor):
            assert torch.equal(first_field, second_field), name
        else:  # prioritized indices (NumPy), or None for uniform weights and indices
            np.testing.assert_array_equal(first_field, second_field, err_msg=name)


def test_add_stores_every_field():
    buffer = ReplayBuffer(capacity=4)
    buffer.add(
        observation=make_observation(1),
        action=3,
        reward=0.5,
        next_observation=make_observation(2),
        terminated=True,
        truncated=False,
    )

    batch = buffer.sample(batch_size=1)

    assert len(buffer) == 1
    assert torch.equal(batch.observations[0], torch.ones(OBSERVATION_SHAPE))
    assert batch.actions.item() == 3
    assert batch.rewards.item() == pytest.approx(0.5)
    assert torch.equal(batch.next_observations[0], torch.full(OBSERVATION_SHAPE, 2.0))
    assert batch.terminated.item() == 1.0
    assert batch.truncated.item() == 0.0


def test_length_grows_until_capacity():
    buffer = ReplayBuffer(capacity=5)
    assert len(buffer) == 0
    assert not buffer.is_full

    fill(buffer, count=3)
    assert len(buffer) == 3
    assert not buffer.is_full

    fill(buffer, count=10, start=3)
    assert len(buffer) == 5
    assert buffer.is_full


def test_full_buffer_replaces_oldest_transitions():
    buffer = ReplayBuffer(capacity=5, seed=0)
    fill(buffer, count=8)

    batch = buffer.sample(batch_size=5)

    stored_rewards = sorted(batch.rewards.tolist())
    assert stored_rewards == [3.0, 4.0, 5.0, 6.0, 7.0]
    for observation, reward in zip(batch.observations, batch.rewards, strict=True):
        assert torch.all(observation == reward)


def test_sample_returns_distinct_stored_transitions():
    buffer = ReplayBuffer(capacity=20, seed=1)
    fill(buffer, count=20)

    batch = buffer.sample(batch_size=20)

    assert sorted(batch.rewards.tolist()) == [float(index) for index in range(20)]


def test_sampling_is_reproducible_with_same_seed():
    first = ReplayBuffer(capacity=50, seed=42)
    second = ReplayBuffer(capacity=50, seed=42)
    fill(first, count=50)
    fill(second, count=50)

    for _ in range(3):
        assert_batches_equal(first.sample(batch_size=8), second.sample(batch_size=8))


def test_different_seeds_produce_different_batches():
    first = ReplayBuffer(capacity=50, seed=1)
    second = ReplayBuffer(capacity=50, seed=2)
    fill(first, count=50)
    fill(second, count=50)

    assert not torch.equal(first.sample(16).rewards, second.sample(16).rewards)


def test_batch_dimensions_and_dtypes():
    buffer = ReplayBuffer(capacity=10)
    fill(buffer, count=10)

    batch = buffer.sample(batch_size=6)

    assert batch.observations.shape == (6, *OBSERVATION_SHAPE)
    assert batch.next_observations.shape == (6, *OBSERVATION_SHAPE)
    for vector in (batch.actions, batch.rewards, batch.terminated, batch.truncated):
        assert vector.shape == (6,)
    assert batch.observations.dtype == torch.float32
    assert batch.next_observations.dtype == torch.float32
    assert batch.actions.dtype == torch.int64
    assert batch.rewards.dtype == torch.float32
    assert batch.terminated.dtype == torch.float32
    assert batch.truncated.dtype == torch.float32
    assert (batch.weights, batch.indices) == (None, None)
    assert all(field.device.type == "cpu" for field in batch if field is not None)


def test_multidimensional_observations_keep_their_shape():
    buffer = ReplayBuffer(capacity=3)
    observation = np.zeros((2, 3, 3))
    buffer.add(observation, 0, 0.0, observation, False, False)

    batch = buffer.sample(batch_size=1)

    assert batch.observations.shape == (1, 2, 3, 3)


def test_batch_supports_pytorch_operations():
    buffer = ReplayBuffer(capacity=10)
    fill(buffer, count=10)
    batch = buffer.sample(batch_size=4)
    q_values = torch.zeros(4, 5)

    selected = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)
    targets = batch.rewards + 0.99 * (1.0 - batch.terminated) * selected

    assert targets.shape == (4,)


@pytest.mark.parametrize("capacity", [0, -1])
def test_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=capacity)


@pytest.mark.parametrize(
    ("batch_size", "message"),
    [(0, "batch_size must be positive"), (4, "cannot sample 4 transitions")],
)
def test_rejects_invalid_batch_size(batch_size, message):
    buffer = ReplayBuffer(capacity=10)
    fill(buffer, count=3)

    with pytest.raises(ValueError, match=message):
        buffer.sample(batch_size=batch_size)


def test_rejects_mismatched_observation_shape():
    buffer = ReplayBuffer(capacity=10)
    fill(buffer, count=1)

    with pytest.raises(ValueError, match="shape"):
        buffer.add(np.zeros(3), 0, 0.0, np.zeros(3), False, False)


def test_multi_agent_buffers_are_independent():
    buffers = MultiAgentReplayBuffer(["agent_0", "agent_1"], capacity=10, seed=0)
    fill(buffers["agent_0"], count=4)
    fill(buffers["agent_1"], count=2, start=100)

    assert buffers.agents == ["agent_0", "agent_1"]
    assert len(buffers["agent_0"]) == 4
    assert len(buffers["agent_1"]) == 2
    assert buffers["agent_0"] is not buffers["agent_1"]
    assert all(reward < 100 for reward in buffers["agent_0"].sample(4).rewards.tolist())
    assert all(reward >= 100 for reward in buffers["agent_1"].sample(2).rewards.tolist())


def test_multi_agent_sampling_is_reproducible_and_per_agent():
    def make_buffers() -> MultiAgentReplayBuffer:
        buffers = MultiAgentReplayBuffer(["agent_0", "agent_1"], capacity=50, seed=3)
        for agent in buffers.agents:
            fill(buffers[agent], count=50)
        return buffers

    first = make_buffers().sample(batch_size=8)
    second = make_buffers().sample(batch_size=8)

    assert set(first) == {"agent_0", "agent_1"}
    for agent in first:
        assert_batches_equal(first[agent], second[agent])
    assert not torch.equal(first["agent_0"].rewards, first["agent_1"].rewards)


def test_multi_agent_add_accepts_grid_world_step_output():
    env = GridWorld(grid_size=4, num_agents=2, max_cycles=5)
    buffers = MultiAgentReplayBuffer(env.possible_agents, capacity=20, seed=0)
    observations, _ = env.reset(seed=0)

    steps = 0
    while env.agents:
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        next_observations, rewards, terminations, truncations, _ = env.step(actions)
        buffers.add(observations, actions, rewards, next_observations, terminations, truncations)
        observations = next_observations
        steps += 1

    batches = buffers.sample(batch_size=steps)
    for agent in env.possible_agents:
        assert len(buffers[agent]) == steps
        assert batches[agent].observations.shape == (steps, 4)


@pytest.mark.parametrize("agents", [[], ["agent_0", "agent_0"]])
def test_multi_agent_rejects_invalid_agents(agents):
    with pytest.raises(ValueError, match="agent"):
        MultiAgentReplayBuffer(agents, capacity=10)
