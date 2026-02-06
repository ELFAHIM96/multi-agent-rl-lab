import numpy as np
import pytest
import torch

from utils.prioritized_replay_buffer import PrioritizedReplayBuffer

OBSERVATION_DIM = 4


def make_buffer(capacity: int = 10, seed: int = 0, **kwargs) -> PrioritizedReplayBuffer:
    return PrioritizedReplayBuffer(capacity, seed=seed, **kwargs)


def fill(buffer: PrioritizedReplayBuffer, count: int, start: int = 0) -> None:
    """Add ``count`` transitions whose reward is their insertion index."""
    for index in range(start, start + count):
        observation = np.full(OBSERVATION_DIM, index, dtype=np.int32)
        buffer.add(observation, index % 3, float(index), observation + 1, False, False)


def sample_indices(buffer: PrioritizedReplayBuffer, num_batches: int) -> np.ndarray:
    """Indices of ``num_batches`` batches, each as large as the buffer allows."""
    return np.concatenate([buffer.sample(len(buffer)).indices for _ in range(num_batches)])


def expected_priorities(td_errors, alpha: float, epsilon: float = 1e-6) -> np.ndarray:
    return (np.abs(np.asarray(td_errors, dtype=np.float64)) + epsilon) ** alpha


# Sampling probabilities


def test_probabilities_are_proportional_to_priorities():
    buffer = make_buffer(capacity=4, alpha=0.5)
    fill(buffer, 4)
    td_errors = [0.0, 1.0, -3.0, 8.0]

    buffer.update_priorities(np.arange(4), np.array(td_errors))

    priorities = expected_priorities(td_errors, alpha=0.5)
    np.testing.assert_allclose(buffer.probabilities(), priorities / priorities.sum())


def test_zero_alpha_samples_uniformly():
    buffer = make_buffer(capacity=4, alpha=0.0)
    fill(buffer, 4)

    buffer.update_priorities(np.arange(4), np.array([0.0, 1.0, 10.0, 100.0]))

    np.testing.assert_allclose(buffer.probabilities(), np.full(4, 0.25))


def test_sampling_frequencies_follow_the_probabilities():
    buffer = make_buffer(capacity=4, alpha=1.0, seed=1)
    fill(buffer, 4)
    buffer.update_priorities(np.arange(4), np.array([1.0, 2.0, 3.0, 4.0]))

    counts = np.bincount(sample_indices(buffer, num_batches=4_000), minlength=4)

    np.testing.assert_allclose(counts / counts.sum(), [0.1, 0.2, 0.3, 0.4], atol=0.01)


def test_batch_holds_the_transitions_at_its_indices():
    buffer = make_buffer(capacity=10)
    fill(buffer, 10)

    batch = buffer.sample(6)

    assert batch.indices.shape == (6,)
    assert ((batch.indices >= 0) & (batch.indices < 10)).all()
    np.testing.assert_array_equal(batch.rewards.numpy(), batch.indices.astype(np.float32))
    np.testing.assert_array_equal(batch.actions.numpy(), batch.indices % 3)


# Priority updates


def test_new_transitions_get_the_highest_priority_seen():
    buffer = make_buffer(capacity=10, alpha=1.0)
    fill(buffer, 3)
    buffer.update_priorities(np.array([0, 1, 2]), np.array([0.5, 4.0, 2.0]))

    fill(buffer, 1, start=3)

    probabilities = buffer.probabilities()
    assert probabilities[3] == pytest.approx(probabilities[1])
    assert probabilities[3] == probabilities.max()


def test_first_transitions_share_the_initial_priority():
    buffer = make_buffer(capacity=10)
    fill(buffer, 5)

    np.testing.assert_allclose(buffer.probabilities(), np.full(5, 0.2))


def test_update_changes_only_the_given_transitions():
    buffer = make_buffer(capacity=10, alpha=1.0)
    fill(buffer, 5)

    buffer.update_priorities(np.array([1, 3]), np.array([0.25, -0.5]))

    # Untouched transitions keep the initial priority of 1.
    priorities = buffer.probabilities() / buffer.probabilities()[0]
    np.testing.assert_allclose(priorities, [1.0, 0.25 + 1e-6, 1.0, 0.5 + 1e-6, 1.0])


def test_new_transitions_get_the_largest_priority_ever_given():
    buffer = make_buffer(capacity=10, alpha=1.0)
    fill(buffer, 2)
    buffer.update_priorities(np.array([0, 1]), np.array([5.0, 0.1]))
    buffer.update_priorities(np.array([0]), np.array([0.1]))

    fill(buffer, 1, start=2)

    # Transition 2 starts at the largest priority ever given, 5, not the current maximum.
    assert buffer.probabilities()[2] / buffer.probabilities()[1] == pytest.approx(5.0 / 0.1, 1e-4)


def test_rejects_td_errors_of_another_shape():
    buffer = make_buffer()
    fill(buffer, 5)

    with pytest.raises(ValueError, match="3 TD errors for 2 transitions"):
        buffer.update_priorities(np.array([0, 1]), np.array([1.0, 2.0, 3.0]))


# Importance-sampling weights


def test_importance_weights_correct_for_sampling_probability():
    buffer = make_buffer(capacity=4, alpha=1.0, beta=0.5)
    fill(buffer, 4)
    buffer.update_priorities(np.arange(4), np.array([1.0, 2.0, 3.0, 4.0]))
    probabilities = buffer.probabilities()

    batch = buffer.sample(4)

    raw = (4 * probabilities) ** -0.5
    expected = raw[batch.indices] / raw.max()
    torch.testing.assert_close(batch.weights, torch.tensor(expected, dtype=torch.float32))
    assert batch.weights.dtype == torch.float32
    assert batch.weights.max() <= 1.0


def test_least_likely_transition_has_weight_one():
    buffer = make_buffer(capacity=3, alpha=1.0, beta=1.0)
    fill(buffer, 3)
    buffer.update_priorities(np.arange(3), np.array([1.0, 10.0, 10.0]))

    batches = [buffer.sample(3) for _ in range(100)]

    weights = torch.cat([batch.weights for batch in batches])
    least_likely = weights[
        torch.from_numpy(np.concatenate([batch.indices for batch in batches]) == 0)
    ]
    assert len(least_likely) > 0
    torch.testing.assert_close(least_likely, torch.ones_like(least_likely))


@pytest.mark.parametrize(
    ("beta", "td_errors"), [(1.0, None), (0.0, np.arange(10.0))], ids=["equal", "zero_beta"]
)
def test_equal_priorities_or_zero_beta_give_unit_weights(beta, td_errors):
    buffer = make_buffer(beta=beta)
    fill(buffer, 10)
    if td_errors is not None:
        buffer.update_priorities(np.arange(10), td_errors)

    weights = buffer.sample(5).weights

    torch.testing.assert_close(weights, torch.ones(5))


# Beta annealing


def test_beta_anneals_linearly_to_one_per_sample():
    buffer = make_buffer(beta=0.4, beta_annealing_steps=4)
    fill(buffer, 10)

    betas = []
    for _ in range(6):
        betas.append(buffer.beta)
        buffer.sample(2)

    assert betas == pytest.approx([0.4, 0.55, 0.7, 0.85, 1.0, 1.0])
    assert buffer.num_samples == 6


def test_zero_annealing_steps_uses_full_correction_from_the_start():
    assert make_buffer(beta=0.4, beta_annealing_steps=0).beta == 1.0


def test_sampling_uses_the_current_beta():
    early, late = (make_buffer(alpha=1.0, beta=0.0, beta_annealing_steps=2) for _ in range(2))
    for buffer in (early, late):
        fill(buffer, 10)
        buffer.update_priorities(np.arange(10), np.arange(1.0, 11.0))
    late.sample(2)
    late.sample(2)

    assert (early.sample(4).weights == 1.0).all()
    assert (late.sample(4).weights < 1.0).any()


# Reproducibility


def test_same_seed_and_updates_give_the_same_batches():
    def sample_with_updates(seed: int) -> tuple[np.ndarray, torch.Tensor]:
        """Return the indices and weights of five batches, updating priorities after each."""
        buffer = make_buffer(capacity=20, seed=seed)
        fill(buffer, 20)
        indices, weights = [], []
        for _ in range(5):
            batch = buffer.sample(4)
            buffer.update_priorities(batch.indices, batch.rewards.numpy() - 10)
            indices.append(batch.indices)
            weights.append(batch.weights)
        return np.concatenate(indices), torch.cat(weights)

    first_indices, first_weights = sample_with_updates(seed=3)
    second_indices, second_weights = sample_with_updates(seed=3)
    other_indices, _ = sample_with_updates(seed=4)

    np.testing.assert_array_equal(first_indices, second_indices)
    assert torch.equal(first_weights, second_weights)
    assert not np.array_equal(first_indices, other_indices)


# Capacity management


def test_full_buffer_overwrites_the_oldest_transition_and_its_priority():
    buffer = make_buffer(capacity=3, alpha=1.0)
    fill(buffer, 3)
    buffer.update_priorities(np.arange(3), np.array([0.1, 0.2, 9.0]))

    fill(buffer, 1, start=3)  # replaces transition 0 in slot 0

    assert len(buffer) == 3
    assert buffer.is_full
    probabilities = buffer.probabilities()
    assert probabilities.shape == (3,)
    # Slot 0 now holds transition 3 at the highest priority, 9, not transition 0's 0.1.
    assert probabilities[0] == pytest.approx(probabilities[2])
    rewards = torch.cat([buffer.sample(3).rewards for _ in range(20)])
    assert 0.0 not in rewards
    assert 3.0 in rewards


def test_probabilities_cover_only_stored_transitions():
    buffer = make_buffer(capacity=100)
    fill(buffer, 7)

    assert buffer.probabilities().shape == (7,)
    assert sample_indices(buffer, num_batches=20).max() < 7


# Validation and devices


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"alpha": -0.1}, "alpha"),
        ({"beta": 1.5}, "beta must be in"),
        ({"beta_annealing_steps": -1}, "beta_annealing_steps"),
        ({"epsilon": 0.0}, "epsilon"),
        ({"capacity": 0}, "capacity"),
    ],
)
def test_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        PrioritizedReplayBuffer(**{"capacity": 10, **kwargs})


def test_rejects_batches_larger_than_the_buffer():
    buffer = make_buffer()
    fill(buffer, 3)

    with pytest.raises(ValueError, match="cannot sample 4"):
        buffer.sample(4)


def test_weights_and_transitions_are_on_the_requested_device(device):
    buffer = make_buffer()
    fill(buffer, 10)

    batch = buffer.sample(4, device=device)

    tensors = [field for field in batch if isinstance(field, torch.Tensor)]
    assert len(tensors) == 7  # the six transition fields and the weights
    assert all(tensor.device.type == device for tensor in tensors)
