import pytest

from evaluation.baseline_evaluation import evaluate_baselines


def test_evaluate_baselines_is_reproducible_and_greedy_succeeds():
    seeds = [3, 11, 29]
    kwargs = {"episode_seeds": seeds, "grid_size": 3, "num_agents": 2, "max_cycles": 10}

    first = evaluate_baselines(**kwargs)
    second = evaluate_baselines(**kwargs)

    assert first == second
    assert first["greedy"].success_rate == 1.0
    assert first["greedy"].mean_episode_length <= 4
    assert first["random"].success_rate <= 1.0


def test_evaluation_requires_at_least_one_seed():
    with pytest.raises(ValueError, match="episode_seeds"):
        evaluate_baselines([])
