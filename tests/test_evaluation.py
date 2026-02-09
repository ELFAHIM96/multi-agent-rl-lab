import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from agents.dqn_agent import DQNConfig
from algorithms import ParameterSharingDQN, algorithm_family, algorithm_key
from environments.grid_world import GridWorld
from evaluation.benchmark import BenchmarkConfig, find_runs, run_benchmark
from evaluation.metrics import episodes_frame, summarize_algorithms, summarize_runs
from evaluation.plots import (
    FALLBACK_COLOR,
    algorithm_colors,
    plot_comparison,
    plot_learning_curves,
)
from evaluation.policies import (
    ALGORITHM_LABELS,
    IndependentPolicy,
    load_run_config,
    load_trained_run,
    make_baseline,
)
from evaluation.runner import EpisodeResult, evaluate, evaluation_seeds, run_episode
from models import DuelingQNetwork
from training.config import ExperimentConfig, TrainingConfig
from training.trainer import Trainer, latest_checkpoint, resolve_checkpoint
from utils.seeding import TRAINING_SEED_BOUND
from utils.style import CATEGORICAL_COLORS

ROOT = Path(__file__).parents[1]
ENVIRONMENT = {"grid_size": 3, "num_agents": 2, "max_cycles": 15}
AGENT_CONFIG = DQNConfig(
    hidden_sizes=(16,),
    batch_size=4,
    buffer_capacity=500,
    learning_starts=0,
    epsilon_decay_steps=50,
    target_update_interval=10,
)
PNG_SIGNATURE = b"\x89PNG"


@pytest.fixture(scope="module")
def trained_runs(tmp_path_factory) -> dict[str, Trainer]:
    """Two short training runs with different seeds, saved under ``<tmp>/runs``."""
    root = tmp_path_factory.mktemp("runs")
    trainers = {}
    for seed in (0, 1):
        training = TrainingConfig(
            num_episodes=5,
            seed=seed,
            device="cpu",
            checkpoint_interval=2,
            output_dir=str(root / "seed_{seed}"),
        )
        trainer = Trainer(ExperimentConfig(ENVIRONMENT, AGENT_CONFIG, training))
        trainer.train()
        trainers[f"seed_{seed}"] = trainer
    return trainers


# The other trained variants, keyed by the variant name each run should be reported
# under, in the order the benchmark reports them: the IDQN family, then PS-DQN.
VARIANT_CONFIGS = {
    "iddqn": {"double_dqn": True},
    "dueling_idqn": {"dueling": True, "stream_hidden_sizes": (8,)},
    "dueling_iddqn": {"dueling": True, "double_dqn": True},
    "per_iddqn": {"prioritized_replay": True, "double_dqn": True},
    "ps_dqn": {"parameter_sharing": True},
    "ps_ddqn_id": {"parameter_sharing": True, "double_dqn": True, "agent_id_encoding": "one_hot"},
}
PS_VARIANTS = [k for k, overrides in VARIANT_CONFIGS.items() if overrides.get("parameter_sharing")]


@pytest.fixture(scope="module")
def variant_runs(tmp_path_factory) -> dict[str, Path]:
    """A short training run of each other DQN variant, outside ``trained_runs``."""
    root = tmp_path_factory.mktemp("variants")
    runs = {}
    for variant, overrides in VARIANT_CONFIGS.items():
        output_dir = root / f"{variant}_seed_0"
        training = TrainingConfig(
            num_episodes=5, seed=0, device="cpu", checkpoint_interval=2, output_dir=str(output_dir)
        )
        agent = replace(AGENT_CONFIG, **overrides)
        Trainer(ExperimentConfig(ENVIRONMENT, agent, training)).train()
        runs[variant] = output_dir
    return runs


def run_pattern(trained_runs: dict[str, Trainer]) -> str:
    return str(next(iter(trained_runs.values())).output_dir.parent / "seed_*")


def result(run: str, reward: float, length: int, success: bool, duration_s: float, **kwargs):
    return EpisodeResult(
        algorithm=kwargs.get("algorithm", "a"),
        run=run,
        episode=kwargs.get("episode", 0),
        seed=kwargs.get("seed", 0),
        reward=reward,
        length=length,
        success=success,
        duration_s=duration_s,
    )


def without_timing(results: list[EpisodeResult]) -> list[EpisodeResult]:
    return [replace(episode, duration_s=0.0) for episode in results]


class RecordingPolicy:
    """Wrap a policy and record the first observations of every episode."""

    def __init__(self, policy) -> None:
        self.policy = policy
        self.first_observations: list[dict[str, list[int]]] = []
        self._new_episode = False

    def reset(self, seed: int | None = None) -> None:
        self.policy.reset(seed)
        self._new_episode = True

    def act(self, observations):
        if self._new_episode:
            self.first_observations.append({a: o.tolist() for a, o in observations.items()})
            self._new_episode = False
        return self.policy.act(observations)


# Metric calculations


@pytest.fixture
def episodes() -> pd.DataFrame:
    return episodes_frame(
        [
            result("r1", 1.0, 2, True, 0.001),
            result("r1", 0.0, 4, False, 0.003, episode=1),
            result("r2", 1.0, 2, True, 0.002),
            result("r2", 1.0, 2, True, 0.002, episode=1),
            result("baseline", 0.0, 6, False, 0.010, algorithm="b"),
            result("baseline", 1.0, 2, True, 0.002, algorithm="b", episode=1),
        ]
    )


def test_run_metrics_are_computed_per_algorithm_and_run(episodes):
    runs = summarize_runs(episodes).set_index(["algorithm", "run"])

    first = runs.loc[("a", "r1")]
    assert first["episodes"] == 2
    assert first["mean_reward"] == pytest.approx(0.5)
    assert first["std_reward"] == pytest.approx(math.sqrt(0.5))
    assert first["success_rate"] == pytest.approx(0.5)
    assert first["mean_length"] == pytest.approx(3.0)
    assert first["std_length"] == pytest.approx(math.sqrt(2))
    assert first["mean_time_ms"] == pytest.approx(2.0)
    assert first["total_time_s"] == pytest.approx(0.004)
    assert runs.loc[("a", "r2"), "std_reward"] == 0.0


def test_algorithm_metrics_pool_episodes_and_measure_spread_across_runs(episodes):
    summary = summarize_algorithms(episodes)

    assert list(summary["algorithm"]) == ["a", "b"]
    a = summary.set_index("algorithm").loc["a"]
    assert (a["runs"], a["episodes"]) == (2, 4)
    assert a["mean_reward"] == pytest.approx(0.75)
    assert a["std_reward"] == pytest.approx(0.5)  # sample std of [1, 0, 1, 1]
    assert a["std_reward_across_runs"] == pytest.approx(np.std([0.5, 1.0], ddof=1))
    assert a["success_rate"] == pytest.approx(0.75)
    assert a["std_success_rate_across_runs"] == pytest.approx(np.std([0.5, 1.0], ddof=1))
    assert a["mean_length"] == pytest.approx(2.5)
    assert a["std_length"] == pytest.approx(1.0)
    assert a["total_time_s"] == pytest.approx(0.008)


def test_spread_across_runs_is_nan_for_a_single_run(episodes):
    b = summarize_algorithms(episodes).set_index("algorithm").loc["b"]

    assert b["runs"] == 1
    assert math.isnan(b["std_reward_across_runs"])
    assert math.isnan(b["std_success_rate_across_runs"])
    assert b["mean_time_ms"] == pytest.approx(6.0)


def test_summarising_no_episodes_raises():
    with pytest.raises(ValueError, match="no evaluation episodes"):
        episodes_frame([])


# Evaluation seeds


def test_evaluation_seeds_are_reproducible_distinct_and_outside_training_range():
    seeds = evaluation_seeds(seed=0, num_episodes=50)

    assert seeds == evaluation_seeds(seed=0, num_episodes=50)
    assert seeds != evaluation_seeds(seed=1, num_episodes=50)
    assert len(set(seeds)) == 50
    assert all(TRAINING_SEED_BOUND <= seed < 2 * TRAINING_SEED_BOUND for seed in seeds)


def test_evaluation_seeds_require_episodes():
    with pytest.raises(ValueError, match="num_episodes"):
        evaluation_seeds(seed=0, num_episodes=0)


def test_training_draws_environment_seeds_below_the_evaluation_range(tmp_path):
    training = TrainingConfig(num_episodes=1, device="cpu", output_dir=str(tmp_path))
    trainer = Trainer(ExperimentConfig(ENVIRONMENT, AGENT_CONFIG, training))
    seeds = []
    reset = trainer.env.reset
    trainer.env.reset = lambda seed=None, options=None: seeds.append(seed) or reset(seed=seed)

    for _ in range(20):
        trainer.run_episode()

    assert len(seeds) == 20
    assert all(0 <= seed < TRAINING_SEED_BOUND for seed in seeds)


# Evaluation behaviour


def test_algorithms_start_from_identical_states_for_identical_seeds():
    env = GridWorld(**ENVIRONMENT)
    seeds = evaluation_seeds(seed=0, num_episodes=5)
    random = RecordingPolicy(make_baseline("random", env.possible_agents))
    greedy = RecordingPolicy(make_baseline("greedy", env.possible_agents))

    evaluate(env, random, seeds, "random")
    evaluate(env, greedy, seeds, "greedy")

    assert len(random.first_observations) == 5
    assert random.first_observations == greedy.first_observations


def test_greedy_episode_succeeds_and_reports_reward_and_length():
    env = GridWorld(**ENVIRONMENT)

    reward, length, success = run_episode(env, make_baseline("greedy", env.possible_agents), 7)

    assert (reward, success) == (1.0, True)
    assert 1 <= length <= 4


def test_truncated_episode_is_a_failure():
    env = GridWorld(grid_size=10, num_agents=1, max_cycles=1)

    reward, length, success = run_episode(env, make_baseline("random", env.possible_agents), 3)

    assert (reward, length, success) == (0.0, 1, False)


def test_evaluate_records_one_timed_result_per_seed():
    env = GridWorld(**ENVIRONMENT)
    seeds = evaluation_seeds(seed=0, num_episodes=4)

    results = evaluate(env, make_baseline("random", env.possible_agents), seeds, "random")

    assert [episode.seed for episode in results] == seeds
    assert [episode.episode for episode in results] == [0, 1, 2, 3]
    assert {(episode.algorithm, episode.run) for episode in results} == {("random", "baseline")}
    assert all(episode.duration_s > 0 for episode in results)


def test_random_baseline_is_reproducible_for_the_same_seeds():
    env = GridWorld(**ENVIRONMENT)
    seeds = evaluation_seeds(seed=0, num_episodes=10)

    def run(policy_seeds: list[int]) -> list[EpisodeResult]:
        policy = make_baseline("random", env.possible_agents)
        return without_timing(evaluate(env, policy, policy_seeds, "random"))

    assert run(seeds) == run(seeds)
    assert run(seeds) != run(evaluation_seeds(seed=1, num_episodes=10))


def test_independent_policy_gives_each_agent_its_own_random_stream():
    policy = make_baseline("random", ["agent_0", "agent_1"])
    observations = {"agent_0": np.zeros(4), "agent_1": np.zeros(4)}

    policy.reset(seed=5)
    first = [policy.act(observations) for _ in range(30)]
    policy.reset(seed=5)

    assert [policy.act(observations) for _ in range(30)] == first
    assert [a["agent_0"] for a in first] != [a["agent_1"] for a in first]


def test_policies_reject_bad_arguments():
    with pytest.raises(ValueError, match="unknown baseline"):
        make_baseline("smart", ["agent_0"])
    with pytest.raises(ValueError, match="agents"):
        IndependentPolicy({})


# Checkpoints and trained IDQN


def test_latest_checkpoint_uses_the_highest_episode_number(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    for name in ("episode_9.pt", "episode_10.pt", "notes.pt"):
        (checkpoints / name).touch()

    assert latest_checkpoint(tmp_path).name == "episode_10.pt"
    assert resolve_checkpoint(tmp_path, "episode_9.pt").name == "episode_9.pt"
    with pytest.raises(FileNotFoundError, match=r"episode_3\.pt"):
        resolve_checkpoint(tmp_path, "episode_3.pt")
    with pytest.raises(FileNotFoundError, match="no checkpoints"):
        latest_checkpoint(tmp_path / "missing")


def test_load_trained_run_restores_the_trained_weights_in_evaluation_mode(trained_runs):
    trainer = trained_runs["seed_0"]

    policy = load_trained_run(trainer.output_dir, ENVIRONMENT)

    for agent in trainer.algorithm.agents:
        assert not policy[agent].training
        for loaded, trained in zip(
            policy[agent].online_network.parameters(),
            trainer.algorithm[agent].online_network.parameters(),
            strict=True,
        ):
            assert torch.equal(loaded, trained)


def test_load_trained_run_can_pick_an_earlier_checkpoint(trained_runs):
    run_dir = trained_runs["seed_0"].output_dir

    earlier = load_trained_run(run_dir, ENVIRONMENT, checkpoint="episode_000002.pt")
    latest = load_trained_run(run_dir, ENVIRONMENT)

    assert earlier["agent_0"].num_updates < latest["agent_0"].num_updates


def test_trained_runs_are_named_after_their_dqn_variant(trained_runs, variant_runs):
    standard = load_run_config(trained_runs["seed_0"].output_dir).agent

    assert (algorithm_key(standard), algorithm_family(standard)) == ("idqn", "idqn")
    for variant, run_dir in variant_runs.items():
        agent = load_run_config(run_dir).agent
        assert algorithm_key(agent) == variant
        assert algorithm_family(agent) == ("ps_dqn" if variant in PS_VARIANTS else "idqn")


def test_parameter_sharing_runs_restore_one_shared_learner(variant_runs):
    run_dir = variant_runs["ps_ddqn_id"]
    checkpoint = torch.load(latest_checkpoint(run_dir), weights_only=True)

    policy = load_trained_run(run_dir, ENVIRONMENT)

    assert isinstance(policy, ParameterSharingDQN)
    assert not policy.learner.training
    assert policy.learner.online_network.observation_dim == 4 + ENVIRONMENT["num_agents"]
    for name, weights in policy.learner.online_network.state_dict().items():
        assert torch.equal(weights, checkpoint["agents"]["shared"]["online_network"][name])


def test_dueling_runs_restore_their_dueling_networks(variant_runs):
    run_dir = variant_runs["dueling_idqn"]
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())["dqn"]

    policy = load_trained_run(run_dir, ENVIRONMENT)

    assert (saved["dueling"], saved["stream_hidden_sizes"]) == (True, [8])
    for agent in policy.agents:
        network = policy[agent].online_network
        assert isinstance(network, DuelingQNetwork)
        assert network.stream_hidden_sizes == (8,)


def test_load_trained_run_rejects_a_different_environment(trained_runs):
    with pytest.raises(ValueError, match="was trained on"):
        load_trained_run(trained_runs["seed_0"].output_dir, {**ENVIRONMENT, "grid_size": 4})


def test_trained_policy_acts_greedily_and_never_learns(trained_runs):
    policy = load_trained_run(trained_runs["seed_0"].output_dir, ENVIRONMENT)
    env = GridWorld(**ENVIRONMENT)
    seeds = evaluation_seeds(seed=0, num_episodes=5)
    before = {
        agent: (
            policy[agent].num_steps,
            policy[agent].num_updates,
            [p.clone() for p in policy[agent].online_network.parameters()],
        )
        for agent in policy.agents
    }
    actions_checked = 0

    class GreedyCheck(RecordingPolicy):
        def act(self, observations):
            nonlocal actions_checked
            actions = self.policy.act(observations)
            greedy = {a: self.policy[a].greedy_action(o) for a, o in observations.items()}
            assert actions == greedy
            actions_checked += 1
            return actions

    first = evaluate(env, GreedyCheck(policy), seeds, "idqn", run="seed_0")
    second = evaluate(env, policy, seeds, "idqn", run="seed_0")

    assert actions_checked > 0
    assert without_timing(first) == without_timing(second)
    for agent, (steps, updates, parameters) in before.items():
        assert policy[agent].epsilon > 0  # exploration would happen in training mode
        assert len(policy[agent].replay_buffer) == 0
        assert (policy[agent].num_steps, policy[agent].num_updates) == (steps, updates)
        for now, then in zip(policy[agent].online_network.parameters(), parameters, strict=True):
            assert torch.equal(now, then)


def test_trained_policy_evaluates_on_device(trained_runs, device):
    policy = load_trained_run(trained_runs["seed_0"].output_dir, ENVIRONMENT, device=device)
    env = GridWorld(**ENVIRONMENT)

    results = evaluate(env, policy, evaluation_seeds(seed=0, num_episodes=2), "idqn")

    assert len(results) == 2
    assert next(policy["agent_0"].online_network.parameters()).device.type == device


# Charts


def test_charts_are_written_as_png(tmp_path, episodes, trained_runs):
    training_metrics = {
        name: pd.read_csv(trainer.output_dir / "metrics.csv")
        for name, trainer in trained_runs.items()
    }

    comparison = plot_comparison(
        summarize_algorithms(episodes), summarize_runs(episodes), tmp_path / "a" / "c.png"
    )
    curves = plot_learning_curves(training_metrics, tmp_path / "curves.png", window=2)
    single = plot_learning_curves(
        {"seed_0": training_metrics["seed_0"]}, tmp_path / "single.png", window=2
    )

    for path in (comparison, curves, single):
        assert path.read_bytes().startswith(PNG_SIGNATURE)


def test_colours_follow_each_algorithm_across_a_benchmarks_charts():
    comparison = algorithm_colors(["random", "greedy", "ps_dqn", "idqn"])
    curves = algorithm_colors(["ps_dqn", "idqn"])

    assert comparison["random"] == CATEGORICAL_COLORS[0]
    assert comparison["greedy"] == CATEGORICAL_COLORS[1]
    # Trained variants take the next slots in their fixed order, IDQN before PS-DQN.
    assert (comparison["idqn"], comparison["ps_dqn"]) == CATEGORICAL_COLORS[2:4]
    assert curves == {name: comparison[name] for name in curves}


def test_colours_beyond_the_palette_fall_back_to_neutral():
    variants = list(ALGORITHM_LABELS)[2:12]

    colors = algorithm_colors(variants)

    assert len(set(colors[name] for name in variants[:6])) == 6
    assert {colors[name] for name in variants[6:]} == {FALLBACK_COLOR}


def test_learning_curves_reject_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="at least one run"):
        plot_learning_curves({}, tmp_path / "curves.png")
    with pytest.raises(ValueError, match="window"):
        plot_learning_curves({"run": pd.DataFrame()}, tmp_path / "curves.png", window=0)


# Benchmark configuration and runs


def test_repository_evaluation_config_loads():
    config = BenchmarkConfig.from_yaml(ROOT / "configs" / "evaluation.yaml")

    assert config.algorithms == ("random", "greedy", "idqn", "ps_dqn")
    assert config.num_episodes > 0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_episodes": 0}, "num_episodes"),
        ({"seed": -1}, "seed"),
        ({"algorithms": []}, "must not be empty"),
        ({"algorithms": ["random", "ppo"]}, "unknown algorithms"),
        ({"algorithms": ["random", "random"]}, "repeat"),
        ({"learning_curve_window": 0}, "learning_curve_window"),
    ],
)
def test_benchmark_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        BenchmarkConfig(**overrides)


def test_benchmark_config_round_trips_through_yaml(tmp_path):
    config = BenchmarkConfig(algorithms=["greedy"], runs=["a/*", "b/*"], num_episodes=7)
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump({"evaluation": config.to_dict()}))

    assert BenchmarkConfig.from_yaml(path) == config


def test_find_runs_matches_only_training_run_directories(tmp_path):
    for name in ("seed_1", "seed_0"):
        (tmp_path / "x" / name).mkdir(parents=True)
        (tmp_path / "x" / name / "config.yaml").touch()
    (tmp_path / "x" / "seed_notes").mkdir()
    (tmp_path / "y" / "seed_0").mkdir(parents=True)
    (tmp_path / "y" / "seed_0" / "config.yaml").touch()

    assert [run.name for run in find_runs([str(tmp_path / "x" / "seed_*")])] == [
        "seed_0",
        "seed_1",
    ]
    with pytest.raises(FileNotFoundError, match="no training runs"):
        find_runs([str(tmp_path / "missing" / "*")])
    with pytest.raises(ValueError, match="share the directory names"):
        find_runs([str(tmp_path / "x" / "seed_0"), str(tmp_path / "y" / "seed_0")])


# End-to-end benchmark


def test_benchmark_evaluates_every_algorithm_and_run_on_the_same_episodes(tmp_path, trained_runs):
    config = BenchmarkConfig(num_episodes=4, seed=3, runs=(run_pattern(trained_runs),))

    result = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path / "benchmark")

    episodes = result.episodes
    groups = episodes.groupby(["algorithm", "run"], sort=False)
    assert list(groups.groups) == [
        ("random", "baseline"),
        ("greedy", "baseline"),
        ("idqn", "seed_0"),
        ("idqn", "seed_1"),
    ]
    expected_seeds = evaluation_seeds(seed=3, num_episodes=4)
    for _, group in groups:
        assert list(group["seed"]) == expected_seeds

    summary = result.summary.set_index("algorithm")
    assert list(summary.index) == ["random", "greedy", "idqn"]
    assert summary.loc["idqn", "runs"] == 2
    assert summary.loc["greedy", "success_rate"] == 1.0

    output = result.output_dir
    pd.testing.assert_frame_equal(pd.read_csv(output / "episodes.csv"), episodes)
    pd.testing.assert_frame_equal(pd.read_csv(output / "runs.csv"), result.runs)
    pd.testing.assert_frame_equal(pd.read_csv(output / "summary.csv"), result.summary)
    for chart in ("comparison.png", "learning_curves.png"):
        assert (output / chart).read_bytes().startswith(PNG_SIGNATURE)
    saved = yaml.safe_load((output / "config.yaml").read_text())
    assert saved["grid_world"] == ENVIRONMENT
    assert BenchmarkConfig(**saved["evaluation"]) == config
    assert Path(saved["checkpoints"]["seed_1"]).name == "episode_000005.pt"


def test_benchmark_compares_every_dqn_variant(tmp_path, trained_runs, variant_runs):
    config = BenchmarkConfig(
        num_episodes=3, seed=3, runs=(*map(str, variant_runs.values()), run_pattern(trained_runs))
    )

    result = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path)

    summary = result.summary.set_index("algorithm")
    assert list(summary.index) == ["random", "greedy", "idqn", *VARIANT_CONFIGS]
    assert summary.loc["idqn", "runs"] == 2
    assert (summary.loc[list(VARIANT_CONFIGS), "runs"] == 1).all()
    runs = result.runs.set_index("run")["algorithm"]
    assert runs["seed_0"] == runs["seed_1"] == "idqn"
    for variant in VARIANT_CONFIGS:
        assert runs[f"{variant}_seed_0"] == variant
    seeds = result.episodes.groupby("run")["seed"].apply(list)
    expected_seeds = evaluation_seeds(seed=3, num_episodes=3)
    assert seeds["dueling_iddqn_seed_0"] == seeds["seed_0"] == expected_seeds
    for chart in ("comparison.png", "learning_curves.png"):
        assert (tmp_path / chart).read_bytes().startswith(PNG_SIGNATURE)


@pytest.mark.parametrize(
    ("algorithms", "expected"),
    [
        (
            ("random", "idqn"),
            ["random", "idqn", *[v for v in VARIANT_CONFIGS if v not in PS_VARIANTS]],
        ),
        (("ps_dqn", "greedy"), [*PS_VARIANTS, "greedy"]),
    ],
)
def test_benchmark_evaluates_only_runs_of_the_requested_families(
    tmp_path, trained_runs, variant_runs, algorithms, expected
):
    config = BenchmarkConfig(
        num_episodes=2,
        algorithms=algorithms,
        runs=(*map(str, variant_runs.values()), run_pattern(trained_runs)),
    )

    result = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path)

    assert list(result.summary["algorithm"]) == expected


def test_benchmark_skips_other_families_without_loading_them(tmp_path, trained_runs, variant_runs):
    # A PS-DQN run with no checkpoint: loading it would fail, but it is never loaded.
    unloadable = tmp_path / "runs" / "ps_no_checkpoint"
    unloadable.mkdir(parents=True)
    shutil.copy(variant_runs["ps_dqn"] / "config.yaml", unloadable)
    config = BenchmarkConfig(
        num_episodes=2, algorithms=("idqn",), runs=(str(unloadable), run_pattern(trained_runs))
    )

    result = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path / "benchmark")

    assert set(result.runs["run"]) == set(trained_runs)


def test_learning_curves_group_runs_by_algorithm(tmp_path, trained_runs, variant_runs):
    metrics = {name: pd.read_csv(t.output_dir / "metrics.csv") for name, t in trained_runs.items()}
    algorithms = dict.fromkeys(metrics, "idqn")
    for variant, run_dir in variant_runs.items():
        metrics[run_dir.name] = pd.read_csv(run_dir / "metrics.csv")
        algorithms[run_dir.name] = variant

    path = plot_learning_curves(metrics, tmp_path / "curves.png", window=2, algorithms=algorithms)

    assert path.read_bytes().startswith(PNG_SIGNATURE)


def test_benchmark_is_reproducible_apart_from_timing(tmp_path, trained_runs):
    config = BenchmarkConfig(num_episodes=3, runs=(run_pattern(trained_runs),))

    first = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path / "first").episodes
    second = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path / "second").episodes

    columns = ["algorithm", "run", "seed", "reward", "length", "success"]
    pd.testing.assert_frame_equal(first[columns], second[columns])


def test_baseline_only_benchmark_needs_no_training_runs(tmp_path):
    config = BenchmarkConfig(
        num_episodes=2, algorithms=("random", "greedy"), runs=(str(tmp_path / "none" / "*"),)
    )

    result = run_benchmark(ENVIRONMENT, config, output_dir=tmp_path)

    assert list(result.summary["algorithm"]) == ["random", "greedy"]
    assert (tmp_path / "comparison.png").exists()
    assert not (tmp_path / "learning_curves.png").exists()


def test_benchmark_without_matching_runs_fails_early(tmp_path):
    config = BenchmarkConfig(num_episodes=2, runs=(str(tmp_path / "none" / "*"),))

    with pytest.raises(FileNotFoundError, match="no training runs"):
        run_benchmark(ENVIRONMENT, config, output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


# Evaluation script


def test_evaluation_script_runs_a_small_benchmark(tmp_path, trained_runs):
    environment_path = tmp_path / "environment.yaml"
    environment_path.write_text(yaml.safe_dump({"grid_world": ENVIRONMENT}))
    evaluation_path = tmp_path / "evaluation.yaml"
    evaluation_path.write_text(yaml.safe_dump({"evaluation": BenchmarkConfig().to_dict()}))
    output_dir = tmp_path / "benchmark"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate.py"),
            *("--environment-config", str(environment_path)),
            *("--evaluation-config", str(evaluation_path)),
            *("--runs", run_pattern(trained_runs)),
            *("--episodes", "3", "--seed", "4", "--output-dir", str(output_dir)),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Benchmark summary" in completed.stderr
    summary = pd.read_csv(output_dir / "summary.csv")
    assert list(summary["algorithm"]) == ["random", "greedy", "idqn"]
    assert list(summary["episodes"]) == [3, 3, 6]
