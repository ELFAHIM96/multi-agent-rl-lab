import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from PIL import Image

from agents.dqn_agent import DQNConfig
from environments.grid_world import GridWorld
from evaluation.policies import load_trained_run, make_baseline
from evaluation.runner import evaluation_seeds, run_episode
from training.config import ExperimentConfig, TrainingConfig
from training.trainer import Trainer
from visualization import animation
from visualization.animation import create_figure, frame_sequence, save_frame, save_gif
from visualization.render import AGENT_COLORS, MAX_AGENTS, agent_colors, draw_frame, frame_title
from visualization.trajectory import (
    RUNNING,
    SUCCESS,
    TIME_LIMIT,
    record_episode,
    record_episodes,
)

ROOT = Path(__file__).parents[1]
ENVIRONMENT = {"grid_size": 3, "num_agents": 2, "max_cycles": 15}
SEED = evaluation_seeds(seed=0, num_episodes=1)[0]
HEADLESS_ENV = {**os.environ, "MPLBACKEND": "Agg"}
SCRIPT = ROOT / "scripts" / "visualize.py"


def greedy_trajectory(environment: dict | None = None, seed: int = SEED):
    env = GridWorld(**(environment or ENVIRONMENT))
    return record_episode(env, make_baseline("greedy", env.possible_agents), seed, "greedy")


def random_trajectory(environment: dict | None = None, seed: int = SEED):
    env = GridWorld(**(environment or ENVIRONMENT))
    return record_episode(env, make_baseline("random", env.possible_agents), seed, "random")


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory) -> Path:
    """A short IDQN training run with checkpoints."""
    output_dir = tmp_path_factory.mktemp("run")
    config = ExperimentConfig(
        environment=ENVIRONMENT,
        agent=DQNConfig(hidden_sizes=(16,), batch_size=4, learning_starts=0),
        training=TrainingConfig(num_episodes=3, device="cpu", output_dir=str(output_dir)),
    )
    Trainer(config).train()
    return output_dir


# Trajectory recording


def test_trajectory_records_the_reset_state_and_every_step():
    env = GridWorld(**ENVIRONMENT)
    initial, _ = env.reset(seed=SEED)
    trajectory = greedy_trajectory()

    first = trajectory.frames[0]
    assert (first.step, first.actions, first.reward, first.status) == (0, {}, 0.0, RUNNING)
    for agent in trajectory.agents:
        assert first.positions[agent] == tuple(initial[agent][:2])
        assert first.goals[agent] == tuple(initial[agent][2:])
    assert [frame.step for frame in trajectory.frames] == list(range(trajectory.length + 1))
    assert trajectory.agents == ("agent_0", "agent_1")
    assert (trajectory.grid_size, trajectory.max_cycles, trajectory.seed) == (3, 15, SEED)


def test_agents_move_at_most_one_cell_per_step_and_goals_stay_fixed():
    trajectory = random_trajectory()

    for previous, frame in zip(trajectory.frames, trajectory.frames[1:], strict=False):
        assert set(frame.actions) == set(trajectory.agents)
        assert frame.goals == trajectory.frames[0].goals
        for agent in trajectory.agents:
            (row, column), (new_row, new_column) = previous.positions[agent], frame.positions[agent]
            assert abs(row - new_row) + abs(column - new_column) <= 1


def test_successful_episode_ends_with_every_agent_at_its_goal():
    trajectory = greedy_trajectory()

    final = trajectory.final
    assert final.status == SUCCESS
    assert final.goals_reached == len(trajectory.agents)
    assert all(final.at_goal(agent) for agent in trajectory.agents)
    assert final.reward == 1.0
    assert final.rewards == {"agent_0": 1.0, "agent_1": 1.0}
    assert all(frame.status == RUNNING for frame in trajectory.frames[:-1])


def test_truncated_episode_ends_at_the_time_limit():
    trajectory = random_trajectory({"grid_size": 10, "num_agents": 1, "max_cycles": 3})

    assert trajectory.length == 3
    assert trajectory.final.status == TIME_LIMIT
    assert trajectory.final.truncated == {"agent_0"}
    assert trajectory.final.reward == 0.0


def test_recording_matches_the_evaluated_episode():
    env = GridWorld(**ENVIRONMENT)
    reward, length, success = run_episode(env, make_baseline("random", env.possible_agents), SEED)

    trajectory = random_trajectory()

    assert (trajectory.final.reward, trajectory.length) == (reward, length)
    assert (trajectory.final.status == SUCCESS) == success


def test_recording_is_reproducible_for_the_same_seed():
    first, second = random_trajectory(), random_trajectory()
    other = random_trajectory(seed=evaluation_seeds(seed=1, num_episodes=1)[0])

    assert first == second
    assert first.frames != other.frames


def test_path_lists_visited_cells_up_to_a_frame():
    trajectory = random_trajectory()

    path = trajectory.path("agent_0", upto=2)

    assert path == [trajectory.frames[i].positions["agent_0"] for i in range(3)]
    assert len(trajectory.path("agent_0")) == len(trajectory.frames)


def test_record_episodes_numbers_episodes_and_uses_each_seed():
    env = GridWorld(**ENVIRONMENT)
    seeds = evaluation_seeds(seed=0, num_episodes=3)

    trajectories = record_episodes(env, make_baseline("greedy", env.possible_agents), seeds)

    assert [t.episode for t in trajectories] == [1, 2, 3]
    assert [t.seed for t in trajectories] == seeds


def test_trained_checkpoint_is_recorded_greedily_without_learning(trained_run):
    policy = load_trained_run(trained_run, ENVIRONMENT)
    steps = {agent: policy[agent].num_steps for agent in policy.agents}

    trajectory = record_episode(GridWorld(**ENVIRONMENT), policy, SEED, "idqn")
    again = record_episode(GridWorld(**ENVIRONMENT), policy, SEED, "idqn")

    assert trajectory == again
    assert trajectory.algorithm == "idqn"
    for agent in policy.agents:
        assert not policy[agent].training
        assert len(policy[agent].replay_buffer) == 0
        assert policy[agent].num_steps == steps[agent]


# Rendering


def test_agent_colors_follow_palette_order_and_are_distinct():
    agents = [f"agent_{index}" for index in range(MAX_AGENTS)]

    colors = agent_colors(agents)

    assert list(colors.values()) == list(AGENT_COLORS)
    assert len(set(colors.values())) == MAX_AGENTS
    with pytest.raises(ValueError, match="at most 8 agents"):
        agent_colors([*agents, "agent_8"])


def test_frame_shows_agents_at_their_cells_with_goals_and_paths():
    trajectory = random_trajectory()
    index = min(4, trajectory.length)
    frame = trajectory.frames[index]
    axes = create_figure().axes[0]

    draw_frame(axes, trajectory, index)

    colors = agent_colors(trajectory.agents)
    for agent in trajectory.agents:
        (marker,) = [p for p in axes.patches if p.get_gid() == f"agent:{agent}"]
        assert isinstance(marker, Circle)
        column, row = marker.center
        assert (round(row), round(column)) == frame.positions[agent]
        (goal,) = [p for p in axes.patches if p.get_gid() == f"goal:{agent}"]
        goal_column, goal_row = goal.get_x() + goal.get_width() / 2, goal.get_y() + 0.4
        assert (round(goal_row), round(goal_column)) == frame.goals[agent]
        assert marker.get_facecolor()[:3] == goal.get_facecolor()[:3]
        assert marker.get_facecolor()[:3] == pytest.approx(
            tuple(int(colors[agent][i : i + 2], 16) / 255 for i in (1, 3, 5))
        )
        (path,) = [line for line in axes.lines if line.get_gid() == f"path:{agent}"]
        assert len(path.get_xdata()) == index + 1


def test_frame_caption_and_legend_report_progress_and_status():
    trajectory = greedy_trajectory()
    axes = create_figure().axes[0]

    draw_frame(axes, trajectory, trajectory.length)

    title = axes.get_title(loc="left")
    assert title == frame_title(trajectory, trajectory.length)
    assert f"Greedy · Episode 1 · Step {trajectory.length}/15" in title
    assert "Reward 1.00 · Goals 2/2 · Success" in title
    legend = [text.get_text() for text in axes.get_legend().get_texts()]
    assert legend == ["agent_0: at goal, reward 1.00", "agent_1: at goal, reward 1.00"]


def test_redrawing_replaces_the_previous_frame():
    trajectory = random_trajectory()
    axes = create_figure().axes[0]

    draw_frame(axes, trajectory, 0)
    count = len(axes.patches)
    draw_frame(axes, trajectory, trajectory.length)

    assert len(axes.patches) == count


# Animation and export


def test_frame_sequence_plays_every_frame_and_holds_each_ending():
    first, second = greedy_trajectory(), random_trajectory()

    sequence = frame_sequence([first, second], hold_frames=2)

    last_first = len(first.frames) - 1
    expected_first = [(0, i) for i in range(len(first.frames))] + [(0, last_first)] * 2
    assert sequence[: len(expected_first)] == expected_first
    assert sequence[len(expected_first)] == (1, 0)
    assert len(sequence) == len(first.frames) + len(second.frames) + 4
    with pytest.raises(ValueError, match="at least one"):
        frame_sequence([])
    with pytest.raises(ValueError, match="hold_frames"):
        frame_sequence([first], hold_frames=-1)


def test_save_frame_writes_an_image(tmp_path):
    path = save_frame(greedy_trajectory(), tmp_path / "frames" / "last.png")

    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == (500, 620)


def test_save_gif_writes_an_animation_of_several_episodes(tmp_path):
    trajectories = [random_trajectory(), greedy_trajectory()]

    path = save_gif(trajectories, tmp_path / "episode.gif", fps=10, hold_frames=0, dpi=40)

    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames > 1
        # Pillow merges identical consecutive frames, so there can be fewer.
        assert image.n_frames <= sum(len(t.frames) for t in trajectories)


def test_animation_rejects_bad_fps():
    with pytest.raises(ValueError, match="fps"):
        animation.animate([greedy_trajectory()], create_figure(), fps=0)


def test_show_builds_an_interactive_animation(monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("agg")
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    trajectory = greedy_trajectory()

    result = animation.show([trajectory])
    figure = plt.gcf()
    figure.canvas.draw()  # what a window does first; this starts the animation
    result.event_source.stop()

    assert shown == [True]
    assert isinstance(result, FuncAnimation)
    assert figure.axes[0].get_title(loc="left") == frame_title(trajectory, 0)
    plt.close("all")


def test_visualisation_runs_without_pyplot_or_a_display(tmp_path):
    code = (
        "import sys\n"
        "from environments.grid_world import GridWorld\n"
        "from evaluation.policies import make_baseline\n"
        "from visualization import record_episode, save_gif\n"
        "env = GridWorld(grid_size=3, num_agents=2, max_cycles=5)\n"
        "trajectory = record_episode(env, make_baseline('random', env.possible_agents), 1)\n"
        f"save_gif([trajectory], {str(tmp_path / 'a.gif')!r}, dpi=30)\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
    )
    environment = {key: value for key, value in os.environ.items() if key != "DISPLAY"}

    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=False
    )

    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "a.gif").exists()


# Script


@pytest.fixture(scope="module")
def visualize_script():
    """``scripts/visualize.py`` loaded as a module, to call it without a new process."""
    spec = importlib.util.spec_from_file_location("visualize_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def environment_config(tmp_path) -> Path:
    path = tmp_path / "environment.yaml"
    path.write_text(yaml.safe_dump({"grid_world": ENVIRONMENT}))
    return path


def test_script_runs_as_a_program(tmp_path, environment_config):
    gif = tmp_path / "greedy.gif"

    completed = subprocess.run(
        [
            *(sys.executable, str(SCRIPT), "greedy"),
            *("--environment-config", str(environment_config), "--gif", str(gif)),
        ],
        env=HEADLESS_ENV,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Episode 1:" in completed.stderr
    assert Image.open(gif).format == "GIF"


def test_script_animates_the_random_baseline(
    tmp_path, environment_config, visualize_script, caplog
):
    gif = tmp_path / "random.gif"

    with caplog.at_level(logging.INFO):
        visualize_script.main(
            ["random", "--environment-config", str(environment_config), "--gif", str(gif)]
        )

    assert "Episode 1:" in caplog.text
    assert Image.open(gif).format == "GIF"


def test_script_animates_a_trained_checkpoint(
    tmp_path, environment_config, trained_run, visualize_script, caplog
):
    gif = tmp_path / "idqn.gif"

    with caplog.at_level(logging.INFO):
        visualize_script.main(
            [
                "idqn",
                *("--run", str(trained_run), "--checkpoint", "episode_000003.pt"),
                *("--environment-config", str(environment_config)),
                *("--episodes", "2", "--gif", str(gif)),
            ]
        )

    assert "Episode 2:" in caplog.text
    assert gif.exists()


def test_script_rejects_a_run_of_another_family(environment_config, trained_run, visualize_script):
    with pytest.raises(SystemExit, match="is a idqn run, not ps_dqn"):
        visualize_script.main(
            ["ps_dqn", "--run", str(trained_run), "--environment-config", str(environment_config)]
        )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["idqn"], "--run is required"),
        (["ps_dqn"], "--run is required"),
        (["greedy", "--no-gif"], "nothing to do"),
    ],
)
def test_script_rejects_incomplete_requests(visualize_script, capsys, args, message):
    with pytest.raises(SystemExit) as exit_info:
        visualize_script.parse_args(args)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
