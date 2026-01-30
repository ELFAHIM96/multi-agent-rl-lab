"""Draw one frame of a recorded GridWorld episode on Matplotlib axes.

Drawing works on any :class:`~matplotlib.axes.Axes`, from a standalone headless
:class:`~matplotlib.figure.Figure` or from pyplot, and never touches the environment.

Each agent keeps one colour for its marker, its goal and its path. Agents and goals
also carry the agent's number, so identity never depends on colour alone.
"""

import math
from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from evaluation.plots import ALGORITHM_LABELS
from visualization.trajectory import Trajectory

# Categorical palette in fixed order; an agent's colour follows its index.
AGENT_COLORS = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
MAX_AGENTS = len(AGENT_COLORS)
DARK_LABEL_COLORS = {"#f2a600"}  # fills too light for a white label
INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#e7e7e7"
BORDER = "#c2c2c2"
SURFACE = "#ffffff"

AGENT_RADIUS = 0.22
GOAL_SIZE = 0.8
# Agents sharing a cell are spread on a small ring so that none is hidden.
SPREAD_RADIUS = 0.12
MARGIN = 0.05
LEGEND_ROWS = 4  # legend entries per column


def agent_colors(agents: Sequence[str]) -> dict[str, str]:
    """Return each agent's colour, in palette order.

    Raises ``ValueError`` past eight agents rather than reusing or inventing colours
    that could not be told apart.
    """
    if len(agents) > MAX_AGENTS:
        raise ValueError(f"at most {MAX_AGENTS} agents can be drawn, got {len(agents)}")
    return dict(zip(agents, AGENT_COLORS, strict=False))


def agent_offsets(agents: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Return a fixed ``(dx, dy)`` drawing offset per agent, zero for a single agent."""
    if len(agents) == 1:
        return {agents[0]: (0.0, 0.0)}
    return {
        agent: (
            SPREAD_RADIUS * math.cos(2 * math.pi * index / len(agents)),
            SPREAD_RADIUS * math.sin(2 * math.pi * index / len(agents)),
        )
        for index, agent in enumerate(agents)
    }


def frame_title(trajectory: Trajectory, index: int) -> str:
    """Return the two-line caption of frame ``index``: progress, then outcome so far."""
    frame = trajectory.frames[index]
    label = ALGORITHM_LABELS.get(trajectory.algorithm, trajectory.algorithm)
    heading = f"Episode {trajectory.episode} · Step {frame.step}/{trajectory.max_cycles}"
    status = (
        f"Reward {frame.reward:.2f} · Goals {frame.goals_reached}/{len(trajectory.agents)}"
        f" · {frame.status.capitalize()}"
    )
    return f"{label + ' · ' if label else ''}{heading}\n{status}"


def draw_frame(axes: Axes, trajectory: Trajectory, index: int) -> None:
    """Draw frame ``index`` of ``trajectory`` on ``axes``, replacing what was there.

    Shows the grid, each agent's goal and position, the path each agent has taken so
    far, a caption with episode, step, cumulative reward and goal status, and a
    legend with each agent's own status and reward.
    """
    frame = trajectory.frames[index]
    agents = trajectory.agents
    colors = agent_colors(agents)
    offsets = agent_offsets(agents)
    size = trajectory.grid_size

    axes.clear()
    axes.set_facecolor(SURFACE)
    lines = [line - 0.5 for line in range(1, size)]
    axes.hlines(lines, -0.5, size - 0.5, color=GRIDLINE, linewidth=0.8, zorder=0)
    axes.vlines(lines, -0.5, size - 0.5, color=GRIDLINE, linewidth=0.8, zorder=0)
    axes.add_patch(Rectangle((-0.5, -0.5), size, size, fill=False, edgecolor=BORDER, linewidth=1))

    for number, agent in enumerate(agents):
        color = colors[agent]
        goal_row, goal_column = frame.goals[agent]
        half = GOAL_SIZE / 2
        axes.add_patch(
            Rectangle(
                (goal_column - half, goal_row - half),
                GOAL_SIZE,
                GOAL_SIZE,
                facecolor=color,
                alpha=0.18,
                edgecolor="none",
                zorder=1,
                gid=f"goal:{agent}",
            )
        )
        axes.add_patch(
            Rectangle(
                (goal_column - half, goal_row - half),
                GOAL_SIZE,
                GOAL_SIZE,
                fill=False,
                edgecolor=color,
                linewidth=2,
                zorder=1,
            )
        )
        axes.text(
            goal_column + half - 0.06,
            goal_row - half + 0.06,
            str(number),
            color=INK,
            fontsize=7,
            ha="right",
            va="top",
            zorder=1,
        )

        dx, dy = offsets[agent]
        path = trajectory.path(agent, index)
        axes.plot(
            [column + dx for _, column in path],
            [row + dy for row, _ in path],
            color=color,
            linewidth=2,
            alpha=0.55,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
            gid=f"path:{agent}",
        )

        row, column = frame.positions[agent]
        axes.add_patch(
            Circle(
                (column + dx, row + dy),
                AGENT_RADIUS,
                facecolor=color,
                edgecolor=SURFACE,
                linewidth=2,
                zorder=3,
                gid=f"agent:{agent}",
            )
        )
        axes.text(
            column + dx,
            row + dy,
            str(number),
            color=INK if color in DARK_LABEL_COLORS else SURFACE,
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )

    # A small margin keeps the outer border from being clipped.
    axes.set_xlim(-0.5 - MARGIN, size - 0.5 + MARGIN)
    axes.set_ylim(size - 0.5 + MARGIN, -0.5 - MARGIN)  # row 0 at the top
    axes.set_aspect("equal")
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(frame_title(trajectory, index), loc="left", color=INK, fontsize=10)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=colors[agent],
            markeredgecolor=SURFACE,
        )
        for agent in agents
    ]
    labels = [
        f"{agent}: {'at goal' if frame.at_goal(agent) else 'en route'}, "
        f"reward {frame.rewards[agent]:.2f}"
        for agent in agents
    ]
    axes.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=1 if len(agents) <= LEGEND_ROWS else 2,
        frameon=False,
        fontsize=8,
        labelcolor=SECONDARY_INK,
        handletextpad=0.3,
    )
