"""Animate recorded episodes step by step, as a GIF or in an interactive window.

GIF and PNG export draw on a standalone Agg figure, so they run headless (in CI or
over SSH) without pyplot or a display. Only :func:`show` imports pyplot, and only
when called.
"""

from collections.abc import Sequence
from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from visualization.render import SURFACE, draw_frame
from visualization.trajectory import Trajectory

FIGURE_SIZE = (5.0, 6.2)
# Fixed axes position, so the grid does not jump between frames as captions change.
AXES_RECT = (0.06, 0.2, 0.88, 0.68)
DEFAULT_FPS = 4
DEFAULT_HOLD_FRAMES = 4


def frame_sequence(
    trajectories: Sequence[Trajectory], hold_frames: int = DEFAULT_HOLD_FRAMES
) -> list[tuple[int, int]]:
    """Return ``(trajectory index, frame index)`` for every animation frame, in order.

    The last frame of each episode is repeated ``hold_frames`` more times, so its
    outcome stays visible before the next episode starts.
    """
    if not trajectories:
        raise ValueError("trajectories must contain at least one episode")
    if hold_frames < 0:
        raise ValueError("hold_frames must be non-negative")
    sequence = []
    for number, trajectory in enumerate(trajectories):
        sequence += [(number, index) for index in range(len(trajectory.frames))]
        sequence += [(number, len(trajectory.frames) - 1)] * hold_frames
    return sequence


def _check_fps(fps: int) -> None:
    if fps < 1:
        raise ValueError("fps must be positive")


def create_figure() -> Figure:
    """Return a headless figure with one axes for drawing frames."""
    figure = Figure(figsize=FIGURE_SIZE, facecolor=SURFACE)
    FigureCanvasAgg(figure)
    figure.add_axes(AXES_RECT)
    return figure


def animate(
    trajectories: Sequence[Trajectory],
    figure: Figure,
    fps: int = DEFAULT_FPS,
    hold_frames: int = DEFAULT_HOLD_FRAMES,
) -> FuncAnimation:
    """Return an animation that plays ``trajectories`` one after another on ``figure``.

    ``figure`` must have one axes, as made by :func:`create_figure` or :func:`show`.
    Keep a reference to the result for as long as it should play.
    """
    _check_fps(fps)
    axes = figure.axes[0]
    sequence = frame_sequence(trajectories, hold_frames)

    def update(position: int) -> list:
        number, index = sequence[position]
        draw_frame(axes, trajectories[number], index)
        return []

    return FuncAnimation(
        figure,
        update,
        frames=len(sequence),
        interval=1000 / fps,
        repeat=True,
        cache_frame_data=False,
    )


def save_gif(
    trajectories: Sequence[Trajectory],
    path: str | Path,
    fps: int = DEFAULT_FPS,
    hold_frames: int = DEFAULT_HOLD_FRAMES,
    dpi: int = 100,
) -> Path:
    """Write the animation of ``trajectories`` to a GIF file and return its path.

    Frames are drawn and grabbed directly, rendering each frame once; going through
    :class:`FuncAnimation` would render each frame twice for the same image.
    """
    _check_fps(fps)
    sequence = frame_sequence(trajectories, hold_frames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = create_figure()
    writer = PillowWriter(fps=fps)
    with writer.saving(figure, path, dpi):
        for number, index in sequence:
            draw_frame(figure.axes[0], trajectories[number], index)
            writer.grab_frame()
    return path


def save_frame(trajectory: Trajectory, path: str | Path, index: int = -1, dpi: int = 100) -> Path:
    """Write one frame (the last by default) to an image file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = create_figure()
    draw_frame(figure.axes[0], trajectory, index % len(trajectory.frames))
    figure.savefig(path, dpi=dpi, facecolor=SURFACE)
    return path


def show(
    trajectories: Sequence[Trajectory],
    fps: int = DEFAULT_FPS,
    hold_frames: int = DEFAULT_HOLD_FRAMES,
) -> FuncAnimation:
    """Play ``trajectories`` in an interactive Matplotlib window and block until closed.

    Needs an interactive backend; with a headless backend such as Agg, pyplot only
    warns and returns at once.
    """
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=FIGURE_SIZE, facecolor=SURFACE)
    figure.add_axes(AXES_RECT)
    animation = animate(trajectories, figure, fps, hold_frames)
    plt.show()
    return animation
