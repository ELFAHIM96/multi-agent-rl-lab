"""Schedules for hyperparameters that change during training."""


def linear_schedule(start: float, end: float, duration: int, step: int) -> float:
    """Interpolate linearly from ``start`` at step 0 to ``end`` at ``duration`` steps.

    The value stays at ``end`` from ``duration`` onwards; a ``duration`` of 0 means
    ``end`` from the first step.
    """
    if step >= duration:
        return end
    progress = step / duration
    return start + progress * (end - start)
