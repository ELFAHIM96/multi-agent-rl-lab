import random

import numpy as np
import pytest
import torch

from utils.device import select_device
from utils.seeding import seed_everything


@pytest.fixture
def available(monkeypatch):
    """Pretend that the given accelerators, and only those, are available."""

    def make_available(*device_types: str) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: "cuda" in device_types)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: "mps" in device_types)

    return make_available


@pytest.mark.parametrize(
    ("device_types", "expected"),
    [(("cuda", "mps"), "cuda"), (("mps",), "mps"), ((), "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(available, device_types, expected):
    available(*device_types)

    assert select_device("auto") == torch.device(expected)


def test_auto_is_the_default(available):
    available()

    assert select_device() == torch.device("cpu")


def test_explicit_device_is_returned_when_available(available):
    available("cuda", "mps")

    assert select_device("cpu") == torch.device("cpu")
    assert select_device("cuda:1") == torch.device("cuda", 1)
    assert select_device("mps") == torch.device("mps")


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
def test_unavailable_accelerator_raises_instead_of_falling_back(available, device):
    available()

    with pytest.raises(ValueError, match="not available"):
        select_device(device)


def test_selected_device_works_on_this_machine():
    assert torch.zeros(1, device=select_device()).device.type in {"cpu", "cuda", "mps"}


def test_seed_everything_makes_global_generators_repeatable():
    def draw() -> tuple[float, float, torch.Tensor]:
        return random.random(), np.random.random(), torch.rand(3)

    seed_everything(3)
    first = draw()
    seed_everything(3)
    second = draw()

    assert first[:2] == second[:2]
    assert torch.equal(first[2], second[2])
