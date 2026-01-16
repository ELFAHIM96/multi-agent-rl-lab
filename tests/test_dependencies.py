def test_dependencies():
    import gymnasium
    import pettingzoo
    import torch

    assert gymnasium.__version__
    assert pettingzoo.__version__
    assert torch.__version__
