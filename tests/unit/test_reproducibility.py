import random

import numpy as np

from smartrec_ai.reproducibility import seed_everything


def test_seed_everything_is_deterministic_without_torch_dependency() -> None:
    seed_everything(123)
    first = (random.random(), np.random.random())
    seed_everything(123)
    second = (random.random(), np.random.random())

    assert first == second
