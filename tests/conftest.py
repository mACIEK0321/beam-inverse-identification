import numpy as np
import pytest

from beam_project.schemas import BeamCase, BeamGeometry, Material

ALU = Material("aluminium_ref", 70e9, 250e6)
STEEL = Material("steel_ref", 210e9, 355e6)


def random_case(rng: np.random.Generator, extreme: bool = False, K: int | None = None) -> BeamCase:
    """Unfiltered random case from the plan-2.2 domain (test helper, NOT the dataset generator).

    ``extreme=True`` draws every geometry parameter from the end points of its range, which
    gives the strongest taper (h ratio ~3) and the most / least slender beams.
    """
    if extreme:
        L = rng.choice([0.4, 1.0])
        b = rng.choice([0.025, 0.060])
        h = rng.choice([0.018, 0.055], size=3)
    else:
        L = rng.uniform(0.4, 1.0)
        b = rng.uniform(0.025, 0.060)
        h = rng.uniform(0.018, 0.055, size=3)
    g = BeamGeometry(L, b, *h)
    m = ALU if rng.random() < 0.5 else STEEL
    K = int(rng.integers(1, 4)) if K is None else K
    while True:  # rejection sampling of positions with the minimum spacing 0.12
        xi = np.sort(rng.uniform(0.15, 0.95, size=K))
        if K == 1 or np.min(np.diff(xi)) >= 0.12:
            break
    F = rng.uniform(10, 250, size=K)
    return BeamCase.from_xi(g, m, F, xi)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
