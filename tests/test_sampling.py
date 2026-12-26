"""lhs vs the scipy call it reproduces.

The regression baselines depend on these drawing exactly as the code they replaced.
"""

import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import qmc

from hybrid_bo import Var, lhs_points
from hybrid_bo.utils import lhs

LOWER = np.array([-2.0, 0.0, 10.0])
UPPER = np.array([2.0, 1.0, 10.5])


# `parametrize` runs the test once per entry of the list, each as its own test case
@pytest.mark.parametrize(("n", "d", "seed"), [(7, 3, 0), (1, 1, 1), (20, 2, 2)])
def test_lhs_matches_scipy(n, d, seed):
    """lhs is scipy's Latin hypercube from the same seed, stretched to the bounds, for
    several numbers of points and dimensions."""
    lower, upper = LOWER[:d], UPPER[:d]
    points = lhs(lower, upper, n, np.random.default_rng(seed))

    samples = qmc.LatinHypercube(d, rng=np.random.default_rng(seed)).random(n)
    np.testing.assert_array_equal(points, lower + (upper - lower) * samples)


def test_shape_and_bounds():
    """lhs returns one row per point, inside the bounds."""
    points = lhs(LOWER, UPPER, 50, np.random.default_rng(1))

    assert points.shape == (50, 3)
    assert (points >= LOWER).all()
    assert (points <= UPPER).all()


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_lhs_rejects_non_finite_bounds(bound, value):
    """A non-finite bound raises before drawing from the generator."""
    lower, upper = LOWER.copy(), UPPER.copy()
    (lower if bound == "lower" else upper)[1] = value
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match="finite"):
        lhs(lower, upper, 7, rng)

    np.testing.assert_array_equal(
        lhs(LOWER, UPPER, 7, rng), lhs(LOWER, UPPER, 7, np.random.default_rng(0))
    )


def test_lhs_points_rejects_non_finite_start():
    """Explicit non-finite variable start bounds also raise."""
    with pytest.raises(ValueError, match="finite"):
        lhs_points([Var("x", start=(0.0, np.inf))], 2, np.random.default_rng(0))


def test_lhs_spawns_instead_of_consuming_the_stream():
    """lhs takes the generator's next spawned child and leaves its stream untouched,
    the scipy behavior the draw order relies on."""
    rng = np.random.default_rng(0)
    lhs(np.zeros(1), np.ones(1), 3, rng)
    second = lhs(np.zeros(1), np.ones(1), 3, rng)

    # Each call takes the next SeedSequence child, sharing the counter with spawn
    after_one_spawn = np.random.default_rng(0)
    after_one_spawn.spawn(1)
    np.testing.assert_array_equal(
        second, lhs(np.zeros(1), np.ones(1), 3, after_one_spawn)
    )

    # ... and leaves the stream untouched
    assert rng.random() == np.random.default_rng(0).random()


def test_the_library_does_not_import_scipy():
    """scipy is only a dev dependency. Checked in a new process, as this one has it."""
    code = "import sys; import hybrid_bo; print('scipy' in sys.modules)"

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    # It didn't
    assert result.stdout.strip() == "False"
