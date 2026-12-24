"""Native calls in a forked process, such as a worker of a data loader.

The threads of the parent's pools do not exist there, and waiting for them never
ends.
"""

import os
import signal
import time

import numpy as np
import pandas as pd
import pytest

from synforecast import DBA, GroupPrior
from synforecast._dtw import nearest_dtw_neighbors
from synforecast._features import compute_feature_matrix
from synforecast.generators import MARGenerator, RandomWalkGenerator

pytestmark = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork"),
    pytest.mark.filterwarnings("ignore:This process:DeprecationWarning"),
]

N = 60
SERIES = list(np.random.default_rng(0).normal(size=(6, N)).cumsum(axis=1))
FRAME = pd.DataFrame(
    {
        "unique_id": np.repeat(np.arange(6), N),
        "ds": np.tile(np.arange(N), 6),
        "y": np.concatenate(SERIES),
    }
)


def _generate(n_jobs: int) -> np.ndarray:
    walk = RandomWalkGenerator(min_length=N, max_length=N, freq=1, seed=0)
    return walk.generate(3, n_jobs=n_jobs)["y"].to_numpy()


def _sample(n_jobs: int) -> np.ndarray:
    groups = GroupPrior(length=(N, N)).sample(3, seed=0, n_jobs=n_jobs)
    return np.concatenate([group.values.ravel() for group in groups])


def _tune(n_jobs: int) -> np.ndarray:
    tuned = MARGenerator.tune_to_features(
        {"acf1": 0.5},
        N,
        N,
        1,
        n_generations=1,
        population_size=4,
        seed=0,
        n_jobs=n_jobs,
    )
    return tuned.generate(1, n_jobs=n_jobs)["y"].to_numpy()


CALLS = {
    "generate": _generate,
    "groups": _sample,
    "features": lambda n_jobs: compute_feature_matrix(
        np.concatenate(SERIES), N * np.arange(7), 7, n_workers=max(n_jobs, 0)
    ),
    "mar": _tune,
    # These have no setting for their threads
    "dtw": lambda _: np.array(nearest_dtw_neighbors(SERIES, 0.2, 2)),
    "dba": lambda _: DBA(seed=0).apply(FRAME)["y"].to_numpy(),
    "dba/one": lambda _: DBA(seed=0, n_augment=1).apply(FRAME)["y"].to_numpy(),
}


def _runs_in_a_fork(call, expected: np.ndarray, seconds: float = 30.0) -> None:
    child = os.fork()
    if child == 0:
        same = False
        try:
            # The second call finds the pool that the first one has made
            same = all(np.array_equal(call(), expected) for _ in range(2))
        finally:
            os._exit(0 if same else 1)
    deadline = time.monotonic() + seconds
    done, status = os.waitpid(child, os.WNOHANG)
    while not done and time.monotonic() < deadline:
        time.sleep(0.01)
        done, status = os.waitpid(child, os.WNOHANG)
    if not done:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        pytest.fail("the forked process hangs")
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.parametrize("n_jobs", [1, 2, -1])
@pytest.mark.parametrize("name", CALLS)
def test_native_calls_run_in_a_forked_process(name, n_jobs) -> None:
    def call() -> np.ndarray:
        return CALLS[name](n_jobs)

    expected = call()
    _runs_in_a_fork(call, expected)
    # The parent keeps its threads
    np.testing.assert_array_equal(call(), expected)


def test_a_fork_can_change_the_number_of_threads() -> None:
    expected = _sample(2)

    def call() -> np.ndarray:
        return [_sample(n_jobs) for n_jobs in (3, -1, 2)][-1]

    _runs_in_a_fork(call, expected)
