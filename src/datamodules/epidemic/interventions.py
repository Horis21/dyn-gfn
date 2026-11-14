"""Interventions on the epidemic 2TPRM. Only ``test_policy="all"`` (everybody is tested
at every step) is implemented; everything else is an interface.

An action ``a_t`` is taken after ``(X_t, Y_t)`` is observed and before slice ``t+1``.
The only kind of action defined so far is *testing*: ``a_t`` is a bool mask ``[N]``
of the individuals tested at step ``t``, with at most ``B`` of them set.
"""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


def validate_test_action(action, N: int, B: int) -> np.ndarray:
    """Return ``action`` as a bool ``[N]`` mask, or raise if it is not a valid test
    action under the budget ``B``."""
    action = np.asarray(action)
    if action.shape != (N,):
        raise ValueError(f"A test action must have shape ({N},), got {action.shape}")
    if not np.isin(action, (0, 1)).all():
        raise ValueError("A test action must be a 0/1 mask")
    action = action.astype(bool)
    if action.sum() > B:
        raise ValueError(
            f"Test action selects {action.sum()} individuals, budget B={B}"
        )
    return action


def empty_actions(n_epidemics: int, T: int, N: int) -> np.ndarray:
    """Placeholder ``a_{0:T-2}``: ``[n_epidemics, T-1, N]`` bool, nobody is tested."""
    return np.zeros((n_epidemics, T - 1, N), dtype=bool)


class TestPolicy(ABC):
    """Chooses whom to test at step ``t`` given the data observed so far.

    Subclasses implement :meth:`select`; callers use ``policy(history, t, rng)``,
    which enforces the budget.
    """

    __test__ = False  # not a pytest class

    def __init__(self, B: int):
        if B < 0:
            raise ValueError("The budget B must be >= 0")
        self.B = int(B)

    @abstractmethod
    def select(self, history: dict, t: int, rng: np.random.Generator) -> np.ndarray:
        """Return a 0/1 mask ``[N]`` with at most ``B`` ones.

        ``history`` is ``D_t`` as returned by ``EpidemicDataModule.history``.
        """

    def __call__(self, history: dict, t: int, rng: np.random.Generator) -> np.ndarray:
        N = history["G_C"].shape[-1]
        return validate_test_action(self.select(history, t, rng), N, self.B)


class RandomTestPolicy(TestPolicy):
    """Test ``B`` individuals uniformly at random. Not implemented yet."""

    def select(self, history, t, rng):
        raise NotImplementedError("test_policy='random' is not implemented yet")


class AllTestPolicy(TestPolicy):
    """Test everybody at every step (the fully observed case); ignores the budget."""

    def __init__(self, B: int = 0):
        super().__init__(max(int(B), 0))

    def select(self, history, t, rng):
        return np.ones(history["G_C"].shape[-1], dtype=bool)

    def __call__(self, history, t, rng):
        return self.select(history, t, rng)


TEST_POLICIES = {"all": AllTestPolicy, "random": RandomTestPolicy}


def make_test_policy(test_policy: Optional[str], B: int) -> Optional[TestPolicy]:
    """``None`` / ``"none"`` -> no testing (``None``); otherwise a :class:`TestPolicy`."""
    if test_policy is None or test_policy == "none":
        return None
    if test_policy not in TEST_POLICIES:
        raise ValueError(f"Unknown test_policy: {test_policy}")
    return TEST_POLICIES[test_policy](B)


def apply_action(prm, X_t, Y_t, action, contact):
    """Effect of ``a_t`` on the state / observations before slice ``t+1`` is sampled."""
    raise NotImplementedError("Interventions are not implemented yet")
