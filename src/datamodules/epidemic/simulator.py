"""Vectorised forward simulation of a :class:`TwoTPRM` on a contact graph."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .interventions import AllTestPolicy, TestPolicy, apply_action, empty_actions
from .prm import TwoTPRM


def observe_infection(
    Y: np.ndarray, observation: str = "full"
) -> Tuple[np.ndarray, np.ndarray]:
    """Observation model of the infection state: ``(Y_obs, observed_mask)``.

    Only ``"full"`` exists (noise-free, everybody observed). Noisy or partial
    observation (e.g. only tested individuals) is a future extension and plugs in
    here; features are always observed exactly and have no observation model.
    """
    if observation != "full":
        raise NotImplementedError(f"Infection observation model: {observation}")
    return Y.copy(), np.ones(Y.shape, dtype=bool)


def simulate(
    prm: TwoTPRM,
    contact: np.ndarray,
    T: int,
    n_epidemics: int,
    seed=None,
    test_policy: Optional[TestPolicy] = None,
    X0: Optional[np.ndarray] = None,
    Y0: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Simulate ``n_epidemics`` independent epidemics of ``T`` slices each.

    Args:
        contact: ``[N, N]`` (shared by all epidemics) or ``[n_epidemics, N, N]``.
        T: number of slices ``t = 0..T-1`` (``T - 1`` transitions).
        seed: int, ``None`` or ``np.random.SeedSequence``.
        test_policy: ``None`` (nobody is tested) or :class:`AllTestPolicy` (everybody
            is tested at every step); other policies are not implemented. Testing
            does not change the dynamics.
        X0, Y0: optional initial slice, ``[N, K]`` / ``[N]`` (shared) or
            ``[n_epidemics, N, K]`` / ``[n_epidemics, N]``. Whatever is not given is
            sampled from ``prm.p0`` (the draws do not depend on what is given).

    Returns:
        ``X`` ``[n_epidemics, T, N, K]`` int8, ``Y`` ``[n_epidemics, T, N]`` int8,
        ``actions`` ``[n_epidemics, T-1, N]`` bool (who is tested at each step).
    """
    if T < 2:
        raise ValueError("Need T >= 2 to form at least one transition")
    contact = np.asarray(contact)
    N, K = contact.shape[-1], prm.K
    if contact.ndim == 3 and contact.shape[0] != n_epidemics:
        raise ValueError("Need one contact graph or one per epidemic")
    if not isinstance(seed, np.random.SeedSequence):
        seed = np.random.SeedSequence(seed)
    init_seed, step_seed = seed.spawn(2)
    generator = torch.Generator().manual_seed(int(step_seed.generate_state(1)[0]))

    X = np.empty((n_epidemics, T, N, K), dtype=np.int8)
    Y = np.empty((n_epidemics, T, N), dtype=np.int8)
    X[:, 0], Y[:, 0] = prm.p0.sample(
        n_epidemics, N, K, np.random.default_rng(init_seed)
    )
    if X0 is not None:
        X[:, 0] = np.broadcast_to(np.asarray(X0, dtype=np.int8), (n_epidemics, N, K))
    if Y0 is not None:
        Y[:, 0] = np.broadcast_to(np.asarray(Y0, dtype=np.int8), (n_epidemics, N))
    C = torch.from_numpy(contact)
    test_all = isinstance(test_policy, AllTestPolicy)
    for t in range(T - 1):
        if test_policy is not None and not test_all:
            apply_action(prm, X[:, t], Y[:, t], None, contact)  # NotImplementedError
        X_next, Y_next = prm.sample_transition(X[:, t], Y[:, t], C, generator)
        X[:, t + 1], Y[:, t + 1] = X_next.numpy(), Y_next.numpy()
    actions = empty_actions(n_epidemics, T, N)
    actions[:] = test_all
    return {"X": X, "Y": Y, "actions": actions}


# TODO: method to simulate a single transition

