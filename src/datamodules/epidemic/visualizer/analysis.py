"""Model-derived quantities that the plots colour by (transmission and infection risk)."""

import numpy as np
import torch

from ..prm import CONTACT, TwoTPRM


def active_contacts(contact: np.ndarray, Y_t: np.ndarray):
    """Directed contacts ``(src, tgt)`` that can transmit at slice ``t``: an infected
    ``src`` and a susceptible ``tgt`` joined by an edge of ``G_C`` (``Exists = 1``)."""
    contact, Y_t = np.asarray(contact), np.asarray(Y_t)
    src, tgt = np.nonzero(contact * Y_t[:, None] * (1 - Y_t)[None, :])
    return list(zip(src.tolist(), tgt.tolist()))


def transmission_probs(prm: TwoTPRM, X_t, Y_t, contact) -> np.ndarray:
    """``p[j, i]``: probability that infected ``j`` infects susceptible ``i`` in one step.

    ``p_ji = sigmoid(eta_i + infectivity_j)`` where ``eta_i`` is the susceptibility of
    ``i`` (bias + self edges from its own features) and ``infectivity_j`` the contact
    edges from the features of ``j``. Zero where ``Exists = 0``.
    """
    S_t = prm._state(X_t, Y_t)
    W, beta = prm._weights()
    K = prm.K
    eta = prm._eta(K, S_t, torch.zeros_like(S_t), W, beta)  # [N]  susceptibility of i
    infectivity = S_t[..., :K] @ W[CONTACT, K, :K]  # [N]  of j
    p = torch.sigmoid(eta[None, :] + infectivity[:, None])  # [j, i]
    mask = torch.as_tensor(np.asarray(contact), dtype=p.dtype) * S_t[:, K, None]
    mask = mask * (1 - S_t[None, :, K])
    return (p * mask).numpy()


def infection_risk(prm: TwoTPRM, X_t, Y_t, contact) -> np.ndarray:
    """``P(y_{i,t+1} = I | slice t)`` for every individual, ``[N]`` (1 if already infected).

    Under the current structure ``Inf`` has no intra-slice parents, so the next slice is
    not needed (a zero placeholder is passed).
    """
    S_t = prm._state(X_t, Y_t)
    lp1, _ = prm.attribute_log_probs(
        prm.K, S_t, torch.zeros_like(S_t), torch.as_tensor(np.asarray(contact))
    )
    return lp1.exp().numpy()


def first_infection_time(Y: np.ndarray) -> np.ndarray:
    """First slice at which each individual is infected, ``[..., N]`` (``T`` if never)."""
    Y = np.asarray(Y)
    T = Y.shape[-2]
    ever = Y.any(axis=-2)
    return np.where(ever, Y.argmax(axis=-2), T)
