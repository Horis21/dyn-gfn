"""Sub-trajectory balance loss of JSP-GFN (port of
``dag_gflownet/utils/gflownet.py::sub_trajectory_balance_loss`` and of the loss
assembly in ``dag_gflownet/gflownet.py::DAGGFlowNet.loss``)."""

import torch
import torch.nn.functional as F


def sub_trajectory_balance_loss(
    log_pF,
    log_pB,
    log_stop_t,
    log_stop_tp1,
    log_p_theta_t,
    log_p_theta_tp1,
    scores_t,
    scores_tp1,
    normalization: float = 1.0,
    delta: float = 1.0,
):
    r"""SubTB loss over the sub-trajectories ``(G, theta) <- G -> G' -> (G', theta')``
    of length 3, for a batch of ``n`` transitions ``G -> G'`` with ``S`` parameter
    samples per graph:

    .. math::
        \text{error} = \log\frac{R(G', \theta')\, P_B(G \mid G')\,
            P_F(s_f \mid G)\, P_F(\theta \mid G)}
            {R(G, \theta)\, P_F(G' \mid G)\, P_F(s_f \mid G')\, P_F(\theta' \mid G')}

    The mixed discrete / continuous terminal transition ``G -> (G, theta)`` has
    probability ``P_F(s_f | G)`` (stop action) times the density ``P_F(theta | G)``.

    Args:
        log_pF: ``[n]``, ``log P_F(G' | G)`` of the taken edge action.
        log_pB: ``[n]``, ``log P_B(G | G')``.
        log_stop_t, log_stop_tp1: ``[n]``, log-probability of the stop action at ``G`` /
            ``G'``.
        log_p_theta_t, log_p_theta_tp1: ``[n, S]``, the density term
            ``log P_F(theta | G)`` at the sampled parameters. As in the reference, the
            samples must be detached inside it, so that it only trains the
            distribution parameters.
        scores_t, scores_tp1: ``[n, S]``, ``log R(G, theta)``; detached here, as in the
            reference (``lax.stop_gradient(delta_scores)``).
        normalization: the error is divided by it before the Huber loss.
        delta: Huber threshold.

    Returns:
        ``(loss [n], error [n, S, S])`` with ``error[b, i, j]`` pairing sample ``i`` of
        ``G'`` with sample ``j`` of ``G`` (all ``S x S`` pairs, as in the reference).
    """
    delta_scores = (scores_tp1[:, :, None] - scores_t[:, None, :]).detach()
    log_psf_t = log_stop_t[:, None, None] + log_p_theta_t[:, None, :]
    log_psf_tp1 = log_stop_tp1[:, None, None] + log_p_theta_tp1[:, :, None]
    error = (
        delta_scores
        + log_pB[:, None, None]
        + log_psf_t
        - log_pF[:, None, None]
        - log_psf_tp1
    )
    normalized = error / normalization
    loss = F.huber_loss(
        normalized, torch.zeros_like(normalized), delta=delta, reduction="none"
    )
    return loss.mean((1, 2)), error
