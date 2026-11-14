"""Exact posteriors over template structures of the epidemic 2TPRM for tiny ``K``
(all structures enumerated); a test oracle and an evaluation utility.

With fully observed data the likelihood and the prior ``P(theta | G)`` factorise over
child attributes, so for every child ``B`` and every parent set ``pa`` (its rows of the
three edge sets) one low-dimensional integral is enough:

    Z_B(pa) = int P(D_B | pa, theta_B) P(theta_B | pa) d theta_B,
    P(G | D) ∝ P(G) * prod_B Z_B(pa_B(G)).

``Z_B`` is computed by adaptive Gauss-Hermite quadrature: a tensor Gauss-Hermite grid
centred at the mode of the integrand and scaled by its Laplace covariance. Importance
sampling with the Laplace proposal is provided as an independent check.

Two posteriors are returned: the *marginal* one above and the *profile* one,
``P_profile(G) ∝ P(G) * prod_B max_theta P(D_B | .) P(theta_B | .)``, which is what a
sampler with a deterministic ``theta = h(G)`` (the hypernetwork) can match at best.
"""

import copy
import math
from typing import Dict, Optional

import numpy as np
import torch

from .epidemic_likelihood import EpidemicLikelihood, TransitionData

DTYPE = torch.float64


# ------------------------------------------------------------------ distributions
def state_codes(states: torch.Tensor) -> torch.Tensor:
    """Integer code of each structure ``[n, 3, K+1, K+1]`` (bits of its entries)."""
    bits = (states.reshape(states.shape[0], -1) > 0.5).long()
    return (bits << torch.arange(bits.shape[1], device=bits.device)).sum(1)


def empirical_distribution(samples: torch.Tensor, all_states: torch.Tensor):
    """Frequencies ``[S]`` of ``samples`` over the enumerated ``all_states``. Samples
    that are not in ``all_states`` (invalid structures) get no mass, so the result then
    sums to less than 1."""
    codes, sample_codes = state_codes(all_states), state_codes(samples)
    match = sample_codes[:, None] == codes[None, :]
    return match.double().sum(0) / max(len(samples), 1)


def total_variation(p: torch.Tensor, q: torch.Tensor) -> float:
    return 0.5 * float((p.double() - q.double()).abs().sum())


@torch.no_grad()
def reward_distribution(energy_model, all_states: torch.Tensor, batch) -> torch.Tensor:
    """``R(G, h(G)) / sum_G R`` ``[S]``: the exact target of a GFN trained on
    ``energy_model`` (with its current hypernetwork)."""
    return torch.softmax(-energy_model(all_states, batch).double(), dim=0)


# -------------------------------------------------------------------- integration
class ChildIntegrand:
    """``phi -> log P(D_B | pa, theta_B) / tau^2 + log P(theta_B | pa)`` for one child
    ``B`` and one parent pattern ``pa`` (``[3, K+1]`` bool). ``phi`` is ``[m, d]``: the
    weights of the present parameterised edges (row-major over ``pa``), then the bias.
    """

    def __init__(self, lik: EpidemicLikelihood, data: TransitionData, child, pattern):
        self.lik, self.data, self.child = lik, data, child
        A = lik.structure.A
        self.pattern = pattern.bool()
        self.slots = torch.nonzero(self.pattern & (lik.allowed[:, child] > 0))
        self.dim = len(self.slots) + 1
        self.state = torch.zeros(1, 3, A, A, dtype=DTYPE)
        self.state[0, :, child] = self.pattern.to(DTYPE)
        mean = [lik.theta_mean[e, child, a] for e, a in self.slots]
        self.prior_mean = torch.stack(mean + [lik.beta_mean[child]]).to(DTYPE)

    def __call__(self, phi: torch.Tensor) -> torch.Tensor:
        m, A = phi.shape[0], self.lik.structure.A
        theta = phi.new_zeros(m, 3, A, A)
        theta[:, self.slots[:, 0], self.child, self.slots[:, 1]] = phi[:, :-1]
        bias = phi.new_zeros(m, A)
        bias[:, self.child] = phi[:, -1]
        states = self.state.expand(m, -1, -1, -1)
        ll = self.lik.child_log_likelihood_from(states, theta, bias, self.data)
        prior = self.lik.child_log_prior_theta_from(states, theta, bias)
        return ll[:, self.child] / self.lik.temperature**2 + prior[:, self.child]

    def batched(self, phi: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([self(p) for p in phi.split(chunk)])


def find_mode(f: ChildIntegrand, max_iter: int = 200, tol: float = 1e-10):
    """Damped Newton maximisation. Returns ``(mode [d], H [d, d])`` with ``H`` the
    (positive definite) Hessian of ``-f`` at the mode."""

    def neg(p):
        return -f(p[None])[0]

    def curvature(p):
        H = torch.autograd.functional.hessian(neg, p)
        evals, evecs = torch.linalg.eigh(0.5 * (H + H.T))
        return (evecs * evals.abs().clamp(min=1e-8)) @ evecs.T

    phi = f.prior_mean.clone()
    for _ in range(max_iter):
        phi.requires_grad_(True)
        value = neg(phi)
        (grad,) = torch.autograd.grad(value, phi)
        phi = phi.detach()
        step = torch.linalg.solve(curvature(phi), grad)
        scale = 1.0
        while scale > 1e-8 and not neg(phi - scale * step) < value:
            scale *= 0.5
        if scale <= 1e-8 or (scale * step).abs().max() < tol:
            break
        phi = phi - scale * step
    return phi.detach(), curvature(phi.detach())


def log_integral_gauss_hermite(
    f: ChildIntegrand, n_nodes: int = 9, laplace_only: bool = False
) -> Dict[str, float]:
    """``log int exp(f)`` by adaptive Gauss-Hermite quadrature (``n_nodes ** d`` points).

    Returns ``{"log_integral", "log_max", "log_laplace"}``: the quadrature value,
    ``max f`` (profile) and the plain Laplace approximation. With ``laplace_only`` the
    grid is skipped and ``log_integral`` is the Laplace value (for ``d`` too large).
    """
    mode, H = find_mode(f)
    d = f.dim
    L = torch.linalg.cholesky(torch.linalg.inv(H))  # covariance = L L^T
    if laplace_only:
        log_max = f.batched(mode[None])[0]
        log_laplace = (
            log_max
            + 0.5 * d * math.log(2 * math.pi)
            + torch.log(torch.diagonal(L)).sum()
        )
        return {
            "log_integral": float(log_laplace),
            "log_max": float(log_max),
            "log_laplace": float(log_laplace),
        }
    z, w = np.polynomial.hermite.hermgauss(n_nodes)
    z, w = torch.as_tensor(z, dtype=DTYPE), torch.as_tensor(w, dtype=DTYPE)
    grid = torch.cartesian_prod(*([z] * d)).reshape(-1, d)
    log_w = torch.cartesian_prod(*([w.log()] * d)).reshape(-1, d).sum(1)
    values = f.batched(mode + math.sqrt(2.0) * grid @ L.T)
    log_det_L = torch.log(torch.diagonal(L)).sum()
    log_integral = (
        0.5 * d * math.log(2.0)
        + log_det_L
        + torch.logsumexp(log_w + (grid**2).sum(1) + values, 0)
    )
    log_max = f.batched(mode[None])[0]
    log_laplace = log_max + 0.5 * d * math.log(2 * math.pi) + log_det_L
    return {
        "log_integral": float(log_integral),
        "log_max": float(log_max),
        "log_laplace": float(log_laplace),
    }


def log_integral_importance(
    f: ChildIntegrand, n_samples: int = 20000, scale: float = 1.5, seed: int = 0
):
    """``log int exp(f)`` by importance sampling from ``N(mode, scale^2 H^-1)``.
    Returns ``(estimate, standard error of the log estimate)``."""
    mode, H = find_mode(f)
    L = scale * torch.linalg.cholesky(torch.linalg.inv(H))
    generator = torch.Generator().manual_seed(seed)
    eps = torch.randn(n_samples, f.dim, dtype=DTYPE, generator=generator)
    log_q = (
        -0.5 * (eps**2).sum(1)
        - 0.5 * f.dim * math.log(2 * math.pi)
        - torch.log(torch.diagonal(L)).sum()
    )
    log_weights = f.batched(mode + eps @ L.T) - log_q
    shift = log_weights.max()
    weights = (log_weights - shift).exp()
    estimate = shift + weights.mean().log()
    return float(estimate), float(weights.std() / weights.mean() / math.sqrt(n_samples))


# ---------------------------------------------------------------- exact posteriors
def exact_posterior(
    likelihood: EpidemicLikelihood,
    batch,
    all_states: Optional[torch.Tensor] = None,
    n_nodes: int = 9,
    method: str = "gauss_hermite",
) -> Dict[str, torch.Tensor]:
    """Exact posteriors over all template structures given the transitions in ``batch``
    (pass the whole dataset as one batch; it is used unscaled). ``all_states`` may also
    be any subset of structures, in which case the two posteriors are normalised over
    that subset only.

    ``method``: ``"gauss_hermite"`` (``n_nodes ** d`` points per integral, ``d <= 5`` for
    ``K = 1``; the cost explodes for larger ``K``) or ``"laplace"`` (approximate, any
    ``K``).

    Returns a dict of CPU float64 tensors over the ``S`` enumerated structures:
        ``states`` ``[S, 3, K+1, K+1]``;
        ``log_prior`` ``[S]``: ``log P(G)`` (unnormalised);
        ``log_evidence`` ``[S]``: ``log P(D | G)``, ``theta`` integrated;
        ``log_profile`` ``[S]``: ``max_theta log P(D, theta | G)``;
        ``marginal`` ``[S]``: ``P(G | D)``;
        ``profile`` ``[S]``: the profile posterior ``∝ P(G) max_theta P(D, theta | G)``.
    """
    lik = copy.deepcopy(likelihood).double().cpu()
    lik.n_transitions = None
    data = TransitionData([torch.as_tensor(v).cpu() for v in batch[:5]], dtype=DTYPE)
    if method not in ("gauss_hermite", "laplace"):
        raise ValueError(f"Unknown method: {method}")
    structure = lik.structure
    if all_states is None:
        all_states = structure.enumerate_states()
    all_states = all_states.cpu().double()
    S, A = all_states.shape[0], structure.A

    log_evidence = torch.zeros(S, dtype=DTYPE)
    log_profile = torch.zeros(S, dtype=DTYPE)
    for child in range(A):
        rows = all_states[:, :, child, :].reshape(S, -1)
        patterns, inverse = torch.unique(rows, dim=0, return_inverse=True)
        results = [
            log_integral_gauss_hermite(
                ChildIntegrand(lik, data, child, p.reshape(3, A)),
                n_nodes,
                laplace_only=method == "laplace",
            )
            for p in patterns
        ]
        log_evidence += torch.tensor([r["log_integral"] for r in results])[inverse]
        log_profile += torch.tensor([r["log_max"] for r in results])[inverse]

    log_prior = lik.log_prior_graph(all_states)
    return {
        "states": all_states,
        "log_prior": log_prior,
        "log_evidence": log_evidence,
        "log_profile": log_profile,
        "marginal": torch.softmax(log_prior + log_evidence, 0),
        "profile": torch.softmax(log_prior + log_profile, 0),
    }
