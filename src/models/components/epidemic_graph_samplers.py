"""Graph posteriors of Dyn-DiBS and Dyn-BCD for the epidemic 2TPRM.

Both wrap the latent-embedding graph layers of the existing baselines
(:mod:`.graph_samplers`: edge probability ``sigmoid(alpha_t * w v^T)``), one latent
matrix per edge set of a state ``[n, 3, K+1, K+1]`` (see :mod:`.epidemic_likelihood`),
and apply the shared masks of :class:`EpidemicStructure` by hard masking: fixed edges
(the contact ``Inf -> Inf`` gate) are always 1 and forbidden edges (intra self-loops,
self ``Inf -> Inf``, contact ``Inf -> feature``) always 0.

Acyclicity concerns the intra-slice edge set only: DiBS penalises it, BCD constrains it
with an ordering. The self and contact edge sets are unconstrained.
"""

import math

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .epidemic_likelihood import INTRA, EpidemicStructure
from .graph_samplers import GraphLayerSVGD, GraphLayerVI


def acyclicity(G: torch.Tensor) -> torch.Tensor:
    """DiBS / NOTEARS-style penalty ``tr((I + G / A)^A) - A`` of ``[..., A, A]``
    (weighted) adjacencies; zero iff the graph is acyclic."""
    A = G.shape[-1]
    eye = torch.eye(A, dtype=G.dtype, device=G.device)
    power = torch.linalg.matrix_power(eye + G / A, A)
    return power.diagonal(dim1=-2, dim2=-1).sum(-1) - A


def is_cyclic(hard: torch.Tensor) -> torch.Tensor:
    """``[..., A, A]`` 0/1 adjacencies -> bool ``[...]``."""
    return acyclicity(hard.double()) > 1e-8


def repair_cycles(hard: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Make ``[m, A, A]`` 0/1 ``[child, parent]`` adjacencies acyclic: while a graph has
    a cycle, delete the edge of that cycle with the lowest probability."""
    hard = hard.clone()
    for g in torch.nonzero(is_cyclic(hard)).flatten().tolist():
        adj = hard[g].cpu().numpy().copy()
        prob = probs[g].detach().cpu().numpy()
        graph = nx.from_numpy_array(adj.T, create_using=nx.DiGraph)  # parent -> child
        while True:
            try:
                cycle = nx.find_cycle(graph)
            except nx.NetworkXNoCycle:
                break
            parent, child = min(cycle, key=lambda e: prob[e[1], e[0]])[:2]
            graph.remove_edge(parent, child)
            adj[child, parent] = 0
        hard[g] = torch.as_tensor(adj).to(hard)
    return hard


def gumbel_sinkhorn(logits, tau: float, n_iters: int, noise: bool = True):
    """Gumbel-Sinkhorn relaxation of a permutation: ``[..., A, A]`` logits -> doubly
    stochastic matrices (rows: nodes, columns: positions)."""
    if noise:
        u = torch.rand_like(logits).clamp(1e-10, 1 - 1e-10)
        logits = logits - torch.log(-torch.log(u))
    log_alpha = logits / tau
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
    return log_alpha.exp()


def hungarian(soft: torch.Tensor) -> torch.Tensor:
    """Closest hard permutation matrices to ``[..., A, A]`` soft ones."""
    flat = soft.detach().cpu().numpy().reshape(-1, *soft.shape[-2:])
    hard = np.zeros_like(flat)
    for i, cost in enumerate(flat):
        rows, cols = linear_sum_assignment(-cost)
        hard[i, rows, cols] = 1
    return torch.as_tensor(hard).reshape(soft.shape).to(soft)


def ordering_mask(perm: torch.Tensor) -> torch.Tensor:
    """``P L P^T`` with ``L`` strictly lower triangular: entry ``[child, parent]`` is 1
    iff the parent's position precedes the child's (``perm[node, position]``)."""
    A = perm.shape[-1]
    lower = torch.tril(torch.ones(A, A, dtype=perm.dtype, device=perm.device), -1)
    return perm @ lower @ perm.transpose(-2, -1)


class EpidemicGraphPosterior(nn.Module):
    """Common part: the hard masks and the annealed sigmoid
    ``alpha_t = alpha * sqrt(t)``."""

    def __init__(self, structure: EpidemicStructure, alpha: float):
        super().__init__()
        self.K, self.A = structure.K, structure.A
        self.alpha = alpha
        self.register_buffer("fixed", structure.fixed.float())
        self.register_buffer("allowed", structure.allowed.float())
        self.register_buffer("t", torch.ones(()))

    @property
    def alpha_t(self) -> float:
        return self.alpha * math.sqrt(float(self.t))

    def advance(self):
        self.t += 1

    def edge_probs(self, Z, order_mask=None):
        """Edge probabilities ``[n, 3, K+1, K+1]`` of the free edges; exactly 0 on fixed
        and forbidden entries. ``order_mask`` ``[n, K+1, K+1]`` multiplies the
        intra-slice edge set."""
        probs = torch.sigmoid(self.alpha_t * Z) * self.allowed
        if order_mask is not None:
            keep = torch.ones_like(probs)
            keep[:, INTRA] = order_mask
            probs = probs * keep
        return probs

    def hard_states(self, probs):
        """One Bernoulli graph per row of ``probs``, plus the fixed edges."""
        return self.fixed + torch.bernoulli(probs)


class DibsGraphParticles(EpidemicGraphPosterior):
    """Dyn-DiBS: ``n_particles`` latent graphs ``Z = w v^T`` (``GraphLayerSVGD``)."""

    def __init__(self, structure, n_particles, k_hidden, alpha, w_init_std):
        super().__init__(structure, alpha)
        self.n_particles = n_particles
        self.latent = GraphLayerSVGD(
            n_particles * 3, self.A, k_hidden, alpha, w_init_std=w_init_std
        )

    def Z(self):
        Z = torch.matmul(self.latent.w, self.latent.v.transpose(-2, -1))
        return Z.reshape(self.n_particles, 3, self.A, self.A)

    def intra_penalty(self, probs):
        """Acyclicity penalty of the intra-slice edge set only, ``[n]``."""
        return acyclicity(probs[:, INTRA])

    @torch.no_grad()
    def sample_hard(self, n_samples: int):
        """Bernoulli graphs from uniformly chosen particles; a cyclic intra-slice edge
        set is repaired. Returns ``(states, particle index, repaired fraction)``."""
        idx = torch.randint(self.n_particles, (n_samples,), device=self.t.device)
        probs = self.edge_probs(self.Z()[idx])
        states = self.hard_states(probs)
        cyclic = is_cyclic(states[:, INTRA])
        states[:, INTRA] = repair_cycles(states[:, INTRA], probs[:, INTRA])
        return states, idx, cyclic.float().mean()


class BcdGraphPosterior(EpidemicGraphPosterior):
    """Dyn-BCD: Gaussian variational latents per edge set (``GraphLayerVI``) and, for
    the intra-slice edge set only, a Gumbel-Sinkhorn / Hungarian ordering ``P L P^T``
    that makes every sample acyclic by construction."""

    def __init__(
        self, structure, k_hidden, alpha, w_init_std, sinkhorn_tau, sinkhorn_iters
    ):
        super().__init__(structure, alpha)
        self.latents = nn.ModuleList(
            [GraphLayerVI(1, self.A, k_hidden, alpha) for _ in range(3)]
        )
        for layer in self.latents:  # zero means have zero gradient through w v^T
            nn.init.normal_(layer.w_mu, std=w_init_std)
            nn.init.normal_(layer.v_mu, std=w_init_std)
        self.perm_logits = nn.Parameter(torch.zeros(self.A, self.A))
        self.sinkhorn_tau, self.sinkhorn_iters = sinkhorn_tau, sinkhorn_iters

    def sample_Z(self, n_samples: int):
        Zs = []
        for layer in self.latents:
            w, v = layer.sample(n_samples)
            Zs.append(torch.matmul(w, v.transpose(-2, -1)))
        return torch.stack(Zs, dim=1)

    def sample_order_mask(self, n_samples: int):
        """Hard ordering masks ``[n, K+1, K+1]`` with straight-through gradients to the
        Sinkhorn relaxation."""
        logits = self.perm_logits.expand(n_samples, -1, -1)
        soft = gumbel_sinkhorn(logits, self.sinkhorn_tau, self.sinkhorn_iters)
        perm = hungarian(soft) + soft - soft.detach()
        mask = ordering_mask(perm)
        return mask.detach().round() + mask - mask.detach()  # exactly 0/1 forward

    def sample_probs(self, n_samples: int):
        return self.edge_probs(
            self.sample_Z(n_samples), self.sample_order_mask(n_samples)
        )

    def kl(self):
        """KL of the latent embeddings to their prior (as in ``GraphLayerVI``)."""
        return sum(layer._get_kl() for layer in self.latents)

    @torch.no_grad()
    def sample_hard(self, n_samples: int):
        return self.hard_states(self.sample_probs(n_samples))
