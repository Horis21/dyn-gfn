"""Shared model of the epidemic 2TPRM for all inference methods; see
``docs/epidemic_extension.md``.

Everything that defines the target

    R(G, theta) = P(D | G, theta, G_C, M) * P(theta | G) * P(G)

lives here, so inference methods differ only in how they produce ``(G, theta)``:

* :class:`EpidemicStructure`: the template structure space (fixed / forbidden / free
  edges). It does not depend on ``N`` or on the contact graph.
* :class:`TransitionData`, :func:`transition_log_prob`: the CPDs (logistic features with
  contact-sum aggregation, noisy-OR infection under ``M``), vectorised over structures,
  transitions, individuals and the sparse contact graph.
* :class:`EpidemicLikelihood`: likelihood and priors for explicit ``(G, theta)``.
* :class:`EpidemicStructuralEquationModel`: hypernetwork ``theta = h(G)``.
* :class:`EpidemicEnergy`: :class:`EpidemicLikelihood` at ``theta = h(G)`` with the
  interface of ``VelocityEnergy`` (``forward(G, batch, return_mse)``).

Conventions (identical to ``src/datamodules/epidemic``): a *state* is a float tensor
``[n, 3, K+1, K+1]`` indexed ``[graph, edge set, child, parent]`` with edge sets
``INTRA, SELF, CONTACT`` and attribute ``K`` = ``Inf``. ``theta`` has the same shape,
the bias is ``[n, K+1]``. A batch is ``(x, y, dx, dy, GC)`` with ``GC`` the contact graph.
"""

import contextlib
import io
import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.datamodules.epidemic.prm import (  # noqa: F401
    CONTACT,
    EDGE_SETS,
    INTRA,
    SELF,
    fixed_edge_mask,
    forbidden_edge_mask,
    get_epidemic_model,
)

from .hyper_nets import PerNodeHyperMLP


def require_fully_observed(test_policy: Optional[str]):
    """The likelihood is exact only when every individual is tested at every step.

    Partially observed infection needs a marginalisation over the latent ``Y``
    (forward filtering, particle filter, data augmentation, ...). That is the place
    to plug it in; nothing is implemented yet.
    """
    if test_policy != "all":
        raise NotImplementedError(
            f"test_policy={test_policy!r}: inference with latent infection states is "
            "not implemented; only the fully observed case test_policy='all' is."
        )


class EpidemicStructure:
    """The space of template structures ``G`` of a 2TPRM with ``K`` features.

    Attributes (CPU tensors, ``[3, K+1, K+1]`` bool, ``[edge set, child, parent]``):
        fixed: always present, no parameter (the contact ``Inf -> Inf`` gate).
        forbidden: never present (intra self-loops, self ``Inf -> Inf``, contact
            ``Inf -> feature``).
        allowed: the free edges (``~(fixed | forbidden)``); intra-slice ones must
            additionally stay acyclic.
    """

    def __init__(self, K: int, model: str = "SI"):
        self.K, self.A, self.model = int(K), int(K) + 1, model
        self.epidemic_model = get_epidemic_model(model)
        self.fixed = torch.from_numpy(fixed_edge_mask(self.K))
        self.forbidden = torch.from_numpy(forbidden_edge_mask(self.K))
        self.allowed = ~(self.fixed | self.forbidden)
        self.n_actions = 3 * self.A * self.A

    def state_from_prm(self, prm) -> torch.Tensor:
        """State ``[3, K+1, K+1]`` of a :class:`TwoTPRM`."""
        return torch.as_tensor(prm.G, dtype=torch.float32)

    def is_valid(self, states: torch.Tensor) -> torch.Tensor:
        """``[n]`` bool: gate present, no forbidden edge, intra-slice set acyclic."""
        s = states > 0.5
        ok = s[:, self.fixed.to(s.device)].all(1)
        ok &= ~s[:, self.forbidden.to(s.device)].any(1)
        reach = s[:, INTRA].float()
        power = reach.clone()
        for _ in range(self.A):  # a cycle shows up as a non-zero diagonal power
            ok &= power.diagonal(dim1=1, dim2=2).sum(1) == 0
            power = (power @ reach).clamp(max=1)
        return ok

    def enumerate_states(self, max_free: int = 20) -> torch.Tensor:
        """All valid structures ``[S, 3, K+1, K+1]`` (float32); only for tiny ``K``."""
        free = torch.nonzero(self.allowed.flatten()).flatten()
        if len(free) > max_free:
            raise ValueError(f"{len(free)} free edges: too many structures to list")
        codes = torch.arange(2 ** len(free))
        bits = (codes[:, None] >> torch.arange(len(free))) & 1
        states = self.fixed.flatten().float().repeat(len(codes), 1)
        states[:, free] = bits.float()
        states = states.reshape(-1, 3, self.A, self.A)
        return states[self.is_valid(states)]


class TransitionData:
    """A batch of transitions ``(X_t, Y_t) -> (X_{t+1}, Y_{t+1})`` with everything that
    does not depend on ``(G, theta)`` precomputed.

    The next slice is rebuilt from the differences: ``X_{t+1} = x + dx``,
    ``Y_{t+1} = y + dy``. The contact graph is used as an edge list (sparse).

    Attributes:
        S_t, S_next: ``[B, N, K+1]`` concatenated states ``[X, Y]``.
        neighbours: ``[B, N, K+1]``, ``sum_j Exists_ji A_{j,t}``.
        inf_child, inf_source: ``[E]`` flat indices ``b * N + i`` / ``b * N + j`` of
            the pairs ``(i, j)`` with ``Exists_ji = 1`` and ``y_{j,t} = I``.
    """

    def __init__(self, batch, dtype=torch.float32):
        x, y, dx, dy, contact = batch[:5]
        x, y, dx, dy = (v.to(dtype) for v in (x, y, dx, dy))
        self.S_t = torch.cat([x, y[..., None]], dim=-1)
        self.S_next = torch.cat([x + dx, (y + dy)[..., None]], dim=-1)
        B, N, A = self.S_t.shape
        self.B, self.N, self.A = B, N, A
        if contact.dim() == 2:  # one graph shared by the whole batch
            i, j = torch.nonzero(contact, as_tuple=True)
            offset = (torch.arange(B, device=i.device) * N)[:, None]
            child, source = (offset + i).flatten(), (offset + j).flatten()
        else:
            b, i, j = torch.nonzero(contact, as_tuple=True)
            child, source = b * N + i, b * N + j
        flat = self.S_t.reshape(B * N, A)
        self.neighbours = (
            torch.zeros_like(flat).index_add_(0, child, flat[source]).reshape(B, N, A)
        )
        infected = flat[source, A - 1] > 0.5
        self.inf_child, self.inf_source = child[infected], source[infected]


def transition_log_prob(W, bias, data: TransitionData, epidemic_model):
    """CPDs of the 2TPRM for ``n`` parameterised structures at once.

    Args:
        W: ``[n, 3, K+1, K+1]`` edge weights, already 0 wherever there is no
            parameterised edge (absent, fixed or forbidden entries).
        bias: ``[n, K+1]``.

    Returns:
        ``(log_prob, prob)``, both ``[n, B, N, K+1]``: the log-probability of the
        observed next value of every variable, and ``P(next = 1 | parents)``.
    """
    n, K = W.shape[0], W.shape[-1] - 1
    B, N = data.B, data.N
    eta = (
        bias[:, None, None, :]
        + torch.einsum("bia,nca->nbic", data.S_next, W[:, INTRA])
        + torch.einsum("bia,nca->nbic", data.S_t, W[:, SELF])
    )
    # features: logistic, contacts aggregated by a sum
    logits = eta[..., :K] + torch.einsum(
        "bia,nca->nbic", data.neighbours, W[:, CONTACT, :K]
    )
    lp1, lp0 = [F.logsigmoid(logits)], [F.logsigmoid(-logits)]
    # infection: noisy-OR over the infected contacts j of i, p_ji = sigmoid(eta_i + g_j)
    eta_inf = eta[..., K].reshape(n, B * N)
    infectivity = data.S_t[..., :K].reshape(B * N, K) @ W[:, CONTACT, K, :K].T
    log_1m_p = F.logsigmoid(
        -(eta_inf[:, data.inf_child] + infectivity.T[:, data.inf_source])
    )
    log_escape = torch.zeros_like(eta_inf).index_add_(1, data.inf_child, log_1m_p)
    inf1, inf0 = epidemic_model.next_infected_log_prob(
        data.S_t[..., K].reshape(1, B * N), log_escape
    )
    lp1.append(inf1.reshape(n, B, N, 1))
    lp0.append(inf0.reshape(n, B, N, 1))
    lp1, lp0 = torch.cat(lp1, dim=-1), torch.cat(lp0, dim=-1)
    return torch.where(data.S_next > 0.5, lp1, lp0), lp1.exp()


def gaussian_log_prob(value, mean, std):
    return (
        -0.5 * ((value - mean) / std) ** 2
        - torch.log(std)
        - 0.5 * math.log(2 * math.pi)
    )


class EpidemicLikelihood(nn.Module):
    r"""Likelihood and priors of the epidemic 2TPRM for explicit ``(G, theta)``.

    .. math::
        E(G, \theta) = -\frac{\log P(D \mid G, \theta, G_C, M)}{\tau^2}
               - \log P(\theta \mid G) - \log P(G), \qquad \log R = -E

    * ``log P(D | .)``: sum over the batch transitions, individuals and attributes of
      the exact Bernoulli / noisy-OR log-probabilities, multiplied by
      ``n_transitions / B`` when :attr:`n_transitions` is set (the size of ``D``): exact
      for a full batch, an unbiased estimate otherwise. ``P0`` does not depend on
      ``(G, theta)`` and is left out. ``tau`` is ``temperature`` (1 = the true reward).
    * ``P(G)``: independent ``Bernoulli(rho_e)`` on every free edge of edge set ``e``
      (uniform over the acyclicity constraint, whose normaliser is a constant).
    * ``P(theta | G)``: ``N(theta_e_mean, theta_e_std^2)`` on every parameterised edge
      of ``G``, ``N(beta_feature_mean, beta_feature_std^2)`` on feature biases and
      ``N(beta_inf_mean, beta_inf_std^2)`` on the bias of ``Inf``.

    Only the fully observed case (``test_policy="all"``) is implemented.
    """

    def __init__(
        self,
        structure: EpidemicStructure,
        temperature: float = 1.0,
        rho_intra: float = 0.3,
        rho_self: float = 0.3,
        rho_contact: float = 0.3,
        theta_intra_mean: float = 0.0,
        theta_intra_std: float = 1.0,
        theta_self_mean: float = 0.0,
        theta_self_std: float = 1.0,
        theta_contact_mean: float = 0.0,
        theta_contact_std: float = 1.0,
        beta_feature_mean: float = 0.0,
        beta_feature_std: float = 1.0,
        beta_inf_mean: float = -2.0,
        beta_inf_std: float = 0.5,
        test_policy: Optional[str] = "all",
        n_transitions: Optional[int] = None,
    ):
        super().__init__()
        require_fully_observed(test_policy)
        self.structure = structure
        self.temperature = temperature
        self.n_transitions = n_transitions
        # number of (G, theta) pairs scored against a data batch so far (compute log)
        self.n_evaluations = 0
        A = structure.A
        rho = torch.tensor([rho_intra, rho_self, rho_contact], dtype=torch.float32)
        if not torch.all((rho > 0) & (rho < 1)):
            raise ValueError("rho_* must be in (0, 1)")
        allowed = structure.allowed.float()
        rho = rho[:, None, None]
        self.register_buffer("allowed", allowed)
        self.register_buffer("log_odds", (torch.log(rho) - torch.log1p(-rho)) * allowed)
        self.register_buffer("log_empty", (torch.log1p(-rho) * allowed).sum())
        mean = torch.tensor([theta_intra_mean, theta_self_mean, theta_contact_mean])
        std = torch.tensor([theta_intra_std, theta_self_std, theta_contact_std])
        self.register_buffer("theta_mean", mean.float()[:, None, None].repeat(1, A, A))
        self.register_buffer("theta_std", std.float()[:, None, None].repeat(1, A, A))
        beta_mean = torch.full((A,), float(beta_feature_mean))
        beta_std = torch.full((A,), float(beta_feature_std))
        beta_mean[-1], beta_std[-1] = float(beta_inf_mean), float(beta_inf_std)
        self.register_buffer("beta_mean", beta_mean)
        self.register_buffer("beta_std", beta_std)

    # ----------------------------------------------------------------------- data
    def data(self, batch) -> TransitionData:
        if isinstance(batch, TransitionData):
            return batch
        return TransitionData(batch, dtype=self.allowed.dtype)

    def data_scale(self, data: TransitionData) -> float:
        return 1.0 if self.n_transitions is None else self.n_transitions / data.B

    def cpds(self, states, theta, bias, batch):
        """``(log_prob, prob)`` ``[n, B, N, K+1]`` for explicit parameters."""
        data = self.data(batch)
        W = theta * states.to(theta) * self.allowed
        self.n_evaluations += W.shape[0]
        return transition_log_prob(W, bias, data, self.structure.epidemic_model)

    # ----------------------------------------------------------------- likelihood
    def child_log_likelihood_from(self, states, theta, bias, batch):
        """``[n, K+1]``: ``log P(D | .)`` split by child attribute (it factorises)."""
        data = self.data(batch)
        log_prob, _ = self.cpds(states, theta, bias, data)
        return log_prob.sum((1, 2)) * self.data_scale(data)

    def log_likelihood_from(self, states, theta, bias, batch):
        """``log P(D | G, theta, G_C, M)``, ``[n]``."""
        return self.child_log_likelihood_from(states, theta, bias, batch).sum(-1)

    def velocity_mse_from(self, states, theta, bias, batch):
        """``[n]``: the delta-x misfit of ``VelocityEnergy``: mean squared error between
        the expected change ``P(next = 1 | .) - s_t`` and the observed ``dx`` / ``dy``.
        """
        data = self.data(batch)
        _, prob = self.cpds(states, theta, bias, data)
        return ((prob - data.S_next) ** 2).mean((1, 2, 3))

    # --------------------------------------------------------------------- priors
    def log_prior_graph(self, states):
        """``log P(G)``, ``[n]`` (up to the constant acyclicity normaliser)."""
        return (states.to(self.allowed) * self.log_odds).sum((1, 2, 3)) + self.log_empty

    def child_log_prior_theta_from(self, states, theta, bias):
        """``[n, K+1]``: ``log P(theta | G)`` split by child attribute."""
        present = states.to(theta) * self.allowed
        edges = gaussian_log_prob(theta, self.theta_mean, self.theta_std) * present
        biases = gaussian_log_prob(bias, self.beta_mean, self.beta_std)
        return edges.sum((1, 3)) + biases

    def log_prior_theta_from(self, states, theta, bias):
        """``log P(theta | G)``, ``[n]``."""
        return self.child_log_prior_theta_from(states, theta, bias).sum(-1)

    # --------------------------------------------------------------------- energy
    def energy_from(self, states, theta, bias, batch):
        """``-log R(G, theta)``, ``[n]``."""
        return (
            -self.log_likelihood_from(states, theta, bias, batch) / self.temperature**2
            - self.log_prior_theta_from(states, theta, bias)
            - self.log_prior_graph(states)
        )


class EpidemicStructuralEquationModel(nn.Module):
    """Hypernetwork parameters ``theta = h(G)`` of the 2TPRM CPDs.

    One existing :class:`PerNodeHyperMLP` per child attribute maps the child's parent
    indicators over the three edge sets (``3 (K+1)`` inputs) to its edge weights and
    its bias. Weights are masked by ``G``; the transmission gate gets no weight.
    """

    def __init__(
        self, structure: EpidemicStructure, hyper_hidden_dims: Optional[Sequence] = None
    ):
        super().__init__()
        self.structure = structure
        size = 3 * structure.A
        self.hyper_nets = nn.ModuleList(
            PerNodeHyperMLP(
                num_linear=size,
                input_features=size,
                output_features=1,
                bias=True,
                hidden_dims=(
                    None if hyper_hidden_dims is None else list(hyper_hidden_dims)
                ),
            )
            for _ in range(structure.A)
        )
        self.register_buffer("allowed", structure.allowed.float())

    def edge_parameters(self, states: torch.Tensor):
        """``theta`` ``[n, 3, K+1, K+1]`` (0 off the parameterised edges) and bias
        ``[n, K+1]``."""
        n, A = states.shape[0], self.structure.A
        states = states.to(self.allowed)
        theta, bias = [], []
        for b, net in enumerate(self.hyper_nets):
            rows = states[:, :, b, :]  # parents of b: [n, 3, K+1]
            weight, beta = net(rows.reshape(n, -1))
            theta.append(weight.reshape(n, 3, A) * rows * self.allowed[:, b, :])
            bias.append(beta.reshape(n))
        return torch.stack(theta, dim=2), torch.stack(bias, dim=1)


class EpidemicEnergy(EpidemicLikelihood):
    """:class:`EpidemicLikelihood` evaluated at the hypernetwork parameters
    ``theta = h(G)``, with the interface of ``VelocityEnergy``:

    * ``forward(G, batch)`` -> energy ``-log R(G, h(G))``, ``[n]``;
    * ``forward(G, batch, return_mse=True)`` -> mean delta-x MSE (scalar diagnostic);
    * ``likelihood(G, batch)`` -> tempered negative log-likelihood ``[n]``.

    ``chunk_size`` bounds how many structures are scored at once.
    """

    def __init__(
        self,
        structure_model: EpidemicStructuralEquationModel,
        chunk_size: int = 256,
        **kwargs,
    ):
        super().__init__(structure_model.structure, **kwargs)
        self.structure_model = structure_model
        self.chunk_size = chunk_size

    def _chunked(self, fn, states, batch):
        data = self.data(batch)
        states = states.to(self.allowed)
        out = []
        for chunk in states.split(self.chunk_size):
            theta, bias = self.structure_model.edge_parameters(chunk)
            out.append(fn(chunk, theta, bias, data))
        return torch.cat(out) if out else states.new_zeros(0)

    def log_likelihood(self, states, batch):
        return self._chunked(self.log_likelihood_from, states, batch)

    def likelihood(self, states, batch):
        """Tempered negative log-likelihood (name kept from ``VelocityEnergy``)."""
        return -self.log_likelihood(states, batch) / self.temperature**2

    def log_prior_theta(self, states):
        theta, bias = self.structure_model.edge_parameters(states.to(self.allowed))
        return self.log_prior_theta_from(states, theta, bias)

    def forward(self, states, batch, return_mse=False):
        if return_mse:
            return self._chunked(self.velocity_mse_from, states, batch).mean()
        return self._chunked(self.energy_from, states, batch)

    def step(self, epoch=None):
        pass


def edge_set_metrics(structure: EpidemicStructure, truth, states) -> dict:
    """The existing graph metrics (``compare_graphs``, ``bayes_shd``, ``bayes_cover``,
    diversity, sparsity) on template structures, per edge set and overall.

    Only the **free** edges are scored: fixed and forbidden entries are zeroed in the
    truth and in the samples, so the transmission gate never counts.

    Args:
        truth: ``[3, K+1, K+1]``; states: ``[n, 3, K+1, K+1]`` (tensors or arrays).

    Returns:
        ``{"<metric>_<set>": value}`` for ``set`` in ``intra``, ``self``, ``contact``,
        ``all``. ``all`` is the block-diagonal ``[3(K+1), 3(K+1)]`` matrix of the three
        edge sets. ``compare_graphs`` metrics are means over the samples and are
        skipped for an edge set whose truth has no edge (AUC is undefined there).
    """
    from .evaluation import (
        compare_graphs,
        compare_graphs_bayesian_cover,
        compare_graphs_bayesian_shd,
        compute_graphs_bayesian_diversity,
        compute_graphs_sparsity,
    )

    allowed = structure.allowed.numpy()
    truth = np.asarray(torch.as_tensor(truth).cpu(), dtype=np.float64) * allowed
    states = np.asarray(torch.as_tensor(states).cpu(), dtype=np.float64) * allowed
    A = structure.A

    def blocks(g):  # [3, A, A] -> block diagonal [3A, 3A]
        out = np.zeros((3 * A, 3 * A), dtype=g.dtype)
        for e in range(3):
            out[e * A : (e + 1) * A, e * A : (e + 1) * A] = g[e]
        return out

    views = {name: (truth[e], states[:, e]) for e, name in enumerate(EDGE_SETS)}
    views["all"] = (blocks(truth), np.stack([blocks(g) for g in states]))
    out = {}
    for name, (true, samples) in views.items():
        if true.min() != true.max():
            # the mean over samples, computed once per distinct sampled graph
            unique, counts = np.unique(
                samples.reshape(len(samples), -1), axis=0, return_counts=True
            )
            metrics = [compare_graphs(true, g.reshape(true.shape)) for g in unique]
            weights = counts / counts.sum()
            for key in metrics[0]:
                values = np.asarray([m[key] for m in metrics], dtype=np.float64)
                out[f"{key}_{name}"] = float((values * weights).sum())
        shd, tshd = compare_graphs_bayesian_shd(true, samples.copy())
        out[f"bayes_shd_{name}"], out[f"bayes_tshd_{name}"] = float(shd), float(tshd)
        with contextlib.redirect_stdout(io.StringIO()):  # the hook prints
            cover = compare_graphs_bayesian_cover(true, samples)
        out[f"bayes_cover_{name}"] = float(cover)
        out[f"bayes_diversity_{name}"] = float(
            compute_graphs_bayesian_diversity(samples)
        )
        out[f"avg_sparsity_{name}"] = float(
            np.mean([compute_graphs_sparsity(g) for g in samples])
        )
    return out
