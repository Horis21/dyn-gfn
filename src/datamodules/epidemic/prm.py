"""Epidemic 2TPRM: a two-time-slice probabilistic relational model.

Conventions:

* ``N`` individuals, ``K`` anonymous binary features ``f_1..f_K`` and the infection
  attribute ``Inf``. Attribute index ``0..K-1`` = features, index ``K`` = ``Inf``.
* State of a slice: ``X`` ``[..., N, K]`` and ``Y`` ``[..., N]`` (1 = infected).
  Internally they are concatenated to ``S = [X, Y]`` of shape ``[..., N, K+1]``.
* Template structure ``G``: ``(3, K+1, K+1)``, indexed ``[edge set, child, parent]``,
  edge sets ordered ``INTRA, SELF, CONTACT``. ``theta`` has the same layout.
* Contact graph ``G_C``: symmetric 0/1 ``[N, N]`` (or ``[..., N, N]``) with zero
  diagonal; ``contact[i, j] = Exists_ji``. It is an input, never part of ``G``.
"""

from dataclasses import dataclass, field
from math import comb, log
from typing import List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

INTRA, SELF, CONTACT = 0, 1, 2
EDGE_SETS = ("intra", "self", "contact")
INF_NAME = "Inf"
DTYPE = torch.float64


# --------------------------------------------------------------------- epidemic model
class EpidemicModel:
    """Compartmental model ``M``: what happens to the infection state of ``i``.

    The 2TPRM only supplies the *exposure* probability (noisy-OR over infected
    contacts); ``M`` turns it into ``P(y_{i,t+1} = I | y_{i,t}, exposure)``.
    """

    name: str = ""
    states: Tuple[str, ...] = ()

    def next_infected_log_prob(self, y_t: torch.Tensor, log_escape: torch.Tensor):
        """``(log P(y_{t+1}=I), log P(y_{t+1}!=I))`` given ``y_t`` and the log of the
        probability of escaping every infected contact."""
        raise NotImplementedError


class SI(EpidemicModel):
    """Susceptible -> Infected; infection is absorbing."""

    name = "SI"
    states = ("S", "I")

    def next_infected_log_prob(self, y_t, log_escape):
        infected = y_t > 0.5
        zero = torch.zeros_like(log_escape)
        ninf = torch.full_like(log_escape, -float("inf"))
        # log(1 - exp(log_escape)), exact -inf when no infected contact exists; the
        # clamp keeps the unselected branch (and its gradient) finite in any dtype
        tiny = torch.finfo(log_escape.dtype).tiny
        log_exposed = torch.where(
            log_escape < 0,
            torch.log(-torch.expm1(torch.clamp(log_escape, max=-tiny))),
            ninf,
        )
        return torch.where(infected, zero, log_exposed), torch.where(
            infected, ninf, log_escape
        )


def get_epidemic_model(name: str) -> EpidemicModel:
    if name == "SI":
        return SI()
    if name in ("SIS", "SIR"):
        raise NotImplementedError(f"Epidemic model {name} is not implemented yet")
    raise ValueError(f"Unknown epidemic model: {name}")


# ---------------------------------------------------------------------------- masks
# TODO: double check that the baseline infection parameter is learned
def fixed_edge_mask(K: int) -> np.ndarray:
    """``(3, K+1, K+1)`` bool: edges that are always present and have no parameter.

    Only the transmission gate ``Contact.Src.previous.Inf -> Contact.Tgt.Inf``.
    """
    mask = np.zeros((3, K + 1, K + 1), dtype=bool)
    mask[CONTACT, K, K] = True
    return mask


def forbidden_edge_mask(K: int) -> np.ndarray:
    """``(3, K+1, K+1)`` bool: edges that can never be in ``G``."""
    mask = np.zeros((3, K + 1, K + 1), dtype=bool)

    # intra-slice self-loops A_{i,t+1} -> A_{i,t+1}
    mask[INTRA][np.diag_indices(K + 1)] = True

    # intra-slice feature_{i,t+1} -> Inf_{i,t+1}: no feature is a direct parent of the
    # infection; features act on Inf only through the contact mechanism (susceptibility
    # via SELF[K, f], infectivity via CONTACT[K, f])
    mask[INTRA, K, :K] = True

    # inter-slice self Inf_{i,t} -> Inf_{i,t+1}: persistence is fixed by M
    # TODO: (recoveries) maybe change
    mask[SELF, K, K] = True

    # contact A_{j,t} -> feature_{i,t+1} for any A (feature_j or Inf_j): a feature only
    # has parents of the same person, a contact's infection never drives a feature
    mask[CONTACT, :K, :] = True

    return mask


def free_edge_mask(K: int) -> np.ndarray:
    """``(3, K+1, K+1)`` bool: the edges to infer (neither fixed nor forbidden)."""
    return ~(fixed_edge_mask(K) | forbidden_edge_mask(K))


# ------------------------------------------------------------------ initial distribution
@dataclass
class InitialDistribution:
    """``P0``: exactly ``n_init_infected`` individuals are infected (uniformly at
    random); every feature is iid ``Bernoulli(p_init_features)``. The intra-slice
    edges of the template do not act at ``t = 0``."""

    n_init_infected: int = 1
    p_init_features: float = 0.5

    def sample(self, n: int, N: int, K: int, rng: np.random.Generator):
        """``(X_0 [n, N, K], Y_0 [n, N])`` int8."""
        if not 0 <= self.n_init_infected <= N:
            raise ValueError(f"n_init_infected must be in [0, {N}]")
        X0 = (rng.random((n, N, K)) < self.p_init_features).astype(np.int8)
        rank = np.argsort(np.argsort(rng.random((n, N)), axis=1), axis=1)
        return X0, (rank < self.n_init_infected).astype(np.int8)

    def log_prob(self, X0: torch.Tensor, Y0: torch.Tensor) -> torch.Tensor:
        """``log P0(X_0, Y_0)`` for ``X0 [..., N, K]``, ``Y0 [..., N]`` -> ``[...]``."""
        X0, Y0 = X0.to(DTYPE), Y0.to(DTYPE)
        N = Y0.shape[-1]
        p = torch.tensor(self.p_init_features, dtype=DTYPE)
        lp = torch.xlogy(X0, p) + torch.xlogy(1 - X0, 1 - p)
        count_ok = Y0.sum(-1) == self.n_init_infected
        lp_inf = torch.full(count_ok.shape, -float("inf"), dtype=DTYPE)
        lp_inf[count_ok] = -log(comb(N, self.n_init_infected))
        return lp.sum((-1, -2)) + lp_inf


# ------------------------------------------------------------------------- the model
@dataclass
class TwoTPRM:
    """Template structure and parameters of the epidemic 2TPRM.

    Attributes:
        G: ``(3, K+1, K+1)`` int64, ``G[e, B, A] = 1`` iff the template has ``A -> B``
            in edge set ``e`` (``INTRA``: ``A_{i,t+1} -> B_{i,t+1}``, ``SELF``:
            ``A_{i,t} -> B_{i,t+1}``, ``CONTACT``: ``A_{j,t} -> Inf_{i,t+1}`` for every
            ``j`` with ``Exists_ji = 1``; only ``B = Inf`` rows are ever non-empty).
        theta: ``(3, K+1, K+1)`` float64, one weight per present edge, 0 elsewhere and
            0 at the (parameterless) transmission gate.
        beta: ``(K+1,)`` float64, one bias per attribute.
        model: name of the epidemic model ``M`` (only ``"SI"``).
        p0: the initial distribution.
    """

    G: np.ndarray
    theta: np.ndarray
    beta: np.ndarray
    model: str = "SI"
    p0: InitialDistribution = field(default_factory=InitialDistribution)

    def __post_init__(self):
        self.G = np.asarray(self.G).astype(np.int64)
        self.theta = np.asarray(self.theta, dtype=np.float64)
        self.beta = np.asarray(self.beta, dtype=np.float64)
        if isinstance(self.p0, dict):
            self.p0 = InitialDistribution(**self.p0)
        K = self.K
        if self.G.shape != (3, K + 1, K + 1) or self.theta.shape != self.G.shape:
            raise ValueError("G and theta must have shape (3, K+1, K+1)")
        self.epidemic_model = get_epidemic_model(self.model)
        present = self.G.astype(bool)
        if (present & forbidden_edge_mask(K)).any():
            raise ValueError("G contains a forbidden edge")
        if not present[fixed_edge_mask(K)].all():
            raise ValueError("G must contain the contact Inf -> Inf transmission gate")
        if not nx.is_directed_acyclic_graph(self._intra_digraph()):
            raise ValueError("The intra-slice edge set must be acyclic")
        if (self.theta[~self.param_mask()] != 0).any():
            raise ValueError("theta must be 0 off the parameterised edges")

    # ---------------------------------------------------------------- bookkeeping
    @property
    def K(self) -> int:
        return self.beta.shape[0] - 1

    @property
    def inf(self) -> int:
        """Attribute index of ``Inf``."""
        return self.K

    @property
    def attribute_names(self) -> Tuple[str, ...]:
        return tuple(f"f_{k + 1}" for k in range(self.K)) + (INF_NAME,)

    def param_mask(self) -> np.ndarray:
        """``(3, K+1, K+1)`` bool: edges of ``G`` that carry a ``theta``."""
        return self.G.astype(bool) & ~fixed_edge_mask(self.K)

    def _intra_digraph(self) -> nx.DiGraph:
        # G is [child, parent]; networkx wants [source, target]
        return nx.from_numpy_array(self.G[INTRA].T, create_using=nx.DiGraph)

    def topological_order(self) -> List[int]:
        """Attribute indices in an order compatible with the intra-slice DAG."""
        return list(nx.lexicographical_topological_sort(self._intra_digraph()))

    def state_dict(self) -> dict:
        return dict(
            G=self.G,
            theta=self.theta,
            beta=self.beta,
            model=self.model,
            p0=dict(
                n_init_infected=self.p0.n_init_infected,
                p_init_features=self.p0.p_init_features,
            ),
        )

    @classmethod
    def from_state_dict(cls, d: dict) -> "TwoTPRM":
        return cls(**d)

    # ------------------------------------------------------------------------ CPDs
    def _weights(self):
        W = torch.as_tensor(self.theta * self.param_mask(), dtype=DTYPE)
        return W, torch.as_tensor(self.beta, dtype=DTYPE)

    def _eta(self, b, S_t, S_next, W, beta):
        """Own linear predictor ``eta^B_{i,t+1}``, ``[..., N]``."""
        return beta[b] + S_next @ W[INTRA, b] + S_t @ W[SELF, b]

    def feature_logits(self, b: int, S_t, S_next) -> torch.Tensor:
        """Logit of ``P(B_{i,t+1} = 1 | .)`` for feature ``b < K``, ``[..., N]``.

        A feature only depends on the same person (no contact edges into features);
        only the intra-slice parents of ``b`` are read from ``S_next``.
        """
        W, beta = self._weights()
        return self._eta(b, S_t, S_next, W, beta)

    def log_escape(self, S_t, S_next, contact) -> torch.Tensor:
        """``log prod_{j in I_{i,t}} (1 - p_{ji,t})``, ``[..., N]`` (0 if ``I`` empty)."""
        W, beta = self._weights()
        K = self.K
        eta = self._eta(K, S_t, S_next, W, beta)  # susceptibility of i
        infectivity = S_t[..., :K] @ W[CONTACT, K, :K]  # of j
        infected_contact = contact.to(DTYPE) * S_t[..., None, :, K]  # [..., i, j]
        log_1m_p = F.logsigmoid(-(eta[..., :, None] + infectivity[..., None, :]))
        return (infected_contact * log_1m_p).sum(-1)

    def attribute_log_probs(self, b: int, S_t, S_next, contact):
        """``(log P(B_{t+1}=1 | .), log P(B_{t+1}=0 | .))``, each ``[..., N]``."""
        if b < self.K:
            logits = self.feature_logits(b, S_t, S_next)
            return F.logsigmoid(logits), F.logsigmoid(-logits)
        return self.epidemic_model.next_infected_log_prob(
            S_t[..., self.K], self.log_escape(S_t, S_next, contact)
        )

    @staticmethod
    def _state(X, Y) -> torch.Tensor:
        X, Y = torch.as_tensor(X).to(DTYPE), torch.as_tensor(Y).to(DTYPE)
        return torch.cat([X, Y[..., None]], dim=-1)

    def transition_log_prob(self, X_t, Y_t, X_next, Y_next, contact) -> torch.Tensor:
        """Per-variable ``log P(. | parents)`` of one transition, ``[..., N, K+1]``.

        ``contact`` is ``[N, N]`` or broadcastable to ``[..., N, N]``.
        """
        S_t, S_next = self._state(X_t, Y_t), self._state(X_next, Y_next)
        contact = torch.as_tensor(contact)
        out = []
        for b in range(self.K + 1):
            lp1, lp0 = self.attribute_log_probs(b, S_t, S_next, contact)
            out.append(torch.where(S_next[..., b] > 0.5, lp1, lp0))
        return torch.stack(out, dim=-1)

    def transition_probs(self, X_t, Y_t, X_next, Y_next, contact) -> torch.Tensor:
        """Per-variable ``P(. = 1 | parents)``, ``[..., N, K+1]`` (teacher-forced:
        intra-slice parents are read from ``X_next`` / ``Y_next``)."""
        S_t, S_next = self._state(X_t, Y_t), self._state(X_next, Y_next)
        contact = torch.as_tensor(contact)
        return torch.stack(
            [
                self.attribute_log_probs(b, S_t, S_next, contact)[0].exp()
                for b in range(self.K + 1)
            ],
            dim=-1,
        )

    def log_likelihood(self, X, Y, contact) -> torch.Tensor:
        """Fully observed ``log P(X_{0:T-1}, Y_{0:T-1} | G, theta, G_C, M)``.

        Args:
            X: ``[..., T, N, K]``, Y: ``[..., T, N]`` (numpy or torch, any dtype).
            contact: ``[N, N]`` or ``[..., N, N]`` (one graph per epidemic).

        Returns:
            ``[...]``: ``log P0(X_0, Y_0) + sum_t log P(X_{t+1}, Y_{t+1} | X_t, Y_t)``.
        """
        X, Y = torch.as_tensor(X), torch.as_tensor(Y)
        contact = torch.as_tensor(contact).unsqueeze(-3)  # broadcast over time
        steps = self.transition_log_prob(
            X[..., :-1, :, :], Y[..., :-1, :], X[..., 1:, :, :], Y[..., 1:, :], contact
        )
        return self.p0.log_prob(X[..., 0, :, :], Y[..., 0, :]) + steps.sum((-1, -2, -3))

    # ---------------------------------------------------------------------- sampling
    def sample_transition(self, X_t, Y_t, contact, generator=None):
        """Sample slice ``t+1`` in the topological order of the intra-slice DAG.

        Returns ``(X_next [..., N, K], Y_next [..., N])`` as float64 0/1 tensors.
        """
        S_t = self._state(X_t, Y_t)
        contact = torch.as_tensor(contact)
        S_next = torch.zeros_like(S_t)
        u = torch.rand(S_t.shape, dtype=DTYPE, generator=generator)
        for b in self.topological_order():
            lp1, _ = self.attribute_log_probs(b, S_t, S_next, contact)
            S_next[..., b] = (u[..., b] < lp1.exp()).to(DTYPE)
        return S_next[..., : self.K], S_next[..., self.K]

    # TODO: maybe run tests with the implied ground bayesian network
    # ------------------------------------------------------------------------- pgmpy
    # def to_pgmpy_template(self, p_init_infection: float = 0.5, max_parents: int = 12):
    #     """The Person-level 2TBN (intra + self edge sets) as a pgmpy
    #     ``DynamicBayesianNetwork`` with ``TabularCPD``s, for sanity checks.
    #
    #     It describes one individual *without contacts*: features follow
    #     ``sigmoid(eta)`` and, under SI, infection is copied through the persistence
    #     edge ``(Inf, 0) -> (Inf, 1)`` that ``M`` fixes (it is not an edge of ``G``).
    #     The relational contact edge set cannot be expressed in a per-person 2TBN and
    #     is left out. Slice 0 holds the marginals of ``P0``.
    #     """
    #     from pgmpy.factors.discrete import TabularCPD
    #     from pgmpy.models import DynamicBayesianNetwork
    #
    #     K, names = self.K, self.attribute_names
    #     dbn = DynamicBayesianNetwork()
    #     dbn.add_nodes_from(names)
    #     edges = [
    #         ((names[a], 0), (names[b], 0)) for b, a in zip(*self.G[INTRA].nonzero())
    #     ]
    #     edges += [
    #         ((names[a], 0), (names[b], 1)) for b, a in zip(*self.G[SELF].nonzero())
    #     ]
    #     edges.append(((INF_NAME, 0), (INF_NAME, 1)))  # persistence, fixed by M
    #     dbn.add_edges_from(edges)
    #
    #     theta = self.theta * self.param_mask()
    #     cpds = []
    #     for b in range(K + 1):
    #         intra_pa, self_pa = (
    #             self.G[INTRA, b].nonzero()[0],
    #             self.G[SELF, b].nonzero()[0],
    #         )
    #         if b == K:
    #             self_pa = np.append(self_pa, K)
    #         k = len(self_pa) + len(intra_pa)
    #         if k > max_parents:
    #             raise ValueError(f"{names[b]} has {k} parents (> {max_parents})")
    #         p0 = p_init_infection if b == K else self.p0.p_init_features
    #         cols = 2 ** len(intra_pa)
    #         cpds.append(
    #             TabularCPD(
    #                 (names[b], 0),
    #                 2,
    #                 [[1 - p0] * cols, [p0] * cols],
    #                 evidence=[(names[a], 0) for a in intra_pa] or None,
    #                 evidence_card=[2] * len(intra_pa) or None,
    #             )
    #         )
    #         # first evidence variable is the most significant bit
    #         combos = (np.arange(2**k)[:, None] >> np.arange(k - 1, -1, -1)) & 1
    #         if b == K:  # no contacts: infection is copied
    #             p1 = combos[:, len(self_pa) - 1].astype(float)
    #         else:
    #             w = np.concatenate([theta[SELF, b, self_pa], theta[INTRA, b, intra_pa]])
    #             p1 = 1.0 / (1.0 + np.exp(-(self.beta[b] + combos @ w)))
    #         evidence = [(names[a], 0) for a in self_pa]
    #         evidence += [(names[a], 1) for a in intra_pa]
    #         cpds.append(
    #             TabularCPD(
    #                 (names[b], 1),
    #                 2,
    #                 [1 - p1, p1],
    #                 evidence=evidence or None,
    #                 evidence_card=[2] * k or None,
    #             )
    #         )
    #     dbn.add_cpds(*cpds)
    #     return dbn


# ------------------------------------------------------------------ ground-truth sampling
def sample_contact_graph(N: int, p_contact: float, seed: int) -> np.ndarray:
    """Erdos-Renyi ``G(N, p_contact)`` as a symmetric ``[N, N]`` int64 matrix."""
    graph = nx.erdos_renyi_graph(N, p_contact, seed=seed)
    return nx.to_numpy_array(graph, nodelist=range(N), dtype=np.int64)


def sample_two_tprm(
    K: int,
    p_intra: float = 0.3,
    p_self: float = 0.3,
    p_contact_edge: float = 0.3,
    theta_intra: Tuple[float, float] = (0.0, 1.0),
    theta_self: Tuple[float, float] = (0.0, 1.0),
    theta_contact: Tuple[float, float] = (0.0, 1.0),
    beta_feature: Tuple[float, float] = (0.0, 1.0),
    beta_inf: Tuple[float, float] = (-2.0, 0.5),
    model: str = "SI",
    n_init_infected: int = 1,
    p_init_features: float = 0.5,
    seed=None,
) -> TwoTPRM:
    """Sample a random ground truth ``(G*, theta*, beta*)``.

    Each free edge of edge set ``e`` is present with probability ``p_e``. Intra-slice
    edges ``A -> B`` are only allowed if ``A`` precedes ``B`` in a random order over
    ``U`` (acyclic by construction). The transmission gate is always present.
    ``theta_*`` / ``beta_*`` are ``(mean, std)`` of unconstrained Gaussians.
    """
    if K < 0:
        raise ValueError("Need K >= 0")
    rng = np.random.default_rng(seed)
    rank = rng.permutation(K + 1)
    G = (
        rng.random((3, K + 1, K + 1))
        < np.array([p_intra, p_self, p_contact_edge])[:, None, None]
    )
    G[INTRA] &= rank[None, :] < rank[:, None]  # [child, parent]: parent first
    G &= free_edge_mask(K)

    # TODO: maybe clip theta and initialize theta with some kind of entropy or distinguishable criterion
    theta = np.stack(
        [
            rng.normal(mean, std, size=(K + 1, K + 1))
            for mean, std in (theta_intra, theta_self, theta_contact)
        ]
    )
    beta = rng.normal(beta_feature[0], beta_feature[1], size=K + 1)
    beta[K] = rng.normal(beta_inf[0], beta_inf[1])
    return TwoTPRM(
        G=G | fixed_edge_mask(K),
        theta=theta * G,
        beta=beta,
        model=model,
        p0=InitialDistribution(int(n_init_infected), float(p_init_features)),
    )
