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
* CPD (``cpd``): ``"linear"`` (proposal Sec. 6.10, option 1 for the infection) or
  ``"nonlinear"`` (Sec. 1.4.1): the linear logistic CPD plus one interaction
  parameter ``theta_S`` per set ``S`` of learned parents with ``2 <= |S| <= d``
  (``d = max_order``), contributing ``theta_S * prod_{U in S} x_U`` to the logit.
  A parent ``U`` is an ``(edge set, attribute)`` pair; ``theta_S = 0`` for every
  ``S`` recovers the linear CPD.
"""

from dataclasses import dataclass, field
from itertools import combinations
from math import comb, log
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

INTRA, SELF, CONTACT = 0, 1, 2
EDGE_SETS = ("intra", "self", "contact")
INF_NAME = "Inf"
DTYPE = torch.float64
CPDS = ("linear", "nonlinear")

Parent = Tuple[int, int]  # (edge set, attribute)
InteractionKey = Tuple[int, Tuple[Parent, ...]]  # (child, sorted parent set S)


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
        cpd: ``"nonlinear"`` (default, proposal Sec. 1.4.1) or ``"linear"``
            (Sec. 6.10, option 1).
        max_order: maximal interaction order ``d`` of the non-linear CPD; ``None``
            means ``d = |Pa|`` (the full, tabular-equivalent model).
        theta_interaction: ``{(child, S): theta_S}`` for the non-linear CPD, ``S`` a
            sorted tuple of parents ``(edge set, attribute)`` of ``child`` in ``G``
            with ``2 <= |S| <= d``. Missing sets have ``theta_S = 0``; must be empty
            for the linear CPD.
    """

    G: np.ndarray
    theta: np.ndarray
    beta: np.ndarray
    model: str = "SI"
    p0: InitialDistribution = field(default_factory=InitialDistribution)
    cpd: str = "nonlinear"
    max_order: Optional[int] = 2
    theta_interaction: Dict[InteractionKey, float] = field(default_factory=dict)

    def __post_init__(self):
        self.G = np.asarray(self.G).astype(np.int64)
        self.theta = np.asarray(self.theta, dtype=np.float64)
        self.beta = np.asarray(self.beta, dtype=np.float64)
        if isinstance(self.p0, dict):
            self.p0 = InitialDistribution(**self.p0)
        if self.cpd not in CPDS:
            raise ValueError(f"Unknown cpd {self.cpd!r}, expected one of {CPDS}")
        if self.max_order is not None:
            self.max_order = int(self.max_order)
            if self.max_order < 1:
                raise ValueError("max_order must be >= 1 or None")
        self.theta_interaction = {
            (int(b), tuple(sorted((int(e), int(a)) for e, a in S))): float(w)
            for (b, S), w in dict(self.theta_interaction).items()
        }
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
        valid = set(self.interaction_keys())
        unknown = [k for k in self.theta_interaction if k not in valid]
        if unknown:
            raise ValueError(
                f"theta_interaction has sets that are not interactions of G under "
                f"cpd={self.cpd!r}, max_order={self.max_order}: {unknown}"
            )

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

    def parents(self, b: int) -> List[Parent]:
        """Learned parents ``(edge set, attribute)`` of attribute ``b``, sorted.

        For a feature: ``(INTRA, A)`` = ``A_{i,t+1}``, ``(SELF, A)`` = ``A_{i,t}``. For
        ``Inf``: ``(SELF, A)`` = susceptibility ``A_{i,t}``, ``(CONTACT, A)`` =
        infectivity ``A_{j,t}`` of neighbour ``j`` (the fixed gate is excluded).
        """
        pm = self.param_mask()
        return [(e, int(a)) for e in range(3) for a in np.flatnonzero(pm[e, b])]

    def interaction_sets(self, b: int) -> List[Tuple[Parent, ...]]:
        """Parent sets ``S`` of ``b`` with ``2 <= |S| <= d`` (empty if linear)."""
        if self.cpd == "linear":
            return []
        pa = self.parents(b)
        d = len(pa) if self.max_order is None else min(self.max_order, len(pa))
        return [S for r in range(2, d + 1) for S in combinations(pa, r)]

    def interaction_keys(self) -> List[InteractionKey]:
        """All ``(child, S)`` that carry an interaction parameter, in a fixed order."""
        return [(b, S) for b in range(self.K + 1) for S in self.interaction_sets(b)]

    def _interaction_logit(self, b: int, value):
        """``sum_S theta_S prod_{U in S} value(U)`` (``0.`` if there is none)."""
        out = 0.0
        for S in self.interaction_sets(b):
            w = self.theta_interaction.get((b, S), 0.0)
            if w == 0.0:
                continue
            term = value(S[0])
            for U in S[1:]:
                term = term * value(U)
            out = out + w * term
        return out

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
            cpd=self.cpd,
            max_order=self.max_order,
            theta_interaction=dict(self.theta_interaction),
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

        def value(U):
            e, a = U
            return S_next[..., a] if e == INTRA else S_t[..., a]

        return self._eta(b, S_t, S_next, W, beta) + self._interaction_logit(b, value)

    def transmission_logits(self, S_t, S_next) -> torch.Tensor:
        """Per-neighbour logit ``eta_{ji,t}``, ``[..., i, j]``, including the interaction
        terms of the non-linear CPD. Ignores who is infected and who is in contact."""
        W, beta = self._weights()
        K = self.K
        eta = self._eta(K, S_t, S_next, W, beta)  # susceptibility of i
        infectivity = S_t[..., :K] @ W[CONTACT, K, :K]  # of j
        logit = eta[..., :, None] + infectivity[..., None, :]  # [..., i, j]

        def value(U):  # z_{U,ji}: own feature of i or feature of neighbour j
            e, a = U
            return S_t[..., :, None, a] if e == SELF else S_t[..., None, :, a]

        return logit + self._interaction_logit(K, value)

    def log_escape(self, S_t, S_next, contact) -> torch.Tensor:
        """``log prod_{j in I_{i,t}} (1 - sigma(eta_{ji,t}))``, ``[..., N]`` (0 if
        ``I`` empty), with ``eta_{ji,t}`` from :meth:`transmission_logits`."""
        infected_contact = contact.to(DTYPE) * S_t[..., None, :, self.K]  # [..., i, j]
        log_1m_p = F.logsigmoid(-self.transmission_logits(S_t, S_next))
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
def sample_contact_graph(
    N: int, p_contact: float, seed: int, connected: bool = True
) -> np.ndarray:
    """Erdos-Renyi ``G(N, p_contact)`` as a symmetric ``[N, N]`` int64 matrix.

    With ``connected`` (default) the components of the sampled graph are joined into
    one: taken in a random order, each component gets one edge between a random node
    of it and a random node of the components joined before it. This adds exactly
    ``n_components - 1`` edges, so a sparse graph (small ``p_contact``) has no isolated
    people or unreachable groups, and a graph that is already connected is unchanged.
    """
    graph = nx.erdos_renyi_graph(N, p_contact, seed=seed)
    if connected and N > 1:
        rng = np.random.default_rng(seed)
        comps = [sorted(c) for c in nx.connected_components(graph)]
        order = rng.permutation(len(comps))
        joined = list(comps[order[0]])
        for k in order[1:]:
            comp = comps[k]
            graph.add_edge(int(rng.choice(comp)), int(rng.choice(joined)))
            joined.extend(comp)
    return nx.to_numpy_array(graph, nodelist=range(N), dtype=np.int64)


def sample_two_tprm(
    K: int,
    p_intra: float = 0.3,
    p_self: float = 0.3,
    p_contact_edge: float = 0.3,
    theta_intra: Tuple[float, float] = (0.0, 3.0),
    theta_self: Tuple[float, float] = (0.0, 3.0),
    theta_contact: Tuple[float, float] = (0.0, 3.0),
    beta_feature: Tuple[float, float] = (0.0, 1.0),
    beta_inf: Tuple[float, float] = (-2.0, 0.5),
    model: str = "SI",
    n_init_infected: int = 1,
    p_init_features: float = 0.5,
    cpd: str = "nonlinear",
    max_order: Optional[int] = 2,
    theta_interaction: Tuple[float, float] = (0.0, 1.0),
    theta_min: float = 1.0,
    feature_persistence: float = 4.0,
    seed=None,
) -> TwoTPRM:
    """Sample a random ground truth ``(G*, theta*, beta*)``.

    Each free edge of edge set ``e`` is present with probability ``p_e``. Intra-slice
    edges ``A -> B`` are only allowed if ``A`` precedes ``B`` in a random order over
    ``U`` (acyclic by construction). The transmission gate is always present.
    ``theta_*`` / ``beta_*`` are ``(mean, std)`` of unconstrained Gaussians. For
    ``cpd="nonlinear"`` every interaction set of ``G*`` (up to order ``max_order``)
    gets a ``theta_S`` from ``theta_interaction``; these are drawn after the linear
    parameters, so the linear part is the same as for ``cpd="linear"`` and a seed.

    Two options make the ground truth easier to identify (on by default; 0 turns one
    off). They work with either CPD and consume no random numbers, so a seed gives the same
    Gaussian draws with or without them.

    * ``theta_min``: every present edge gets ``|theta| >= theta_min`` (sign kept, a zero
      weight becomes positive). It applies to the edge weights ``theta``, not to the
      interaction weights ``theta_S``.
    * ``feature_persistence`` (``p``): every feature gets a self edge
      ``f_{k,t} -> f_{k,t+1}`` with ``theta = p`` and its bias is lowered by ``p / 2``.
      That edge takes no part in interactions (``theta_S = 0`` for every ``S`` containing
      it), so its effect stays purely additive under the non-linear CPD too. With no
      other active parent a feature stays at 1 with probability ``sigmoid(beta + p/2)``
      and at 0 with ``sigmoid(p/2 - beta)``, ``beta`` being the sampled bias.
    """
    if K < 0:
        raise ValueError("Need K >= 0")
    if theta_min < 0 or feature_persistence < 0:
        raise ValueError("theta_min and feature_persistence must be >= 0")
    rng = np.random.default_rng(seed)
    rank = rng.permutation(K + 1)
    G = (
        rng.random((3, K + 1, K + 1))
        < np.array([p_intra, p_self, p_contact_edge])[:, None, None]
    )
    G[INTRA] &= rank[None, :] < rank[:, None]  # [child, parent]: parent first
    G &= free_edge_mask(K)

    theta = np.stack(
        [
            rng.normal(mean, std, size=(K + 1, K + 1))
            for mean, std in (theta_intra, theta_self, theta_contact)
        ]
    )
    beta = rng.normal(beta_feature[0], beta_feature[1], size=K + 1)
    beta[K] = rng.normal(beta_inf[0], beta_inf[1])
    if theta_min > 0:  # keep the sign, push |theta| up to theta_min
        sign = np.where(theta >= 0, 1.0, -1.0)
        theta = sign * np.maximum(np.abs(theta), theta_min)
    prm = TwoTPRM(
        G=G | fixed_edge_mask(K),
        theta=theta * G,
        beta=beta,
        model=model,
        p0=InitialDistribution(int(n_init_infected), float(p_init_features)),
        cpd=cpd,
        max_order=max_order,
    )
    keys = prm.interaction_keys()
    values = rng.normal(theta_interaction[0], theta_interaction[1], size=len(keys))
    prm.theta_interaction = {k: float(v) for k, v in zip(keys, values)}

    if feature_persistence > 0:  # added after the draws, so they do not shift
        for k in range(K):
            prm.G[SELF, k, k] = 1
            prm.theta[SELF, k, k] = feature_persistence
            prm.beta[k] -= feature_persistence / 2
        # an already sampled f_k -> f_k edge may have had interactions: drop them
        prm.theta_interaction = {
            (b, S): w
            for (b, S), w in prm.theta_interaction.items()
            if b == K or (SELF, b) not in S
        }
    return prm
