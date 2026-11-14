"""GFlowNet environment over template structures of the epidemic 2TPRM (see
``docs/epidemic_extension.md``).

The model itself (structure space, CPDs, likelihood, priors) is shared with the other
inference methods and lives in :mod:`.epidemic_likelihood`.
"""

import torch

from .environments import GFlowNetEnv
from .epidemic_likelihood import INTRA, EpidemicStructure


class EpidemicGraphEnvs(GFlowNetEnv):
    """Parallel GFN environment whose state is the stacked template adjacency
    ``[n_graphs, 3, K+1, K+1]`` (``[edge set, child, parent]``).

    Action ``a = (e * (K+1) + child) * (K+1) + parent`` adds ``parent -> child`` to edge
    set ``e``; action ``3 (K+1)^2`` terminates. The state space does not depend on the
    number of individuals or on the contact graph.

    Masks:
        * the initial state holds exactly the fixed edges (the contact ``Inf -> Inf``
          transmission gate); they are never an action and never removable;
        * forbidden edges (intra self-loops, self ``Inf -> Inf``, contact
          ``Inf -> feature``) are never available;
        * the intra-slice set stays acyclic: the reflexive transitive closure
          ``path[x, y]`` (a directed path ``x -> ... -> y`` exists) is updated
          incrementally as in DAG-GFlowNet, and ``parent -> child`` is masked whenever
          ``path[child, parent]``. Inter-slice sets are otherwise unconstrained.
    """

    def __init__(self, n_graphs: int, structure: EpidemicStructure, device):
        self.n_graphs = n_graphs
        self.structure = structure
        self.device = device
        self.A = structure.A
        self.fixed = structure.fixed.to(device)
        self.allowed = structure.allowed.to(device)
        self.reset()

    def reset(self):
        n, A = self.n_graphs, self.A
        self.state = self.fixed.float().expand(n, 3, A, A).clone()
        eye = torch.eye(A, dtype=torch.bool, device=self.device)
        self.closure = eye.expand(n, A, A).clone()
        self.done = torch.zeros(n, dtype=torch.bool, device=self.device)

    @classmethod
    def from_states(cls, states: torch.Tensor, structure: EpidemicStructure):
        """Environments placed at the given valid structures ``[n, 3, K+1, K+1]`` (none
        done), e.g. to get the masks of states stored in a replay buffer. The closure
        is rebuilt from the intra-slice edge set."""
        env = cls(states.shape[0], structure, states.device)
        env.state = (states > 0.5).float()
        # closure[x, y]: a path x -> ... -> y; state[INTRA, child, parent] is parent -> child
        reach = env.state[:, INTRA].transpose(1, 2) + torch.eye(
            env.A, device=states.device
        )
        env.closure = torch.linalg.matrix_power(reach, env.A) > 0
        return env

    @property
    def terminal_index(self) -> int:
        return 3 * self.A * self.A

    @property
    def forward_mask(self):
        mask = self.allowed & (self.state == 0)
        mask[:, INTRA] &= ~self.closure
        stop = ~self.done[:, None]
        return torch.cat([mask.reshape(self.n_graphs, -1), stop], dim=1).long()

    @property
    def backward_mask(self):
        removable = (self.state == 1) & ~self.fixed
        return removable.reshape(self.n_graphs, -1).long()

    def get_state(self):
        return self.state

    def get_state_input(self):
        return self.state

    def step(self, action):
        """``action``: one action per environment that is not done yet."""
        A = self.A
        full = torch.full(
            (self.n_graphs,), self.terminal_index, dtype=torch.long, device=self.device
        )
        full[~self.done] = action.to(self.device).long()
        stop = full == self.terminal_index
        self.done = self.done | stop
        g = torch.nonzero(~stop).flatten()
        a = full[g]
        e = torch.div(a, A * A, rounding_mode="floor")
        child = torch.div(a, A, rounding_mode="floor") % A
        parent = a % A
        self.state[g, e, child, parent] = 1
        # incremental transitive closure of the intra-slice edge set
        intra = e == INTRA
        g, child, parent = g[intra], child[intra], parent[intra]
        to_parent = self.closure[g, :, parent]  # x with a path x -> parent
        from_child = self.closure[g, child, :]  # y with a path child -> y
        self.closure[g] |= to_parent[:, :, None] & from_child[:, None, :]
        return self.state, self.done

    def step_random(self, p_stop: float = 0.1):
        """One uniformly random valid action per active environment (for tests)."""
        mask = self.forward_mask[~self.done].float()
        mask[:, -1] = p_stop * mask[:, :-1].sum(1).clamp(min=1.0) / (1 - p_stop)
        return self.step(mask.multinomial(1).squeeze(1))
