"""Forward policy of JSP-GFN for the epidemic 2TPRM (ports of
``dag_gflownet/utils/gflownet.py::log_policy`` / ``uniform_log_policy`` and of
``dag_gflownet/nets/gnn/gflownet.py``).

One network returns, for every graph ``G`` ``[n, 3, K+1, K+1]``:

* ``log_pi`` ``[n, 3 (K+1)^2 + 1]``: log-probabilities of the edge actions (action
  index of :class:`EpidemicGraphEnvs`) and, last, of the stop action;
* the Gaussian ``P_F(theta | G)`` used once the stop action is taken.
"""

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .theta_head import MaskedGaussian, make_theta_head, parameter_mask

MASKED_VALUE = -float("inf")


def log_policy(logits, stop, masks):
    """``logits [n, n_actions]``, ``stop [n, 1]``, ``masks [n, n_actions]`` (1 = valid
    edge action) -> ``[n, n_actions + 1]`` log-probabilities, stop last:
    ``P(stop) = sigmoid(stop)`` and the edges share ``1 - P(stop)`` by a masked softmax.
    Without any valid edge the stop action has probability 1."""
    masks = masks.reshape(logits.shape).bool()
    masked_logits = logits.masked_fill(~masks, MASKED_VALUE)
    can_continue = masks.any(-1, keepdim=True)
    # JAX: rows without a valid edge would give NaN in the softmax (and in its
    # gradient); they are replaced before the softmax instead of after it
    safe_logits = torch.where(can_continue, masked_logits, torch.zeros_like(logits))
    logp_continue = F.logsigmoid(-stop) + F.log_softmax(safe_logits, dim=-1)
    logp_continue = torch.where(
        can_continue & masks, logp_continue, torch.full_like(logits, MASKED_VALUE)
    )
    logp_stop = F.logsigmoid(stop) * can_continue
    return torch.cat([logp_continue, logp_stop], dim=-1)


def uniform_log_policy(masks):
    """Uniform over the valid edge actions and the stop action, ``[n, n_actions + 1]``."""
    masks = masks.reshape(masks.shape[0], -1).bool()
    logp_stop = -torch.log1p(masks.sum(-1, keepdim=True).float())
    logp_continue = logp_stop.expand(masks.shape).masked_fill(~masks, MASKED_VALUE)
    return torch.cat([logp_continue, logp_stop], dim=-1)


def mlp(dims: Sequence[int], activate_final: bool = False) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or activate_final:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MLPBackbone(nn.Module):
    """JAX: not in the reference. An MLP on the flattened state, like the ``MLPFlow``
    of DynGFN-hypernet; the template has only ``K+1`` nodes. Returns edge logits
    ``[n, 3 (K+1)^2]``, node features ``[n, K+1, H]`` and global features ``[n, H]``.

    The features of node ``c`` are an MLP of its own parent indicators over the three
    edge sets (what the hypernetwork of DynGFN-hypernet sees) and of its identity, so
    that the parameter head can condition directly on the parent set of ``c``.
    """

    def __init__(self, A: int, hidden_dim: int = 128):
        super().__init__()
        self.A, self.hidden_dim = A, hidden_dim
        self.rep = mlp([3 * A * A, hidden_dim, hidden_dim, hidden_dim], True)
        self.logits = nn.Linear(hidden_dim, 3 * A * A)
        self.nodes = mlp([4 * A, hidden_dim, hidden_dim], True)

    def forward(self, states):
        n, A = states.shape[0], self.A
        features = self.rep(states.reshape(n, -1))
        rows = states.permute(0, 2, 1, 3).reshape(n, A, 3 * A)  # parents of each child
        identity = torch.eye(A, dtype=states.dtype, device=states.device)
        nodes = self.nodes(torch.cat([rows, identity.expand(n, A, A)], dim=-1))
        return self.logits(features), nodes, features


class GNNBackbone(nn.Module):
    """Port of the reference network: node / edge embeddings, one graph-network
    block (edge, node and global updates with sum aggregation), multi-head
    self-attention over the nodes, layer normalisation, then
    ``logits = senders . receivers``.

    JAX deviations, all because the state is a stack of three edge sets over the same
    ``K+1`` attributes instead of one adjacency matrix:

    * dense tensors ``[n, 3, K+1, K+1, H]`` replace the ``jraph`` edge lists;
    * one edge embedding per edge set (the reference has a single one);
    * one ``senders`` / ``receivers`` pair per edge set, giving logits
      ``[n, 3, child, parent]``;
    * ``torch.nn.MultiheadAttention`` (4 heads) replaces ``hk.MultiHeadAttention``.
    """

    def __init__(self, A: int, hidden_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.A, H = A, hidden_dim
        self.node_embed = nn.Embedding(A, H)
        self.edge_embed = nn.Parameter(torch.randn(3, H) * 0.1)
        self.edge_fn = mlp([4 * H, H, H])  # edge, sender, receiver, global
        self.node_fn = mlp([4 * H, H, H])  # node, sent edges, received edges, global
        self.global_fn = mlp([3 * H, H, H])  # nodes, edges, global
        self.projection = nn.Linear(H, 3 * H)
        self.attention = nn.MultiheadAttention(H, num_heads, batch_first=True)
        self.node_norm, self.global_norm = nn.LayerNorm(H), nn.LayerNorm(H)
        self.senders = nn.ModuleList(mlp([H, H, H]) for _ in range(3))
        self.receivers = nn.ModuleList(mlp([H, H, H]) for _ in range(3))

    def forward(self, states):
        n, A = states.shape[0], self.A
        adjacency = states[..., None]  # [n, 3, child, parent, 1]
        nodes = self.node_embed.weight[None].expand(n, A, -1)
        globals_ = nodes.new_zeros(n, nodes.shape[-1])
        H = nodes.shape[-1]
        shape = (n, 3, A, A, H)
        edges = self.edge_embed[None, :, None, None, :].expand(shape)
        sender = nodes[:, None, None, :, :].expand(shape)  # the parent
        receiver = nodes[:, None, :, None, :].expand(shape)  # the child
        glob = globals_[:, None, None, None, :].expand(shape)
        edges = self.edge_fn(torch.cat([edges, sender, receiver, glob], -1)) * adjacency
        sent = edges.sum((1, 2))  # per parent
        received = edges.sum((1, 3))  # per child
        nodes = self.node_fn(
            torch.cat([nodes, sent, received, globals_[:, None].expand_as(nodes)], -1)
        )
        globals_ = self.global_fn(
            torch.cat([nodes.sum(1), edges.sum((1, 2, 3)), globals_], -1)
        )
        queries, keys, values = self.projection(nodes).chunk(3, dim=-1)
        nodes, _ = self.attention(queries, keys, values, need_weights=False)
        nodes, globals_ = self.node_norm(nodes), self.global_norm(globals_)
        logits = torch.stack(
            [
                recv(nodes) @ send(nodes).transpose(1, 2)  # [n, child, parent]
                for send, recv in zip(self.senders, self.receivers)
            ],
            dim=1,
        )
        return logits.reshape(n, -1), nodes, globals_


class JSPNetwork(nn.Module):
    """The single network of JSP-GFN: edge policy, stop action and ``P_F(theta | G)``.

    Args:
        structure: the shared :class:`EpidemicStructure` (for the parameter masks).
        backbone: ``"mlp"`` or ``"gnn"``.
        theta_head: ``"full"`` or ``"diag"``.
    """

    def __init__(
        self,
        structure,
        backbone: str = "mlp",
        hidden_dim: int = 128,
        theta_head: str = "full",
        theta_hidden_dims: Sequence[int] = (128,),
    ):
        super().__init__()
        backbones = {"mlp": MLPBackbone, "gnn": GNNBackbone}
        if backbone not in backbones:
            raise ValueError(f"backbone must be one of {sorted(backbones)}")
        self.backbone = backbones[backbone](structure.A, hidden_dim)
        self.stop = mlp([hidden_dim, hidden_dim, 1])
        self.theta_head = make_theta_head(
            theta_head, structure.A, hidden_dim, theta_hidden_dims
        )
        self.register_buffer("allowed", structure.allowed.float(), persistent=False)

    def forward(self, states, masks, normalization: float = 1.0, n_obs: float = 1.0):
        """``states [n, 3, K+1, K+1]``, ``masks [n, 3 (K+1)^2]`` (valid edge actions).
        As in the reference, the logits are multiplied by ``normalization`` before the
        policy is formed. ``n_obs`` sets the units of the Gaussian head. Returns
        ``(log_pi, MaskedGaussian)``."""
        states = states.to(self.allowed)
        logits, nodes, globals_ = self.backbone(states)
        stop = self.stop(globals_)
        log_pi = log_policy(logits * normalization, stop * normalization, masks)
        mask = parameter_mask(states, self.allowed)
        dist: MaskedGaussian = self.theta_head(nodes, globals_, mask, n_obs)
        return log_pi, dist
