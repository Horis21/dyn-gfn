"""Gaussian heads ``P_F(theta | G)`` of JSP-GFN for the epidemic 2TPRM (ports of
``dag_gflownet/models/lingauss_diag.py`` and ``lingauss_full.py``).

Parameters are grouped by child attribute ``c``: the vector
``phi_c = (theta[intra, c, :], theta[self, c, :], theta[contact, c, :], beta_c)`` of
size ``D = 3 (K+1) + 1``. A parameter exists only for a present parameterised edge
(``G * allowed``; the fixed gate and forbidden entries never have one) and for every
bias. Masked parameters are exactly 0 and take no part in the density.
"""

import math
from typing import NamedTuple, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

_LOG_2PI = math.log(2 * math.pi)


def parameter_mask(states: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """``[n, K+1, D]`` 0/1: existing parameters of every child."""
    n, _, A, _ = states.shape
    edges = (states * allowed).permute(0, 2, 1, 3).reshape(n, A, 3 * A)
    return torch.cat([edges, edges.new_ones(n, A, 1)], dim=-1)


def split_parameters(phi: torch.Tensor):
    """``phi [..., K+1, D]`` -> ``(theta [..., 3, K+1, K+1], bias [..., K+1])`` in the
    layout of the shared likelihood."""
    A = phi.shape[-2]
    theta = phi[..., : 3 * A].reshape(*phi.shape[:-1], 3, A)
    return theta.transpose(-3, -2), phi[..., -1]


def join_parameters(theta: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`split_parameters`."""
    A = bias.shape[-1]
    edges = theta.transpose(-3, -2).reshape(*bias.shape, 3 * A)
    return torch.cat([edges, bias[..., None]], dim=-1)


class MaskedGaussian(NamedTuple):
    """``loc [n, K+1, D]``, ``mask [n, K+1, D]`` and either ``scale [n, K+1, D]``
    (diagonal) or ``precision_triu [n, K+1, D, D]`` (full: upper-triangular ``U`` with
    precision ``U^T U``)."""

    loc: torch.Tensor
    mask: torch.Tensor
    scale: Optional[torch.Tensor] = None
    precision_triu: Optional[torch.Tensor] = None

    def sample(self, num_samples: int) -> torch.Tensor:
        """Reparameterised samples ``[n, S, K+1, D]``, 0 on masked entries."""
        eps = torch.randn(
            self.loc.shape[0],
            num_samples,
            *self.loc.shape[1:],
            dtype=self.loc.dtype,
            device=self.loc.device,
        )
        if self.scale is not None:
            samples = self.loc[:, None] + eps * self.scale[:, None]
        else:  # x = loc + U^{-1} eps
            U = self.precision_triu[:, None].expand(-1, num_samples, -1, -1, -1)
            solved = torch.linalg.solve_triangular(U, eps[..., None], upper=True)
            samples = self.loc[:, None] + solved[..., 0]
        return samples * self.mask[:, None]

    def log_prob(self, phi: torch.Tensor) -> torch.Tensor:
        """``[n, S]``: log-density of ``phi [n, S, K+1, D]``, summed over children."""
        mask, loc = self.mask[:, None], self.loc[:, None]
        if self.scale is not None:
            diff = (phi - loc) / self.scale[:, None]
            log_scale = torch.log(self.scale[:, None])
            log_prob = -0.5 * (mask * (diff**2 + _LOG_2PI + 2 * log_scale)).sum(-1)
        else:
            diff = (phi - loc) * mask
            normalized = (self.precision_triu[:, None] @ diff[..., None])[..., 0]
            diag = torch.diagonal(self.precision_triu, dim1=-2, dim2=-1)
            log_det = -2.0 * torch.log(diag).sum(-1)[:, None]  # of the covariance
            norm = mask.sum(-1) * _LOG_2PI
            log_prob = -0.5 * (norm + log_det + (normalized**2).sum(-1))
        return log_prob.sum(-1)

    def mean(self) -> torch.Tensor:
        return self.loc * self.mask


class GaussianHead(nn.Module):
    """Common part: an MLP on ``[child features, global features]``.

    JAX: the reference feeds GNN node features (and globals, in the diagonal model);
    here the features come from either backbone of :mod:`.policy`.

    JAX: ``n_obs`` (the number of observations of every child in ``D``) is not in the
    reference. The posterior precision grows linearly with it, so the heads output the
    precision factor in units of ``sqrt(n_obs)`` (the scale in units of
    ``1 / sqrt(n_obs)``); with ``n_obs = 1`` they are exactly the reference heads.
    """

    def __init__(self, A: int, feature_dim: int, hidden_dims: Sequence[int], n_out):
        super().__init__()
        self.A, self.D = A, 3 * A + 1
        dims = [2 * feature_dim, *hidden_dims]
        layers = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dims[-1], n_out)

    def raw(self, node_features, global_features):
        inputs = torch.cat(
            [node_features, global_features[:, None].expand_as(node_features)], dim=-1
        )
        return self.out(self.mlp(inputs))


class DiagGaussianHead(GaussianHead):
    """Independent Gaussian per parameter (``LingaussDiagModel.posterior_parameters``).
    As in the reference the last layer starts at zero: ``loc = 0``,
    ``scale = softplus(0)``."""

    def __init__(self, A: int, feature_dim: int, hidden_dims: Sequence[int] = (128,)):
        super().__init__(A, feature_dim, hidden_dims, 2 * (3 * A + 1))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, node_features, global_features, mask, n_obs=1.0):
        loc, scale = self.raw(node_features, global_features).chunk(2, dim=-1)
        # JAX: a small floor keeps log(scale) finite; the reference has none. The
        # division by sqrt(n_obs) is not in the reference either (see GaussianHead)
        scale = (F.softplus(scale * mask) + 1e-6) / math.sqrt(n_obs)
        return MaskedGaussian(loc=loc * mask, mask=mask, scale=scale)


class FullGaussianHead(GaussianHead):
    """One full-covariance Gaussian per child over its existing parameters
    (``LingaussFullModel.posterior_parameters``), parameterised by the upper-triangular
    factor ``U`` of the precision ``U^T U``.

    JAX: masked diagonal entries of ``U`` are 1 (the reference uses the prior scale,
    which is 1 by default), so masked parameters add nothing to the density. The last
    layer starts at zero as in the diagonal head (the reference uses the default
    initialisation here): ``loc = 0``, ``U = softplus(0) * I``.
    """

    def __init__(self, A: int, feature_dim: int, hidden_dims: Sequence[int] = (128,)):
        D = 3 * A + 1
        super().__init__(A, feature_dim, hidden_dims, 2 * D + D * (D - 1) // 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        rows, cols = torch.triu_indices(D, D, offset=1)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

    def forward(self, node_features, global_features, mask, n_obs=1.0):
        D = self.D
        raw, unit = self.raw(node_features, global_features), math.sqrt(n_obs)
        loc = raw[..., :D]
        diag = (F.softplus(raw[..., D : 2 * D]) + 1e-6) * unit
        off = raw[..., 2 * D :] * unit
        diag = torch.where(mask > 0, diag, torch.ones_like(diag))
        U = torch.diag_embed(diag)
        pair = mask[..., self.rows] * mask[..., self.cols]
        U = U.index_put(
            (
                torch.arange(U.shape[0], device=U.device)[:, None, None],
                torch.arange(U.shape[1], device=U.device)[None, :, None],
                self.rows[None, None, :],
                self.cols[None, None, :],
            ),
            off * pair,
        )
        return MaskedGaussian(loc=loc * mask, mask=mask, precision_triu=U)


def make_theta_head(kind: str, A: int, feature_dim: int, hidden_dims) -> GaussianHead:
    heads = {"diag": DiagGaussianHead, "full": FullGaussianHead}
    if kind not in heads:
        raise ValueError(f"theta_head must be one of {sorted(heads)}, got {kind!r}")
    return heads[kind](A, feature_dim, tuple(hidden_dims))
