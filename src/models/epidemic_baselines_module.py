r"""Dyn-DiBS and Dyn-BCD for the epidemic 2TPRM.

Both target the same unnormalised posterior as :class:`EpidemicDynGFNModule`,

    R(G, theta) = P(D | G, theta, G_C, M) * P(theta | G) * P(G),

through the shared :mod:`.components.epidemic_likelihood` (same likelihood, priors,
masks, ``[3, K+1, K+1]`` states and hypernetwork ``theta = h(G)``), and differ only in
how they produce ``G``. See ``docs/epidemic_extension.md``.
"""

from typing import Any, Optional, Sequence

import torch
from pytorch_lightning import LightningModule

from .components.epidemic_graph_samplers import BcdGraphPosterior, DibsGraphParticles
from .components.kernel import RBF
from .epidemic_base import EpidemicInferenceMixin


class EpidemicBaselineModule(EpidemicInferenceMixin, LightningModule):
    """Common training / evaluation loop of the latent-graph baselines.

    Every training step scores **hard** graphs (Bernoulli samples of the edge
    probabilities, plus the fixed gate) with the shared energy at ``theta = h(G)``.
    The gradient with respect to the edge probabilities is the exact one of a product
    of Bernoullis, ``dE[f(G)] / dp_e = E[f(G | e = 1) - f(G | e = 0)]``, estimated on
    the sampled graphs by flipping every free edge once (:meth:`graph_energy`). The
    hypernetwork is trained on the sampled graphs to minimise the energy, as in DynGFN.
    """

    def __init__(
        self,
        dm_conf,
        n_ens: int = 64,
        eval_batch_size: int = 500,
        k_hidden: int = 8,
        alpha: float = 0.1,
        w_init_std: float = 0.3,
        lr: float = 5e-3,
        energy_lr: float = 1e-3,
        temperature: float = 1.0,
        rho_intra: Optional[float] = None,
        rho_self: Optional[float] = None,
        rho_contact: Optional[float] = None,
        theta_intra_mean: Optional[float] = None,
        theta_intra_std: Optional[float] = None,
        theta_self_mean: Optional[float] = None,
        theta_self_std: Optional[float] = None,
        theta_contact_mean: Optional[float] = None,
        theta_contact_std: Optional[float] = None,
        beta_feature_mean: Optional[float] = None,
        beta_feature_std: Optional[float] = None,
        beta_inf_mean: Optional[float] = None,
        beta_inf_std: Optional[float] = None,
        hyper: str = "per_node_mlp",
        hyper_hidden_dims: Optional[Sequence[int]] = None,
        reward_posterior_eval: bool = False,
        **kwargs,
    ) -> None:
        """
        Args:
            dm_conf: datamodule config; ``K``, ``M`` and ``test_policy`` are read from
                it (only ``test_policy="all"`` is supported).
            n_ens: DiBS particles / BCD Monte-Carlo graphs per step.
            k_hidden: rank of the latent graph embeddings ``Z = w v^T``.
            alpha: sigmoid scale, annealed as ``alpha * sqrt(step)``.
            w_init_std: initial std of the latent embeddings.
            lr, energy_lr: learning rates of the graph posterior and the hypernetwork.
            temperature, rho_*, theta_*, beta_*, hyper, hyper_hidden_dims,
            reward_posterior_eval: identical to ``EpidemicDynGFNModule``.
        """
        super().__init__()
        if hyper != "per_node_mlp":
            raise ValueError("only hyper='per_node_mlp' is supported")
        self.save_hyperparameters(logger=False)
        if hyper_hidden_dims is not None:  # plain ints: checkpoints stay loadable
            self.hparams["hyper_hidden_dims"] = [int(d) for d in hyper_hidden_dims]
        self.automatic_optimization = False
        self.init_epidemic(dm_conf)
        self.energy_model = self.make_energy(hyper=True)
        self.graphs = self.make_graph_posterior(self.structure)
        self._eval_states = None

    def make_graph_posterior(self, structure):
        raise NotImplementedError

    def graph_energy(self, probs, batch):
        """Sample one hard graph per row of ``probs`` ``[n, 3, K+1, K+1]``.

        Returns ``(energy, surrogate)``, both ``[n]``: the energy of the sampled graphs
        (differentiable in the hypernetwork only) and a surrogate whose gradient with
        respect to ``probs`` is ``energy(G | e = 1) - energy(G | e = 0)`` for every free
        edge ``e`` (differentiable in the graph parameters only).
        """
        graphs = self.graphs
        data = self.energy_model.data(batch)
        states = graphs.hard_states(probs.detach())
        energy = self.energy_model(states, data)
        with torch.no_grad():
            free = torch.nonzero(graphs.allowed.flatten()).flatten()
            n, F = states.shape[0], len(free)
            flat = states.reshape(n, 1, -1).repeat(1, F, 1)
            index = free.expand(n, F)[..., None]
            present = flat.gather(2, index)
            flat.scatter_(2, index, 1 - present)
            flipped = self.energy_model(flat.reshape(n * F, *states.shape[1:]), data)
            # energy with the edge minus energy without it
            diff = (flipped.reshape(n, F) - energy.detach()[:, None]) * (
                1 - 2 * present.squeeze(2)
            )
            grad = torch.zeros(n, graphs.allowed.numel(), device=diff.device)
            grad[:, free] = diff.to(grad)
        surrogate = (grad.reshape(probs.shape) * probs).sum((1, 2, 3))
        return energy, surrogate

    def inference_step(self, batch):
        """Backpropagate one step; returns ``(loss, logs)``."""
        raise NotImplementedError

    def sample_graphs(self, n_samples: int) -> torch.Tensor:
        """Hard valid structures ``[n, 3, K+1, K+1]`` from the approximate posterior."""
        raise NotImplementedError

    def configure_optimizers(self):
        return torch.optim.Adam(
            [
                {"params": self.graphs.parameters(), "lr": self.hparams.lr},
                {
                    "params": self.energy_model.parameters(),
                    "lr": self.hparams.energy_lr,
                },
            ]
        )

    # ------------------------------------------------------------------ training
    def training_step(self, batch: Any, batch_idx: int):
        opt = self.optimizers()
        opt.zero_grad()
        loss, logs = self.inference_step(batch)
        opt.step()
        self.graphs.advance()
        logs = {"train/loss": loss, **{f"train/{k}": v for k, v in logs.items()}}
        self.log_dict(logs, on_step=False, on_epoch=True, prog_bar=True)

    # ------------------------------------------------------------------ evaluation
    def on_validation_start(self):
        self._eval_states = self.sample_graphs(self.hparams.eval_batch_size)

    def on_test_start(self):
        self._eval_states = self.sample_graphs(self.hparams.eval_batch_size)

    def validation_step(self, batch: Any, batch_idx: int):
        return self.log_posterior_eval(self._eval_states, batch, batch_idx, "val")

    def test_step(self, batch: Any, batch_idx: int):
        return self.log_posterior_eval(self._eval_states, batch, batch_idx, "test")

    # ------------------------------------------------------------------ posterior
    @torch.no_grad()
    def sample_posterior(self, n_samples: int):
        """``(states, theta, bias)``, the interface shared with DynGFN: ``states``
        ``[n, 3, K+1, K+1]`` 0/1, ``theta = h(G)`` in the same layout (0 off the
        parameterised edges) and ``bias`` ``[n, K+1]``."""
        states = self.sample_graphs(n_samples)
        theta, bias = self.energy_model.structure_model.edge_parameters(states)
        return states, theta, bias


class EpidemicDynDiBSModule(EpidemicBaselineModule):
    """Dyn-DiBS: SVGD over ``n_ens`` particles of latent graphs, with the acyclicity
    penalty on the intra-slice edge set only. Posterior samples whose intra-slice edge
    set is still cyclic are repaired (lowest-probability edge of each cycle removed).
    """

    def __init__(
        self,
        dm_conf,
        svgd_gamma: float = -1.0,
        acyclic_beta: float = 1.0,
        **kwargs,
    ) -> None:
        """
        Args:
            svgd_gamma: RBF kernel bandwidth of SVGD (``-1``: median heuristic).
            acyclic_beta: weight of the intra-slice acyclicity penalty, annealed as
                ``acyclic_beta * sqrt(step)``.
        """
        super().__init__(dm_conf=dm_conf, **kwargs)
        self.cyclic_fraction = torch.zeros(())

    def make_graph_posterior(self, structure):
        hp = self.hparams
        return DibsGraphParticles(
            structure, hp.n_ens, hp.k_hidden, hp.alpha, hp.w_init_std
        )

    def inference_step(self, batch):
        n = self.hparams.n_ens
        Z = self.graphs.Z()
        probs = self.graphs.edge_probs(Z)
        energy, surrogate = self.graph_energy(probs, batch)
        penalty = self.graphs.intra_penalty(probs)
        beta_t = self.hparams.acyclic_beta * float(self.graphs.t) ** 0.5
        loss = energy + beta_t * penalty  # [n]: -log p~ of every particle
        # particles get d(surrogate + penalty), the hypernetwork d(energy)
        self.manual_backward((loss + surrogate).sum(), retain_graph=True)

        # SVGD on the particles: kernel-smoothed gradients plus repulsion
        feats = Z.reshape(n, -1)
        kernel = RBF(sigma=self.hparams.svgd_gamma)(feats, feats.detach())
        particles = [self.graphs.latent.w, self.graphs.latent.v]
        repulsion = torch.autograd.grad(kernel.sum(), particles)
        kernel = kernel.detach()
        for param, rep in zip(particles, repulsion):
            grad = (kernel @ param.grad.reshape(n, -1) + rep.reshape(n, -1)) / n
            param.grad = grad.reshape(param.shape)
        for param in self.energy_model.parameters():  # shared: mean gradient
            if param.grad is not None:
                param.grad /= n
        logs = {"energy": energy.mean().detach(), "acyclicity": penalty.mean().detach()}
        return loss.mean().detach(), logs

    @torch.no_grad()
    def sample_graphs(self, n_samples: int):
        states, _, self.cyclic_fraction = self.graphs.sample_hard(n_samples)
        return states

    def log_posterior_eval(self, states, batch, batch_idx, prefix):
        if batch_idx == 0:  # share of the samples that needed a repair
            self.log(f"{prefix}/cyclic_fraction", self.cyclic_fraction, on_epoch=True)
        return super().log_posterior_eval(states, batch, batch_idx, prefix)


class EpidemicDynBCDModule(EpidemicBaselineModule):
    """Dyn-BCD: variational inference with reparameterised latent graphs; the
    intra-slice edge set uses the ordering parameterisation ``P L P^T``
    (Gumbel-Sinkhorn + Hungarian, straight-through), so it is acyclic by construction.
    """

    def __init__(
        self,
        dm_conf,
        kl_reg: float = 0.01,
        sinkhorn_tau: float = 0.5,
        sinkhorn_iters: int = 20,
        **kwargs,
    ) -> None:
        """
        Args:
            kl_reg: weight of the KL term of the latent graph embeddings.
            sinkhorn_tau, sinkhorn_iters: Gumbel-Sinkhorn temperature / iterations.
        """
        super().__init__(dm_conf=dm_conf, **kwargs)

    def make_graph_posterior(self, structure):
        hp = self.hparams
        return BcdGraphPosterior(
            structure,
            hp.k_hidden,
            hp.alpha,
            hp.w_init_std,
            hp.sinkhorn_tau,
            hp.sinkhorn_iters,
        )

    def inference_step(self, batch):
        probs = self.graphs.sample_probs(self.hparams.n_ens)
        energy, surrogate = self.graph_energy(probs, batch)
        energy, kl = energy.mean(), self.graphs.kl()
        # the energy already holds log P(theta | G) and log P(G)
        loss = energy + self.hparams.kl_reg * kl
        self.manual_backward(loss + surrogate.mean())
        return loss.detach(), {"energy": energy.detach(), "kl": kl.detach()}

    @torch.no_grad()
    def sample_graphs(self, n_samples: int):
        return self.graphs.sample_hard(n_samples)
