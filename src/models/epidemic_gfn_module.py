r"""epidemic_gfn_module.py

DynGFN for the epidemic 2TPRM (``src/datamodules/epidemic``): a joint GFlowNet over
the template structure ``G`` (stacked ``[3, K+1, K+1]`` adjacency) with a hypernetwork
``theta = h(G)``, trained towards

    R(G, theta) = P(D | G, theta, G_C, M) * P(theta | G) * P(G).

See ``docs/epidemic_extension.md``.
"""

from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from .components.epidemic import EpidemicGraphEnvs
from .components.gfn_models import MLPFlow
from .epidemic_base import EpidemicInferenceMixin
from .parallel_energy_gfn_module import ParallelEnergyGFNModule


class EpidemicDynGFNModule(EpidemicInferenceMixin, ParallelEnergyGFNModule):
    """Joint DynGFN over 2TPRM template structures.

    Batches are ``(x, y, dx, dy, GC)`` from :class:`EpidemicDataModule` (``GC`` is the
    contact graph). Nothing in the networks depends on ``N`` or on the contact graph.
    """

    def __init__(
        self,
        dm_conf,
        env_batch_size: int = 64,
        eval_batch_size: int = 500,
        uniform_backwards: bool = True,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        z_lr: float = 1e-2,
        energy_lr: float = 1e-3,
        loss_fn: str = "detailed_balance",
        alpha: float = 0.0,
        alpha_decay: float = 0.5,
        confidence: float = 0.0,
        n_steps: int = 0,
        gfn_freq: int = 1,
        energy_freq: int = 1,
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
        full_posterior_eval: bool = False,
        **kwargs,
    ) -> None:
        """
        Args:
            dm_conf: datamodule config; ``K``, ``M`` and ``test_policy`` are read from
                it (only ``test_policy="all"`` is supported).
            lr, z_lr, energy_lr: learning rates of the GFN, of ``Z`` and of the
                hypernetwork.
            loss_fn: ``"detailed_balance"`` (default) or ``"trajectory_balance"``.
            alpha, alpha_decay: a uniformly random valid action is taken with
                probability ``alpha * alpha_decay ** epoch``.
            gfn_freq, energy_freq: optimiser steps per batch for the GFN / hypernetwork.
            temperature: the data log-likelihood is divided by ``temperature ** 2``;
                1 is the true reward.
            rho_*: Bernoulli edge probabilities of ``P(G)`` per edge set.
            theta_*_mean/std, beta_*_mean/std: Gaussian prior ``P(theta | G)``. Every
                prior left at ``None`` takes the datamodule's generating value.
            hyper: only ``"per_node_mlp"`` (the existing ``PerNodeHyperMLP``).
            reward_posterior_eval: at evaluation, enumerate all structures (tiny ``K``
                only) and log the total variation between the GFN samples and the
                exact reward distribution ``R(G, h(G)) / sum``.
        """
        if hyper != "per_node_mlp":
            raise ValueError("EpidemicDynGFNModule only supports hyper='per_node_mlp'")
        # plain python hparams: omegaconf containers make the checkpoint unloadable
        # with torch>=2.6 (weights_only) when Lightning reloads the best model
        if hyper_hidden_dims is not None:
            hyper_hidden_dims = [int(d) for d in hyper_hidden_dims]
        super().__init__(
            gfn_model=None,
            energy_model=None,
            env=None,
            loss_fn=loss_fn,
            alpha=alpha,
            n_steps=n_steps,
            env_batch_size=env_batch_size,
            eval_batch_size=eval_batch_size,
            lr=lr,
            full_posterior_eval=False,
        )
        self.save_hyperparameters(logger=False)
        self.automatic_optimization = False
        self.init_epidemic(dm_conf)

        structure = self.structure
        self.gfn_model = MLPFlow(
            in_dim=structure.n_actions,
            out_dim=structure.n_actions,
            misc_out_dim=0,
            uniform_backwards=uniform_backwards,
            hidden_dim=hidden_dim,
        )
        self.energy_model = self.make_energy(hyper=True)

        def env(n_graphs, device):
            return EpidemicGraphEnvs(n_graphs, structure, device)

        self.env_constructor = env

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def log_reward(self, states, batch):
        return -self.energy_model(states, batch)

    def sample_actions(self, forward_logprob, active, TERM):
        """Sample from P_F; with probability ``alpha * alpha_decay ** epoch`` take a uniformly
        random *valid* action instead (the inherited exploration ignores masks)."""
        actions = forward_logprob.softmax(1).multinomial(1).squeeze(1)
        epsilon = self.hparams.alpha * self.hparams.alpha_decay**self.current_epoch
        if epsilon > 0:
            valid = (forward_logprob > -1e7).float()
            uniform = valid.multinomial(1).squeeze(1)
            explore = torch.rand(actions.shape, device=actions.device) < epsilon
            actions = torch.where(explore, uniform, actions)
        return actions

    def detailed_balance(self, batch: Any, batch_idx: int):
        r"""Detailed balance with every state terminal (as in DAG-GFlowNet). For each
        sampled transition ``s -> s'``:

        .. math::
            \delta = \log\frac{R(s')\,P_B(s \mid s')\,P_F(s_f \mid s)}
                              {R(s)\,P_F(s' \mid s)\,P_F(s_f \mid s')}

        and the loss is the mean Huber loss of ``delta`` over all transitions of all
        trajectories. Replaces the inherited version, which multiplies the running loss
        by ``softmax(log R)`` at every step and so nearly ignores early transitions.
        """
        self.reset_envs()
        env = self.envs
        TERM = env.terminal_index
        data = self.energy_model.data(batch)
        log_rewards = self.log_reward(env.get_state(), data)
        forward_logprob, _ = self.forward(env)
        errors = []
        while not torch.all(env.done):
            active = torch.nonzero(~env.done).flatten()
            actions = self.sample_actions(forward_logprob, ~env.done, TERM)
            moved = actions != TERM
            env.step(actions)
            if not moved.any():
                break
            idx, action = active[moved], actions[moved, None]
            new_forward, new_backward = self.forward(env)
            new_log_rewards = self.log_reward(env.get_state()[idx], data)
            previous = forward_logprob[moved]
            errors.append(
                new_log_rewards
                + new_backward.gather(1, action).squeeze(1)
                + previous[:, TERM]
                - log_rewards[idx]
                - previous.gather(1, action).squeeze(1)
                - new_forward[:, TERM]
            )
            log_rewards[idx] = new_log_rewards
            forward_logprob = new_forward
        if errors:
            errors = torch.cat(errors)
            loss = F.huber_loss(errors, torch.zeros_like(errors), delta=1.0)
        else:  # every trajectory stopped immediately
            loss = forward_logprob.sum() * 0.0
        return loss, log_rewards

    def training_step(self, batch: Any, batch_idx: int):
        gfn_opt, energy_opt = self.optimizers()

        for _ in range(self.hparams.gfn_freq):
            gfn_loss = self.gflownet_step(batch, batch_idx)["loss"]
            gfn_opt.zero_grad()
            self.manual_backward(gfn_loss)
            gfn_opt.step()

        # fit theta = h(G) on the structures the GFN just sampled
        states = self.envs.get_state().detach()
        for _ in range(self.hparams.energy_freq):
            energy_loss = self.energy_model(states, batch).mean()
            energy_opt.zero_grad()
            self.manual_backward(energy_loss)
            energy_opt.step()

        logs = {"train/gfn_loss": gfn_loss, "train/energy_loss": energy_loss}
        if self.true_state is not None:
            free = self.structure.allowed.to(states.device)
            diff = (states.mean(0) - self.true_state.to(states)).abs() * free
            logs["train/avg_shd"] = diff.sum()
        self.log_dict(logs, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        gfn_opt = torch.optim.Adam(
            [
                {"params": self.gfn_model.parameters()},
                {"params": self.Z, "lr": self.hparams.z_lr},
            ],
            lr=self.hparams.lr,
        )
        energy_opt = torch.optim.Adam(
            self.energy_model.parameters(), lr=self.hparams.energy_lr
        )
        return gfn_opt, energy_opt

    # ------------------------------------------------------------------ evaluation
    def eval_step(self, batch: Any, batch_idx: int, prefix: str):
        states = self.eval_envs.get_state()
        return self.log_posterior_eval(states, batch, batch_idx, prefix)

    def eval_epoch_end(self, outputs, prefix: str) -> None:
        pass

    # ------------------------------------------------------------------ posterior
    @torch.no_grad()
    def sample_posterior(self, n_samples: int):
        """``(states, theta, bias)`` from the approximate posterior: ``states``
        ``[n, 3, K+1, K+1]`` 0/1 from the GFN, ``theta = h(G)`` in the same layout (0
        off the parameterised edges) and ``bias`` ``[n, K+1]``."""
        states = self.sample_forward(envs=n_samples).get_state()
        theta, bias = self.energy_model.structure_model.edge_parameters(states)
        return states, theta, bias
