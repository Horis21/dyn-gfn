r"""DynGFN-JSP: joint inference of structure and parameters of the epidemic 2TPRM with
a single GFlowNet (PyTorch port of JSP-GFN, Deleu et al. 2023,
https://github.com/tristandeleu/jax-jsp-gfn).

The GFlowNet builds the template ``G`` edge by edge, and on the stop action samples
``theta ~ P_F(theta | G)`` from the same network, so that terminal states are pairs
``(G, theta)`` with

    R(G, theta) = P(D | G, theta, G_C, M) * P(theta | G) * P(G).

The reward, the state representation, the masks and the evaluation are the ones of
DynGFN-hypernet (:class:`EpidemicDynGFNModule`), which this module does not touch.
Comments starting with ``JAX:`` mark deviations from the reference implementation.
"""

from typing import Any, NamedTuple, Optional, Sequence, Union

import torch
from pytorch_lightning import LightningModule

from .components.epidemic import EpidemicGraphEnvs
from .components.jsp import (
    JSPNetwork,
    ReplayBuffer,
    sub_trajectory_balance_loss,
    uniform_log_policy,
)
from .components.jsp.theta_head import MaskedGaussian, split_parameters
from .epidemic_base import EpidemicInferenceMixin

EXPLORATION = ("on_policy", "replay")


class GFNState(NamedTuple):
    """What the loss needs at a batch of graphs (``GFNState`` of the reference)."""

    log_pi: torch.Tensor  # [n, n_actions + 1]
    log_p_theta: torch.Tensor  # [n, S], samples detached
    scores: torch.Tensor  # [n, S], log R(G, theta)
    diffs: torch.Tensor  # [n], squared norm of d/dtheta [log R - log P_F(theta | G)]
    dist: MaskedGaussian


class EpidemicDynGFNJSPModule(EpidemicInferenceMixin, LightningModule):
    """JSP-GFN over 2TPRM template structures and their parameters.

    Batches are ``(x, y, dx, dy, GC)`` from :class:`EpidemicDataModule`. Nothing in the
    network depends on ``N`` or on the contact graph.
    """

    def __init__(
        self,
        dm_conf,
        backbone: str = "mlp",
        hidden_dim: int = 128,
        theta_head: str = "full",
        theta_hidden_dims: Sequence[int] = (128,),
        num_theta_samples: int = 1,
        exploration: str = "on_policy",
        env_batch_size: int = 64,
        alpha: float = 0.0,
        alpha_decay: float = 0.5,
        replay_capacity: int = 100000,
        replay_batch_size: int = 128,
        prefill: int = 100,
        min_exploration: float = 0.1,
        exploration_steps: int = 1000,
        steps_per_batch: int = 1,
        transition_chunk_size: int = 256,
        lr: float = 1e-3,
        lr_decay: float = 1.0,
        grad_clip: Optional[float] = None,
        delta: float = 1.0,
        normalization: Union[float, str] = 1.0,
        logit_scale: Union[float, str, None] = None,
        diff_weight: float = 0.5,
        density_gradient: bool = True,
        eval_batch_size: int = 500,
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
        **kwargs,
    ) -> None:
        """
        Args:
            dm_conf: datamodule config; ``K``, ``M`` and ``test_policy`` are read from
                it (only ``test_policy="all"`` is supported).
            backbone: ``"mlp"`` (flattened state, as DynGFN-hypernet) or ``"gnn"``
                (graph network + self-attention, as the reference).
            theta_head: ``"full"`` (one full-covariance Gaussian per child attribute)
                or ``"diag"``.
            num_theta_samples: samples of ``theta`` per graph in the loss.
            exploration: ``"on_policy"``: every step rolls out ``env_batch_size`` fresh
                trajectories and trains on all their transitions; a uniformly random
                valid action is taken with probability ``alpha * alpha_decay ** epoch``
                (as DynGFN-hypernet). ``"replay"``: the scheme of the reference, see
                the ``replay_*`` arguments.
            replay_capacity, replay_batch_size, prefill, min_exploration,
            exploration_steps: replay mode. ``env_batch_size`` persistent environments
                take one action per step and the transitions go to a buffer; ``prefill``
                steps with the uniform policy fill it first. The probability of acting
                uniformly decays linearly from 1 to ``min_exploration`` over
                ``exploration_steps`` steps.
            steps_per_batch: optimiser steps per data batch.
            transition_chunk_size: transitions per backward pass; the gradient of a
                step is accumulated over chunks of this size (memory only).
            lr_decay: the learning rate is multiplied by it after every epoch (not
                in the reference, which keeps it constant).
            grad_clip: if set, the gradient norm is clipped to it (not in the
                reference).
            delta: Huber threshold.
            normalization: the balance error is divided by it before the Huber loss; a
                number, or ``"dataset"`` for ``n_obs``, the number of
                individual-transitions in ``D`` (what the reference does).
            logit_scale: the edge and stop logits are multiplied by it; a number,
                ``"dataset"`` (``n_obs``), ``"sqrt_dataset"`` (``sqrt(n_obs)``), or
                ``None`` for the value of ``normalization`` (the reference uses one
                constant for both).
            diff_weight: weight of the differential (length-2) penalty; 0.5 in the
                reference.
            temperature, rho_*, theta_*, beta_*: the shared reward, identical to
                ``EpidemicDynGFNModule``.
        """
        super().__init__()
        if exploration not in EXPLORATION:
            raise ValueError(f"exploration must be one of {EXPLORATION}")
        self.save_hyperparameters(logger=False)
        self.hparams["theta_hidden_dims"] = [int(d) for d in theta_hidden_dims]
        self.automatic_optimization = False
        self.init_epidemic(dm_conf)
        # explicit (G, theta): the shared likelihood without the hypernetwork
        self.energy_model = self.make_energy(hyper=False)
        self.network = JSPNetwork(
            self.structure,
            backbone=backbone,
            hidden_dim=hidden_dim,
            theta_head=theta_head,
            theta_hidden_dims=self.hparams.theta_hidden_dims,
        )
        # observations of every child attribute in D; 0 until the data is known
        self.register_buffer("data_size", torch.zeros(()))
        self.replay: Optional[ReplayBuffer] = None
        self._replay_states = None
        self._iteration = 0
        self._eval = None

    # ---------------------------------------------------------------- helpers
    def masks(self, states):
        """Valid edge actions ``[n, 3 (K+1)^2]`` of ``states``, from the shared
        environment (fixed / forbidden edges, intra-slice acyclicity)."""
        env = EpidemicGraphEnvs.from_states(states, self.structure)
        return env.forward_mask[:, :-1]

    def set_data_size(self, batch):
        """Fix ``n_obs``, the observations of every child attribute in ``D``
        (individual-transitions), from the first batch seen. It is stored in the
        ``state_dict`` because the policy and the Gaussian head are expressed in its
        units."""
        if self.data_size == 0:
            data = self.energy_model.data(batch)
            transitions = self.energy_model.n_transitions or data.B
            self.data_size.fill_(float(transitions * data.N))

    @property
    def n_obs(self) -> float:
        return max(float(self.data_size), 1.0)

    @property
    def normalization(self) -> float:
        value = self.hparams.normalization
        return self.n_obs if value == "dataset" else float(value)

    def forward(self, states):
        """``(log_pi, P_F(theta | G))`` of the structures ``states``."""
        return self.network(states, self.masks(states), self.logit_scale, self.n_obs)

    @property
    def logit_scale(self) -> float:
        value = self.hparams.logit_scale
        if value is None:
            return self.normalization
        if value == "sqrt_dataset":
            return self.n_obs**0.5
        return self.n_obs if value == "dataset" else float(value)

    def log_reward(self, states, phi, data):
        """``log R(G, theta)`` ``[n, S]`` for ``phi [n, S, K+1, D]``."""
        n, S = phi.shape[:2]
        theta, bias = split_parameters(phi.reshape(n * S, *phi.shape[2:]))
        flat = states.repeat_interleave(S, dim=0)
        return -self.energy_model.energy_from(flat, theta, bias, data).reshape(n, S)

    def get_state(self, states, data, num_samples: int) -> GFNState:
        """Port of ``DAGGFlowNet.get_state``."""
        n_obs = self.n_obs
        log_pi, dist = self(states)
        phi = dist.sample(num_samples)  # reparameterised
        scores = self.log_reward(states, phi, data)
        # d/dtheta [log R(G, theta) - log P_F(theta | G)]: zero for all theta iff the
        # sub-trajectory G -> (G, theta) -> s_f is balanced
        (grads,) = torch.autograd.grad(
            (scores - dist.log_prob(phi)).sum(), phi, create_graph=True
        )
        n_params = dist.mask.sum((1, 2))
        # JAX: also divided by n_obs. The squared gradient grows linearly with the
        # data size, the balance error does not; the reference leaves it unscaled
        diffs = (grads**2).sum((1, 2, 3)) / (num_samples * n_params * n_obs)
        # the density term; the samples are detached so that it carries information
        # about sub-trajectories of length 2 only through the distribution parameters
        log_p_theta = dist.log_prob(phi.detach())
        if not self.hparams.density_gradient:
            log_p_theta = log_p_theta.detach()
        return GFNState(log_pi, log_p_theta, scores, diffs, dist)

    def loss(self, states, actions, next_states, batch):
        """Port of ``DAGGFlowNet.loss`` for transitions ``states -> next_states``.

        JAX: no target network (``update_target_every`` is 0 by default there), and the
        data batch comes from the Lightning dataloader instead of being subsampled
        inside the loss; the likelihood is scaled to ``D`` by the shared module.
        """
        self.set_data_size(batch)
        data = self.energy_model.data(batch)
        S = self.hparams.num_theta_samples
        state_t = self.get_state(states, data, S)
        state_tp1 = self.get_state(next_states, data, S)
        log_pF = state_t.log_pi.gather(1, actions[:, None]).squeeze(1)
        # uniform backward policy over the removable (free) edges of G'
        removable = (next_states * self.network.allowed).sum((1, 2, 3))
        log_pB = -torch.log(removable)
        subtb, error = sub_trajectory_balance_loss(
            log_pF,
            log_pB,
            state_t.log_pi[:, -1],
            state_tp1.log_pi[:, -1],
            state_t.log_p_theta,
            state_tp1.log_p_theta,
            state_t.scores,
            state_tp1.scores,
            normalization=self.normalization,
            delta=self.hparams.delta,
        )
        diffs = state_t.diffs + state_tp1.diffs
        loss = (subtb + self.hparams.diff_weight * diffs).mean()
        logs = {
            "subtb": subtb.mean().detach(),
            "diffs": diffs.mean().detach(),
            "error": error.abs().mean().detach(),
            "log_p_theta": state_t.log_p_theta.mean().detach(),
        }
        return loss, logs

    # ------------------------------------------------------------- collection
    @torch.no_grad()
    def act(self, states, explore_prob: float):
        """One action per graph: the policy, or with probability ``explore_prob`` the
        uniform policy over valid actions (port of ``DAGGFlowNet.act``)."""
        log_pi, _ = self(states)
        if explore_prob > 0:
            masks = self.masks(states)
            explore = torch.rand(len(states), 1, device=states.device) < explore_prob
            log_pi = torch.where(explore, uniform_log_policy(masks), log_pi)
        return log_pi.exp().multinomial(1).squeeze(1)

    @torch.no_grad()
    def rollout(self, n_graphs: int, explore_prob: float = 0.0, record: bool = False):
        """Complete trajectories from the initial state. Returns the terminal graphs
        and, with ``record``, all transitions ``(states, actions, next_states)``."""
        env = EpidemicGraphEnvs(n_graphs, self.structure, self.device)
        TERM = env.terminal_index
        transitions = []
        while not env.done.all():
            active = torch.nonzero(~env.done).flatten()
            states = env.state[active].clone()
            actions = self.act(states, explore_prob)
            env.step(actions)
            moved = actions != TERM
            if record and moved.any():
                idx = active[moved]
                transitions.append((states[moved], actions[moved], env.state[idx]))
        if not record:
            return env.state
        if not transitions:
            return env.state, None
        return env.state, tuple(torch.cat(parts) for parts in zip(*transitions))

    def exploration_probability(self) -> float:
        hp = self.hparams
        if hp.exploration == "on_policy":
            return hp.alpha * hp.alpha_decay**self.current_epoch
        # JAX: epsilon (the probability of following the policy) goes linearly from 0
        # to 1 - min_exploration over num_iterations // 2 steps after the prefill;
        # here over `exploration_steps` steps
        progress = min(self._iteration / max(hp.exploration_steps, 1), 1.0)
        return 1.0 - (1.0 - hp.min_exploration) * progress

    @torch.no_grad()
    def replay_step(self, explore_prob: float):
        """One action in every persistent environment; the edge transitions go to the
        buffer and environments that stopped restart from the initial state."""
        n, structure = self.hparams.env_batch_size, self.structure
        initial = structure.fixed.float().to(self.device)
        if self._replay_states is None:
            self.replay = ReplayBuffer(self.hparams.replay_capacity, initial.shape)
            self._replay_states = initial.expand(n, -1, -1, -1).clone()
        states = self._replay_states
        env = EpidemicGraphEnvs.from_states(states, structure)
        actions = self.act(states, explore_prob)
        env.step(actions)
        moved = actions != env.terminal_index
        self.replay.add(states[moved], actions[moved], env.state[moved])
        self._replay_states = torch.where(
            moved[:, None, None, None], env.state, initial.expand_as(states)
        )

    def collect(self):
        """Transitions ``(states, actions, next_states)`` to train on, or ``None``."""
        explore_prob = self.exploration_probability()
        if self.hparams.exploration == "on_policy":
            return self.rollout(self.hparams.env_batch_size, explore_prob, True)[1]
        if self.replay is None:
            for _ in range(self.hparams.prefill):
                self.replay_step(1.0)
        self.replay_step(explore_prob)
        if len(self.replay) == 0:
            return None
        return self.replay.sample(self.hparams.replay_batch_size, self.device)

    # ------------------------------------------------------------------ training
    def training_step(self, batch: Any, batch_idx: int):
        opt = self.optimizers()
        self.set_data_size(batch)
        logs = {}
        for _ in range(self.hparams.steps_per_batch):
            transitions = self.collect()
            self._iteration += 1
            if transitions is None:  # every trajectory stopped at the initial state
                continue
            # the mean loss over all transitions, accumulated chunk by chunk so that
            # the memory does not grow with the number of collected transitions
            opt.zero_grad()
            n, loss, logs = len(transitions[0]), 0.0, {}
            for idx in torch.arange(n, device=self.device).split(
                self.hparams.transition_chunk_size
            ):
                part, part_logs = self.loss(*(t[idx] for t in transitions), batch)
                weight = len(idx) / n
                self.manual_backward(part * weight)
                loss = loss + part.detach() * weight
                for key, value in part_logs.items():
                    logs[key] = logs.get(key, 0.0) + value * weight
            # JAX: optax.zero_nans() in the reference
            for param in self.network.parameters():
                if param.grad is not None:
                    torch.nan_to_num_(param.grad, nan=0.0, posinf=0.0, neginf=0.0)
            if self.hparams.grad_clip:
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(), self.hparams.grad_clip
                )
            opt.step()
            logs = {
                "train/loss": loss,
                **{f"train/{k}": v for k, v in logs.items()},
            }
        if logs:
            self.log_dict(logs, on_step=False, on_epoch=True, prog_bar=True)

    def on_train_epoch_end(self):
        if self.hparams.lr_decay != 1.0:
            for group in self.optimizers().param_groups:
                group["lr"] *= self.hparams.lr_decay

    def configure_optimizers(self):
        return torch.optim.Adam(self.network.parameters(), lr=self.hparams.lr)

    # ------------------------------------------------------------------ evaluation
    def on_validation_start(self):
        self._eval = self.sample_posterior(self.hparams.eval_batch_size)

    def on_test_start(self):
        self._eval = self.sample_posterior(self.hparams.eval_batch_size)

    def validation_step(self, batch: Any, batch_idx: int):
        return self.log_posterior_eval(
            self._eval[0], batch, batch_idx, "val", *self._eval[1:]
        )

    def test_step(self, batch: Any, batch_idx: int):
        return self.log_posterior_eval(
            self._eval[0], batch, batch_idx, "test", *self._eval[1:]
        )

    # ------------------------------------------------------------------ posterior
    @torch.no_grad()
    def theta_distribution(self, states) -> MaskedGaussian:
        """``P_F(theta | G)`` of the given structures."""
        states = states.to(self.device).float()
        return self(states)[1]

    @torch.no_grad()
    def sample_posterior(self, n_samples: int):
        """``(states, theta, bias)``, the interface shared with the other methods:
        ``states`` ``[n, 3, K+1, K+1]`` 0/1 from the edge policy, then
        ``theta ~ P_F(theta | G)`` in the same layout (0 off the parameterised edges)
        and ``bias`` ``[n, K+1]`` (port of ``posterior_estimate``)."""
        states = self.rollout(n_samples)
        phi = self.theta_distribution(states).sample(1)[:, 0]
        theta, bias = split_parameters(phi)
        return states, theta, bias
