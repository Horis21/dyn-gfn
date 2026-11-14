"""Shared plumbing of the epidemic 2TPRM inference modules.

All methods use the model in :mod:`.components.epidemic_likelihood` and expose the
same posterior interface, :meth:`EpidemicInferenceMixin.sample_posterior`.
"""

from typing import Optional

import torch

from .components.epidemic_exact import (
    empirical_distribution,
    reward_distribution,
    total_variation,
)
from .components.epidemic_likelihood import (
    EpidemicEnergy,
    EpidemicLikelihood,
    EpidemicStructuralEquationModel,
    EpidemicStructure,
    edge_set_metrics,
    require_fully_observed,
)

# model hyperparameter -> datamodule key used when the model value is ``None``
PRIOR_DEFAULTS = {
    "rho_intra": "p_intra",
    "rho_self": "p_self",
    "rho_contact": "p_contact_edge",
    "theta_intra_mean": "theta_intra_mean",
    "theta_intra_std": "theta_intra_std",
    "theta_self_mean": "theta_self_mean",
    "theta_self_std": "theta_self_std",
    "theta_contact_mean": "theta_contact_mean",
    "theta_contact_std": "theta_contact_std",
    "beta_feature_mean": "beta_feature_mean",
    "beta_feature_std": "beta_feature_std",
    "beta_inf_mean": "beta_inf_mean",
    "beta_inf_std": "beta_inf_std",
}


class EpidemicInferenceMixin:
    """Mixin for LightningModules that infer ``(G, theta)`` of the epidemic 2TPRM.

    Subclasses implement ``sample_posterior(n)`` -> ``(states, theta, bias)``.
    """

    structure: Optional[EpidemicStructure] = None
    true_state: Optional[torch.Tensor] = None
    _all_states: Optional[torch.Tensor] = None

    def init_epidemic(self, dm_conf):
        """Read what is known about the model from the datamodule config: ``K``, ``M``
        and ``test_policy``. Priors left at ``None`` default to the datamodule's
        generating distributions. Call at the end of ``__init__``."""
        self.hparams.pop("dm_conf", None)  # omegaconf objects break checkpoint loading
        test_policy = dm_conf.get("test_policy", "all")
        require_fully_observed(test_policy)
        self.hparams["test_policy"] = test_policy
        for key, dm_key in PRIOR_DEFAULTS.items():
            if self.hparams.get(key) is None:
                self.hparams[key] = float(dm_conf[dm_key])
        self.structure = EpidemicStructure(
            int(dm_conf["K"]), str(dm_conf.get("M", "SI"))
        )

    def likelihood_kwargs(self) -> dict:
        keys = ("temperature", "test_policy") + tuple(PRIOR_DEFAULTS)
        return {k: self.hparams[k] for k in keys}

    def make_energy(self, hyper: bool = True):
        """The shared target: :class:`EpidemicEnergy` (``theta = h(G)``) if ``hyper``
        else :class:`EpidemicLikelihood` (explicit ``theta``)."""
        if not hyper:
            return EpidemicLikelihood(self.structure, **self.likelihood_kwargs())
        sem = EpidemicStructuralEquationModel(
            self.structure, hyper_hidden_dims=self.hparams.get("hyper_hidden_dims")
        )
        return EpidemicEnergy(sem, **self.likelihood_kwargs())

    def setup(self, stage: Optional[str] = None):
        """Take the size of ``D`` (so that the minibatch likelihood is scaled to the
        whole training set) and the ground truth (for metrics) from the datamodule."""
        datamodule = getattr(self.trainer, "datamodule", None)
        if datamodule is None:
            return
        if hasattr(datamodule, "data_train"):
            self.energy_model.n_transitions = len(datamodule.data_train)
        if hasattr(datamodule, "G"):
            self.true_state = datamodule.G.float()

    def template_metrics(self, states) -> dict:
        """Graph metrics against the ground-truth template (empty if unknown)."""
        if self.true_state is None:
            return {}
        return edge_set_metrics(self.structure, self.true_state, states)

    @torch.no_grad()
    def log_posterior_eval(
        self, states, batch, batch_idx: int, prefix: str, theta=None, bias=None
    ):
        """The evaluation shared by all methods, on posterior samples ``states`` with
        parameters ``theta = h(G)`` (the hypernetwork of :class:`EpidemicEnergy`) or,
        when given, explicit ``(theta, bias)`` samples: ``loss`` (mean energy), ``nll``,
        ``mse`` (delta-x diagnostic) on every batch; the template metrics per edge set
        and, with ``reward_posterior_eval``, ``tv_reward`` on the first one."""
        data = self.energy_model.data(batch)
        if theta is None:
            loss = self.energy_model(states, data).mean()
            mse = self.energy_model(states, data, return_mse=True)
            nll = -self.energy_model.log_likelihood(states, data).mean()
        else:
            loss, mse, nll = 0.0, 0.0, 0.0
            for idx in torch.arange(len(states), device=states.device).split(256):
                args = (states[idx], theta[idx], bias[idx], data)
                weight = len(idx) / len(states)
                loss = loss + weight * self.energy_model.energy_from(*args).mean()
                mse = mse + weight * self.energy_model.velocity_mse_from(*args).mean()
                nll = nll - weight * self.energy_model.log_likelihood_from(*args).mean()
        logs = {f"{prefix}/mse": mse, f"{prefix}/nll": nll}
        if batch_idx == 0:
            metrics = self.template_metrics(states)
            logs.update({f"{prefix}/{k}": v for k, v in metrics.items()})
            if self.hparams.get("reward_posterior_eval"):
                logs[f"{prefix}/tv_reward"] = self.reward_total_variation(states, data)
        self.log_dict(logs, on_step=False, on_epoch=True)
        self.log(f"{prefix}/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return {"loss": loss.item()}

    def reward_total_variation(self, states, batch) -> float:
        """Total variation between the empirical distribution of ``states`` and the
        exact normalised reward ``R(G, h(G))`` over all structures (tiny ``K`` only)."""
        if self._all_states is None:
            self._all_states = self.structure.enumerate_states()
        all_states = self._all_states.to(states)
        target = reward_distribution(self.energy_model, all_states, batch)
        return total_variation(empirical_distribution(states, all_states), target)
