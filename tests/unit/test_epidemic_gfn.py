import copy
import logging

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from src.datamodules.epidemic import EpidemicDataModule
from src.models.components import epidemic_exact as exact
from src.models.components.epidemic import EpidemicGraphEnvs
from src.models.components.epidemic_likelihood import (
    CONTACT,
    INTRA,
    SELF,
    EpidemicEnergy,
    EpidemicLikelihood,
    EpidemicStructuralEquationModel,
    EpidemicStructure,
    TransitionData,
    edge_set_metrics,
)
from src.models.epidemic_gfn_module import EpidemicDynGFNModule

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

DM = dict(
    N=6,
    K=1,
    T=6,
    n_epidemics=12,
    share_contact_graph=True,
    p_contact=0.5,
    p_intra=0.5,
    p_self=0.5,
    p_contact_edge=0.5,
    theta_intra_mean=0.0,
    theta_intra_std=1.0,
    theta_self_mean=0.0,
    theta_self_std=1.0,
    theta_contact_mean=0.0,
    theta_contact_std=1.0,
    beta_feature_mean=0.0,
    beta_feature_std=1.0,
    beta_inf_mean=-1.0,
    beta_inf_std=0.5,
    n_init_infected=2,
    M="SI",
    test_policy="all",
    train_val_test_split=None,
    batch_size=1000,
    seed=3,
)


def make_dm(tmpdir, **overrides):
    conf = {**DM, **overrides}
    return EpidemicDataModule(data_dir=str(tmpdir), **conf), conf


def full_batch(dm):
    """All transitions as one batch; a shared contact graph is passed as ``[N, N]``."""
    contact = dm.contact
    if contact.dim() == 3:  # one graph per epidemic -> one per transition
        contact = contact.repeat_interleave(dm.hparams.T - 1, dim=0)
    return (dm.data_x, dm.data_y, dm.velocity_x, dm.velocity_y, contact)


def random_states(structure, n, p_stop=0.15, seed=0):
    torch.manual_seed(seed)
    env = EpidemicGraphEnvs(n, structure, "cpu")
    while not env.done.all():
        env.step_random(p_stop)
    return env.state.clone()


def fit(model, dm, epochs, **kwargs):
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        **kwargs,
    )
    trainer.fit(model, dm)
    return trainer


# ------------------------------------------------------------------------ masks
@pytest.mark.parametrize("K", [1, 3])
def test_environment_masks(K):
    structure = EpidemicStructure(K)
    A, n = K + 1, 300
    torch.manual_seed(K)
    env = EpidemicGraphEnvs(n, structure, "cpu")
    assert env.terminal_index == 3 * A * A == structure.n_actions

    # initial state: exactly the transmission gate, which is never removable
    gate = torch.zeros(3, A, A)
    gate[CONTACT, K, K] = 1
    assert (env.state == gate).all() and env.backward_mask.sum() == 0

    fixed, forbidden = structure.fixed, structure.forbidden
    steps = 0
    while not env.done.all():
        forward = env.forward_mask[:, :-1].reshape(n, 3, A, A).bool()
        assert not forward[:, fixed].any()  # the gate is never an action
        assert not forward[:, forbidden].any()
        assert not forward[:, SELF, K, K].any()  # self Inf -> Inf
        assert not forward[:, CONTACT, :K, K].any()  # contact Inf -> feature
        assert not forward[:, INTRA].diagonal(dim1=1, dim2=2).any()  # self-loops
        assert not (forward & (env.state == 1)).any()  # no edge twice
        # an offered intra edge parent -> child never closes a cycle
        reach = torch.linalg.matrix_power(
            env.state[:, INTRA] + torch.eye(A), A
        ).transpose(
            1, 2
        )  # reach[g, x, y] > 0: path x -> ... -> y
        assert not (forward[:, INTRA] & (reach > 0)).any()
        assert (env.forward_mask[:, -1] == (~env.done).long()).all()
        backward = env.backward_mask.reshape(n, 3, A, A).bool()
        assert not backward[:, fixed].any()
        assert (backward == ((env.state == 1) & ~fixed)).all()
        env.step_random(0.1)
        steps += 1
    assert steps > 3
    assert structure.is_valid(env.state).all()
    assert (env.state[:, CONTACT, K, K] == 1).all()
    assert env.state[:, INTRA].sum() > 0 and env.state[:, forbidden].sum() == 0

    # is_valid rejects what the masks exclude
    bad = env.state[:3].clone()
    bad[0, CONTACT, K, K] = 0
    bad[1, SELF, K, K] = 1
    bad[2, INTRA, 0, K], bad[2, INTRA, K, 0] = 1, 1
    assert not structure.is_valid(bad).any()


def test_structure_space_is_independent_of_N(tmpdir):
    structure = EpidemicStructure(1)
    states = structure.enumerate_states()
    # 3 acyclic intra sets x 2^3 self sets x 2^2 contact sets
    assert states.shape == (96, 3, 2, 2) and structure.is_valid(states).all()
    assert len(exact.state_codes(states).unique()) == 96

    small, conf = make_dm(tmpdir / "a", N=4)
    large, _ = make_dm(tmpdir / "b", N=9, share_contact_graph=False)
    model = EpidemicDynGFNModule(dm_conf=conf)
    energies = [model.energy_model(states, full_batch(dm)) for dm in (small, large)]
    assert all(e.shape == (96,) and torch.isfinite(e).all() for e in energies)
    other = EpidemicDynGFNModule(dm_conf={**conf, "N": 50})
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in other.parameters()
    )


# -------------------------------------------------------------------- likelihood
@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("K", [1, 3])
def test_likelihood_matches_simulator_helper(K, share, tmpdir):
    dm, conf = make_dm(
        tmpdir, K=K, N=7, share_contact_graph=share, batch_size=16, beta_inf_mean=-2.0
    )
    structure = EpidemicStructure(K)
    lik = EpidemicLikelihood(structure).double()
    state, theta = dm.G.double()[None], dm.theta[None]
    beta = dm.beta[None]
    helper = dm.prm.log_likelihood(dm.X, dm.Y, dm.contact)
    helper = (helper - dm.prm.p0.log_prob(dm.X[:, 0], dm.Y[:, 0])).sum()

    # one full batch, built by hand (shared graph as [N, N]) ...
    full = lik.log_likelihood_from(state, theta, beta, full_batch(dm))
    assert full.item() == pytest.approx(helper.item(), abs=1e-8)
    # ... per-variable terms equal the simulator's CPDs ...
    data = TransitionData(full_batch(dm), dtype=torch.float64)
    log_prob, prob = lik.cpds(state, theta, beta, data)
    contact = full_batch(dm)[4]
    x, y = dm.data_x, dm.data_y
    x_next, y_next = x + dm.velocity_x, y + dm.velocity_y
    ref = dm.prm.transition_log_prob(x, y, x_next, y_next, contact)
    assert torch.allclose(log_prob[0], ref, atol=1e-10)
    ref_prob = dm.prm.transition_probs(x, y, x_next, y_next, contact)
    assert torch.allclose(prob[0], ref_prob, atol=1e-10)
    # ... and minibatches from the loader ([B, N, N] graphs) add up to the same
    total = sum(
        lik.log_likelihood_from(state, theta, beta, batch)
        for batch in dm.train_dataloader()
    )
    assert total.item() == pytest.approx(helper.item(), abs=1e-8)

    # scaling a minibatch to the size of D; exact for the full batch
    lik.n_transitions = len(dm.data_train)
    batch = next(iter(dm.val_dataloader()))
    unscaled = copy.deepcopy(lik)
    unscaled.n_transitions = None
    scaled = lik.log_likelihood_from(state, theta, beta, batch)
    expected = unscaled.log_likelihood_from(state, theta, beta, batch)
    assert scaled.item() == pytest.approx(expected.item() * len(dm.data_train) / 16)
    full = lik.log_likelihood_from(state, theta, beta, full_batch(dm))
    assert full.item() == pytest.approx(helper.item(), abs=1e-8)

    # the delta-x diagnostic: MSE between E[dx | .] = P(next=1) - s_t and dx
    mse = lik.velocity_mse_from(state, theta, beta, full_batch(dm))
    s_t = torch.cat([x, y[..., None]], -1).double()
    ds = torch.cat([dm.velocity_x, dm.velocity_y[..., None]], -1).double()
    assert mse.item() == pytest.approx(((ref_prob - s_t - ds) ** 2).mean().item())


@pytest.mark.parametrize("K", [1, 3])
def test_reward_is_finite_and_differentiable(K, tmpdir):
    dm, conf = make_dm(tmpdir, K=K, N=8, batch_size=32)
    model = EpidemicDynGFNModule(dm_conf=conf)
    structure, energy = model.structure, model.energy_model
    assert isinstance(energy, EpidemicEnergy)
    states = random_states(structure, 200)
    batch = next(iter(dm.train_dataloader()))
    values = energy(states, batch)
    assert values.shape == (200,) and torch.isfinite(values).all()
    assert torch.isfinite(energy.likelihood(states, batch)).all()
    assert torch.isfinite(energy.log_prior_graph(states)).all()
    assert torch.isfinite(energy.log_prior_theta(states)).all()
    mse = energy(states, batch, return_mse=True)
    assert mse.dim() == 0 and 0 <= mse.item() <= 1
    values.mean().backward()
    grads = [p.grad for p in energy.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0

    # energy = -loglik / T^2 - log P(theta | G) - log P(G), chunked or not
    energy.chunk_size = 7
    with torch.no_grad():
        again = energy(states, batch)
        parts = (
            energy.likelihood(states, batch)
            - energy.log_prior_theta(states)
            - energy.log_prior_graph(states)
        )
    assert torch.allclose(again, values, atol=1e-3)
    assert torch.allclose(parts, values, atol=1e-3)

    # theta = h(G) lives exactly on the parameterised edges (never on the gate)
    theta, bias = energy.structure_model.edge_parameters(states)
    assert theta.shape == states.shape and bias.shape == (200, K + 1)
    assert (theta[states == 0] == 0).all() and (theta[:, CONTACT, K, K] == 0).all()
    assert (theta[(states == 1) & structure.allowed] != 0).all()

    # the graph prior is the Bernoulli prior of the datamodule's sampler
    rho = torch.tensor([conf["p_intra"], conf["p_self"], conf["p_contact_edge"]])
    free = structure.allowed.float()
    expected = (states * free * rho.log()[:, None, None]).sum((1, 2, 3)) + (
        (1 - states) * free * (1 - rho).log()[:, None, None]
    ).sum((1, 2, 3))
    assert torch.allclose(energy.log_prior_graph(states), expected, atol=1e-4)


def test_partially_observed_infection_is_not_implemented(tmpdir):
    for policy in (None, "none", "random"):
        with pytest.raises(NotImplementedError, match="latent infection"):
            EpidemicDynGFNModule(dm_conf={**DM, "test_policy": policy})
        with pytest.raises(NotImplementedError):
            EpidemicLikelihood(EpidemicStructure(1), test_policy=policy)


# ---------------------------------------------------------------- exact posterior
def test_true_graph_scores_higher_than_random_graphs(tmpdir):
    dm, conf = make_dm(
        tmpdir,
        K=2,
        N=8,
        T=6,
        n_epidemics=60,
        p_contact=0.3,
        beta_inf_mean=-2.5,
        theta_intra_std=2.0,
        theta_self_std=2.0,
        theta_contact_std=2.0,
        seed=1,
    )
    model = EpidemicDynGFNModule(dm_conf=conf)
    structure = model.structure
    truth = dm.G.float()[None]
    states = random_states(structure, 25, seed=1)
    states = states[exact.state_codes(states) != exact.state_codes(truth)]
    scores = exact.exact_posterior(
        model.energy_model,
        full_batch(dm),
        torch.cat([truth, states]),
        method="laplace",  # up to 8 dimensions per integral for K = 2
    )
    for key in ("log_evidence", "log_profile"):  # theta integrated / maximised
        log_reward = scores["log_prior"] + scores[key]
        assert log_reward[0] > log_reward[1:].max(), key
    # the true parameters cannot beat the profile likelihood of the true graph
    lik = EpidemicLikelihood(structure, **model.likelihood_kwargs()).double()
    at_truth = lik.log_likelihood_from(
        truth.double(), dm.theta[None], dm.beta[None], full_batch(dm)
    ) + lik.log_prior_theta_from(truth.double(), dm.theta[None], dm.beta[None])
    assert at_truth.item() <= scores["log_profile"][0].item() + 1e-6


def test_gauss_hermite_matches_importance_sampling(tmpdir):
    dm, conf = make_dm(tmpdir)
    lik = EpidemicLikelihood(EpidemicStructure(1)).double()
    data = TransitionData(full_batch(dm), dtype=torch.float64)
    patterns = {
        0: torch.tensor([[0, 1], [1, 1], [1, 0]]),  # f_1 with all 4 parents: 5 dims
        1: torch.tensor([[1, 0], [1, 0], [1, 1]]),  # Inf with all 3 parents: 4 dims
    }
    for child, pattern in patterns.items():
        f = exact.ChildIntegrand(lik, data, child, pattern)
        assert f.dim == (5 if child == 0 else 4)
        coarse = exact.log_integral_gauss_hermite(f, 7)
        fine = exact.log_integral_gauss_hermite(f, 11)
        assert coarse["log_integral"] == pytest.approx(fine["log_integral"], abs=1e-4)
        estimate, stderr = exact.log_integral_importance(f, 100_000, seed=child)
        assert stderr < 0.01
        assert abs(estimate - fine["log_integral"]) < 5 * stderr + 1e-3
        assert fine["log_max"] > fine["log_integral"]  # Occam factor < 1 here
        assert fine["log_laplace"] == pytest.approx(fine["log_integral"], abs=0.2)
        # the mode is a maximum of the integrand
        mode, H = exact.find_mode(f)
        rng = torch.Generator().manual_seed(0)
        nearby = mode + 0.05 * torch.randn(50, f.dim, generator=rng, dtype=mode.dtype)
        assert (f.batched(nearby) <= f.batched(mode[None]) + 1e-9).all()
        assert torch.linalg.eigvalsh(H).min() > 0


def test_gfn_matches_exact_posterior(tmpdir):
    """K = 1: all 96 structures are enumerated and theta is integrated numerically."""
    dm, conf = make_dm(tmpdir)
    pl.seed_everything(0)
    model = EpidemicDynGFNModule(
        dm_conf=conf,
        env_batch_size=128,
        loss_fn="detailed_balance",
        alpha=0.5,
        alpha_decay=0.85,
        gfn_freq=10,
        energy_freq=10,
        lr=5e-3,
        energy_lr=1e-2,
        reward_posterior_eval=True,
    )
    fit(model, dm, epochs=20, limit_val_batches=0)
    batch = full_batch(dm)
    post = exact.exact_posterior(model.energy_model, batch)
    states = post["states"]
    assert states.shape[0] == 96
    for key in ("marginal", "profile"):
        assert post[key].sum().item() == pytest.approx(1.0)
    # with theta = h(G) the GFN targets the profile posterior, not the marginal one
    gap = exact.total_variation(post["marginal"], post["profile"])
    uniform = torch.full((96,), 1 / 96)
    assert 0.02 < gap < exact.total_variation(uniform, post["marginal"])

    samples, theta, bias = model.sample_posterior(10000)
    assert model.structure.is_valid(samples).all()
    gfn = exact.empirical_distribution(samples, states)
    assert gfn.sum().item() == pytest.approx(1.0)
    reward = exact.reward_distribution(model.energy_model, states.float(), batch)
    tv = {
        "gfn_vs_reward": exact.total_variation(gfn, reward),
        "reward_vs_profile": exact.total_variation(reward, post["profile"]),
        "gfn_vs_profile": exact.total_variation(gfn, post["profile"]),
        "gfn_vs_marginal": exact.total_variation(gfn, post["marginal"]),
        "uniform_vs_profile": exact.total_variation(uniform, post["profile"]),
    }
    print(tv)
    assert tv["uniform_vs_profile"] > 0.4  # the posterior is far from flat
    assert tv["gfn_vs_reward"] < 0.1  # the GFN samples its reward
    assert tv["reward_vs_profile"] < 0.1  # the hypernetwork found the MAP theta
    assert tv["gfn_vs_profile"] < 0.12
    assert tv["gfn_vs_marginal"] < gap + 0.12
    assert model.reward_total_variation(samples, batch) == pytest.approx(
        tv["gfn_vs_reward"], abs=1e-6
    )


# ---------------------------------------------------------------------- training
def test_short_training_reduces_the_loss(tmpdir):
    dm, conf = make_dm(tmpdir, K=2, N=8, n_epidemics=30, batch_size=64)
    pl.seed_everything(1)
    model = EpidemicDynGFNModule(
        dm_conf=conf, env_batch_size=64, eval_batch_size=200, alpha=0.2, lr=2e-3
    )
    states = random_states(model.structure, 300, seed=5)
    batch = full_batch(dm)

    def losses():
        model.envs = model.env_constructor(256, model.device)
        torch.manual_seed(0)
        with torch.no_grad():
            energy = model.energy_model(states, batch).mean().item()
        gfn = np.mean([model.detailed_balance(batch, 0)[0].item() for _ in range(5)])
        return energy, gfn

    model.energy_model.n_transitions = len(dm.data_train)
    energy_before, gfn_before = losses()
    trainer = fit(model, dm, epochs=3, check_val_every_n_epoch=3)
    assert model.energy_model.n_transitions == len(dm.data_train)
    assert torch.equal(model.true_state, dm.G.float())
    energy_after, gfn_after = losses()
    assert energy_after < energy_before  # the hypernetwork fits the data
    # the GFN loss chases a reward that moves with the hypernetwork, so after this
    # few steps it is only required to stay finite (convergence: the exact test)
    assert np.isfinite(gfn_before) and np.isfinite(gfn_after)

    metrics = trainer.callback_metrics
    for key in ("train/gfn_loss", "train/energy_loss", "train/avg_shd", "val/loss"):
        assert torch.isfinite(metrics[key]), key
    for name in ("intra", "self", "contact", "all"):
        assert f"val/bayes_shd_{name}" in metrics
    assert "val/mse" in metrics and "val/nll" in metrics

    states, theta, bias = model.sample_posterior(50)
    assert states.shape == theta.shape == (50, 3, 3, 3) and bias.shape == (50, 3)
    assert model.structure.is_valid(states).all()


def test_trajectory_balance_runs(tmpdir):
    dm, conf = make_dm(tmpdir, K=2)
    model = EpidemicDynGFNModule(dm_conf=conf, loss_fn="trajectory_balance", alpha=0.1)
    trainer = fit(model, dm, epochs=1, limit_val_batches=0)
    assert torch.isfinite(trainer.callback_metrics["train/gfn_loss"])


# -------------------------------------------------------------------- evaluation
def test_metrics_per_edge_set_exclude_fixed_edges():
    K = 2
    structure = EpidemicStructure(K)
    truth = torch.zeros(3, K + 1, K + 1)
    truth[CONTACT, K, K] = 1  # gate (fixed)
    truth[INTRA, 1, 0] = truth[SELF, 0, 0] = truth[SELF, 2, 1] = 1
    truth[CONTACT, 2, 0] = 1
    samples = truth.repeat(4, 1, 1, 1)

    perfect = edge_set_metrics(structure, truth, samples)
    for name in ("intra", "self", "contact", "all"):
        for metric in ("shd", "tshd", "bayes_shd", "bayes_tshd", "expected_shd"):
            if f"{metric}_{name}" in perfect:
                assert perfect[f"{metric}_{name}"] == 0, (metric, name)
        assert perfect[f"tpr_{name}"] == 1 and perfect[f"fdr_{name}"] == 0
        assert perfect[f"bayes_diversity_{name}"] == 0
        assert f"bayes_cover_{name}" in perfect and f"avg_sparsity_{name}" in perfect

    # removing the fixed gate from the samples changes nothing
    no_gate = samples.clone()
    no_gate[:, CONTACT, K, K] = 0
    assert edge_set_metrics(structure, truth, no_gate) == perfect

    # one wrong edge in the self set of two of the four samples
    wrong = samples.clone()
    wrong[:2, SELF, 1, 1] = 1
    metrics = edge_set_metrics(structure, truth, wrong)
    assert metrics["bayes_shd_self"] == metrics["bayes_shd_all"] == 0.5
    assert metrics["shd_self"] == metrics["shd_all"] == 0.5
    assert metrics["bayes_shd_intra"] == metrics["bayes_shd_contact"] == 0
    assert metrics["fdr_self"] > 0 and metrics["fdr_intra"] == 0

    # an edge set without true edges is still scored by the SHD
    empty = truth.clone()
    empty[INTRA] = 0
    metrics = edge_set_metrics(structure, empty, samples)
    assert metrics["bayes_shd_intra"] == 1 and "auc_intra" not in metrics


# ------------------------------------------------------------------------- hydra
def test_hydra_configs(tmpdir):
    with initialize(version_base="1.2", config_path="../../configs"):
        cfg = compose(
            "train",
            overrides=[
                "experiment=epidemic_dyn_gfn",
                f"data_dir={tmpdir}",
                "datamodule.n_epidemics=10",
            ],
        )
    assert cfg.model._target_.endswith("EpidemicDynGFNModule")
    assert cfg.trainer.accelerator == "gpu"
    dm = instantiate(cfg.datamodule)
    model = instantiate(cfg.model, dm_conf=cfg.datamodule, _recursive_=False)
    assert isinstance(model, EpidemicDynGFNModule)
    assert model.structure.K == cfg.datamodule.K
    assert isinstance(
        model.energy_model.structure_model, EpidemicStructuralEquationModel
    )
    # priors default to the datamodule's generating distributions
    assert model.hparams.rho_intra == cfg.datamodule.p_intra
    assert model.hparams.beta_inf_mean == cfg.datamodule.beta_inf_mean
    # full batch: one batch holds all of D
    assert len(dm.train_dataloader()) == 1
    batch = next(iter(dm.train_dataloader()))
    assert len(batch) == 5 and batch[0].shape[0] == len(dm.data_train)
    assert torch.isfinite(
        model.energy_model(model.env_constructor(4, "cpu").get_state(), batch)
    ).all()
