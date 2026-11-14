"""Dyn-DiBS and Dyn-BCD on the epidemic 2TPRM (same target as DynGFN)."""

import logging

import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from src.models.components import epidemic_exact as exact
from src.models.components.epidemic_graph_samplers import (
    BcdGraphPosterior,
    DibsGraphParticles,
    acyclicity,
    is_cyclic,
    repair_cycles,
)
from src.models.components.epidemic_likelihood import (
    CONTACT,
    INTRA,
    SELF,
    EpidemicEnergy,
    EpidemicStructure,
)
from src.models.epidemic_baselines_module import (
    EpidemicDynBCDModule,
    EpidemicDynDiBSModule,
)
from src.models.epidemic_gfn_module import EpidemicDynGFNModule

from .test_epidemic_gfn import fit, full_batch, make_dm, random_states

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

MODULES = {"dibs": EpidemicDynDiBSModule, "bcd": EpidemicDynBCDModule}
methods = pytest.mark.parametrize("method", ["dibs", "bcd"])


def make_posterior(method, structure, n=32):
    if method == "dibs":
        return DibsGraphParticles(structure, n, 4, 0.5, 1.0)
    return BcdGraphPosterior(structure, 4, 0.5, 1.0, 0.5, 20)


def sample(method, graphs, n):
    out = graphs.sample_hard(n)
    return out[0] if method == "dibs" else out


# ------------------------------------------------------------------------ masks
@methods
@pytest.mark.parametrize("K", [1, 3])
def test_masks_are_respected(method, K):
    torch.manual_seed(0)
    structure = EpidemicStructure(K)
    graphs = make_posterior(method, structure)
    probs = graphs.edge_probs(graphs.Z() if method == "dibs" else graphs.sample_Z(32))
    assert probs.shape == (32, 3, K + 1, K + 1)
    assert (probs[:, ~structure.allowed] == 0).all()  # fixed and forbidden: no prob.
    assert (probs[:, structure.allowed] > 0).all()

    states = sample(method, graphs, 400)
    assert states.shape == (400, 3, K + 1, K + 1)
    assert set(states.unique().tolist()) <= {0.0, 1.0}
    assert (states[:, CONTACT, K, K] == 1).all()  # the gate is always on
    assert (states[:, SELF, K, K] == 0).all()  # self Inf -> Inf never
    assert (states[:, CONTACT, :K, K] == 0).all()  # contact Inf -> feature never
    assert (states[:, INTRA].diagonal(dim1=1, dim2=2) == 0).all()
    assert structure.is_valid(states).all()
    # the unconstrained edge sets are really used
    assert states[:, SELF].sum() > 0 and states[:, CONTACT, K, :K].sum() > 0


@methods
def test_theta_follows_the_masks(method, tmpdir):
    dm, conf = make_dm(tmpdir, K=3)
    model = MODULES[method](dm_conf=conf, n_ens=8)
    states, theta, bias = model.sample_posterior(64)
    K = 3
    assert states.shape == theta.shape == (64, 3, K + 1, K + 1)
    assert bias.shape == (64, K + 1)
    assert model.structure.is_valid(states).all()
    assert (theta[states == 0] == 0).all()  # no parameter without an edge
    assert (theta[:, CONTACT, K, K] == 0).all()  # the gate has no theta
    assert (theta[:, SELF, K, K] == 0).all()
    assert isinstance(model.energy_model, EpidemicEnergy)


# ------------------------------------------------------------------ acyclicity
@pytest.mark.parametrize("K", [2, 4])
def test_bcd_intra_slice_is_acyclic_by_construction(K):
    torch.manual_seed(0)
    structure = EpidemicStructure(K)
    graphs = make_posterior("bcd", structure)
    for layer in graphs.latents:  # dense graphs: every allowed edge likely
        torch.nn.init.constant_(layer.w_mu, 2.0)
        torch.nn.init.constant_(layer.v_mu, 2.0)
    mask = graphs.sample_order_mask(200)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert not is_cyclic(mask).any()
    assert (mask.sum((1, 2)) == K * (K + 1) / 2).all()  # a total order
    states = graphs.sample_hard(200)
    assert not is_cyclic(states[:, INTRA]).any()
    assert states[:, INTRA].sum() > 0
    # the self block is not constrained: it holds diagonal and two-way edges
    assert states[:, SELF, :K, :K].mean() > 0.5


def test_dibs_penalty_is_on_the_intra_block_only():
    K = 2
    structure = EpidemicStructure(K)
    graphs = make_posterior("dibs", structure, n=2)
    probs = torch.zeros(2, 3, K + 1, K + 1)
    probs[:, SELF] = 1.0  # cyclic, but not an intra-slice edge set
    probs[:, CONTACT] = 1.0
    probs[1, INTRA, 0, 1] = probs[1, INTRA, 1, 0] = 1.0  # an intra-slice 2-cycle
    penalty = graphs.intra_penalty(probs)
    assert penalty[0].item() == pytest.approx(0.0, abs=1e-6)
    assert penalty[1].item() > 0.1
    assert acyclicity(probs[0, SELF]) > 0.1


def test_dibs_cyclic_samples_are_repaired():
    torch.manual_seed(0)
    K = 3
    structure = EpidemicStructure(K)
    graphs = make_posterior("dibs", structure)
    with torch.no_grad():  # all particles: (almost) complete intra-slice graphs
        graphs.latent.w.fill_(3.0)
        graphs.latent.v.fill_(3.0)
    states, idx, cyclic = graphs.sample_hard(100)
    assert cyclic.item() > 0.9
    assert structure.is_valid(states).all()
    hard = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    probs = torch.tensor([[[0.0, 0.9], [0.2, 0.0]]])
    assert repair_cycles(hard, probs).tolist() == [[[0.0, 1.0], [0.0, 0.0]]]


# -------------------------------------------------------------------- gradients
@methods
def test_graph_gradient_is_the_exact_flip_difference(method, tmpdir):
    dm, conf = make_dm(tmpdir)
    torch.manual_seed(0)
    model = MODULES[method](dm_conf=conf, n_ens=4)
    batch = full_batch(dm)
    probs = torch.full((4, 3, 2, 2), 0.5) * model.graphs.allowed
    probs.requires_grad_(True)
    torch.manual_seed(1)
    energy, surrogate = model.graph_energy(probs, batch)
    (grad,) = torch.autograd.grad(surrogate.sum(), probs)
    torch.manual_seed(1)
    states = model.graphs.hard_states(probs.detach())
    assert torch.allclose(energy, model.energy_model(states, batch))
    assert (grad[:, ~model.structure.allowed] == 0).all()
    for e, c, p in torch.nonzero(model.structure.allowed).tolist():
        on, off = states.clone(), states.clone()
        on[:, e, c, p], off[:, e, c, p] = 1, 0
        diff = model.energy_model(on, batch) - model.energy_model(off, batch)
        assert torch.allclose(grad[:, e, c, p], diff, rtol=1e-4, atol=1e-3)


# ---------------------------------------------------------------------- training
@methods
def test_short_training_reduces_the_loss(method, tmpdir):
    dm, conf = make_dm(tmpdir, K=2, N=8, n_epidemics=30, batch_size=64)
    pl.seed_everything(1)
    model = MODULES[method](dm_conf=conf, n_ens=16, eval_batch_size=200)
    states = random_states(model.structure, 300, seed=5)
    batch = full_batch(dm)

    def losses():
        torch.manual_seed(0)
        with torch.no_grad():
            fixed = model.energy_model(states, batch).mean().item()
            sampled = model.energy_model(model.sample_graphs(500), batch).mean().item()
        return fixed, sampled

    model.energy_model.n_transitions = len(dm.data_train)
    fixed_before, sampled_before = losses()
    trainer = fit(model, dm, epochs=3, check_val_every_n_epoch=3)
    assert model.energy_model.n_transitions == len(dm.data_train)
    assert torch.equal(model.true_state, dm.G.float())
    fixed_after, sampled_after = losses()
    assert fixed_after < fixed_before  # the hypernetwork fits the data
    assert sampled_after < sampled_before  # and so do the sampled (G, theta)

    metrics = trainer.callback_metrics
    for key in ("train/loss", "train/energy", "val/loss", "val/nll", "val/mse"):
        assert torch.isfinite(metrics[key]), key
    for name in ("intra", "self", "contact", "all"):  # the same logs as DynGFN
        assert f"val/bayes_shd_{name}" in metrics
    assert ("val/cyclic_fraction" in metrics) == (method == "dibs")

    samples, theta, bias = model.sample_posterior(50)
    assert samples.shape == theta.shape == (50, 3, 3, 3) and bias.shape == (50, 3)
    assert model.structure.is_valid(samples).all()


@methods
def test_exact_posterior_check(method, tmpdir):
    """The exact-posterior check of DynGFN (K = 1, 96 structures) runs for the
    baselines; they are only required to beat the uniform distribution."""
    dm, conf = make_dm(tmpdir)
    pl.seed_everything(0)
    model = MODULES[method](dm_conf=conf, reward_posterior_eval=True)
    fit(model, dm, epochs=150, limit_val_batches=0)
    batch = full_batch(dm)
    post = exact.exact_posterior(model.energy_model, batch)
    states = post["states"]
    samples, theta, bias = model.sample_posterior(5000)
    assert model.structure.is_valid(samples).all()
    q = exact.empirical_distribution(samples, states)
    assert q.sum().item() == pytest.approx(1.0)
    reward = exact.reward_distribution(model.energy_model, states.float(), batch)
    uniform = torch.full((96,), 1 / 96)
    tv = {
        "q_vs_reward": exact.total_variation(q, reward),
        "q_vs_profile": exact.total_variation(q, post["profile"]),
        "q_vs_marginal": exact.total_variation(q, post["marginal"]),
        "reward_vs_profile": exact.total_variation(reward, post["profile"]),
        "uniform_vs_profile": exact.total_variation(uniform, post["profile"]),
    }
    print(method, tv)
    assert all(0 <= v <= 1 for v in tv.values())
    assert tv["reward_vs_profile"] < 0.1  # the shared hypernetwork found the MAP theta
    assert tv["q_vs_profile"] < tv["uniform_vs_profile"]
    assert model.reward_total_variation(samples, batch) == pytest.approx(
        tv["q_vs_reward"], abs=1e-6
    )


# ------------------------------------------------------------------- comparability
def test_all_methods_share_the_target(tmpdir):
    dm, conf = make_dm(tmpdir, K=2)
    batch = full_batch(dm)
    models = [
        cls(dm_conf=conf)
        for cls in (EpidemicDynGFNModule, EpidemicDynDiBSModule, EpidemicDynBCDModule)
    ]
    states = random_states(models[0].structure, 20, seed=2)
    reference = models[0]
    for model in models[1:]:
        assert type(model.energy_model) is type(reference.energy_model)
        assert model.likelihood_kwargs() == reference.likelihood_kwargs()
        assert torch.equal(model.structure.allowed, reference.structure.allowed)
        model.energy_model.load_state_dict(reference.energy_model.state_dict())
        assert torch.allclose(
            model.energy_model(states, batch), reference.energy_model(states, batch)
        )
    for model in models:
        graphs, theta, bias = model.sample_posterior(7)
        assert graphs.shape == theta.shape == (7, 3, 3, 3) and bias.shape == (7, 3)


# ------------------------------------------------------------------------- hydra
@methods
def test_hydra_configs(method, tmpdir):
    with initialize(version_base="1.2", config_path="../../configs"):
        cfg = compose(
            "train",
            overrides=[
                f"experiment=epidemic_dyn_{method}",
                f"data_dir={tmpdir}",
                "datamodule.n_epidemics=10",
            ],
        )
        gfn = compose("train", overrides=["experiment=epidemic_dyn_gfn"])
    assert cfg.trainer.accelerator == "gpu"
    for key in ("N", "K", "T", "beta_inf_mean", "test_policy", "batch_size", "seed"):
        assert cfg.datamodule[key] == gfn.datamodule[key]  # the same data as DynGFN
    dm = instantiate(cfg.datamodule)
    model = instantiate(cfg.model, dm_conf=cfg.datamodule, _recursive_=False)
    assert isinstance(model, MODULES[method])
    assert model.hparams.rho_intra == cfg.datamodule.p_intra
    assert model.hparams.temperature == gfn.model.temperature == 1.0
    assert list(model.hparams.hyper_hidden_dims) == list(gfn.model.hyper_hidden_dims)
    batch = next(iter(dm.train_dataloader()))
    assert torch.isfinite(model.energy_model(model.sample_graphs(4), batch)).all()
