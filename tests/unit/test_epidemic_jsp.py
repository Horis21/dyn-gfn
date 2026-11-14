"""DynGFN-JSP on the epidemic 2TPRM: the PyTorch port of JSP-GFN."""

import copy
import logging

import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from src.models.components import epidemic_exact as exact
from src.models.components.epidemic import EpidemicGraphEnvs
from src.models.components.epidemic_likelihood import (
    CONTACT,
    SELF,
    EpidemicLikelihood,
    EpidemicStructure,
    TransitionData,
)
from src.models.components.jsp import (
    JSPNetwork,
    ReplayBuffer,
    log_policy,
    sub_trajectory_balance_loss,
    uniform_log_policy,
)
from src.models.components.jsp.theta_head import (
    join_parameters,
    make_theta_head,
    parameter_mask,
    split_parameters,
)
from src.models.epidemic_gfn_module import EpidemicDynGFNModule
from src.models.epidemic_jsp_gfn_module import EpidemicDynGFNJSPModule

from .test_epidemic_gfn import fit, full_batch, make_dm, random_states

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

heads = pytest.mark.parametrize("head", ["diag", "full"])


def transitions(structure, n, seed=0):
    """Random transitions ``(states, actions, next_states)`` that add one edge."""
    torch.manual_seed(seed)
    states = random_states(structure, n, p_stop=0.3, seed=seed)
    env = EpidemicGraphEnvs.from_states(states, structure)
    masks = env.forward_mask[:, :-1].float()
    keep = masks.sum(1) > 0
    actions = masks[keep].multinomial(1).squeeze(1)
    env = EpidemicGraphEnvs.from_states(states[keep], structure)
    env.step(actions)
    return states[keep], actions, env.state


# ------------------------------------------------------------------- policy
def test_log_policy_and_stop_action():
    torch.manual_seed(0)
    logits, stop = torch.randn(4, 6), torch.randn(4, 1)
    masks = torch.tensor(
        [[1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0]]
    )
    log_pi = log_policy(logits, stop, masks)
    assert log_pi.shape == (4, 7)
    assert torch.allclose(log_pi.exp().sum(1), torch.ones(4), atol=1e-6)
    assert (log_pi[:, :-1][masks == 0] == -float("inf")).all()
    # P(stop) = sigmoid(stop); the edges share the rest by a masked softmax
    assert torch.allclose(
        log_pi[[0, 2, 3], -1].exp(), torch.sigmoid(stop[[0, 2, 3], 0])
    )
    expected = torch.softmax(logits[0, [0, 1, 4]], 0) * torch.sigmoid(-stop[0, 0])
    assert torch.allclose(log_pi[0, [0, 1, 4]].exp(), expected, atol=1e-6)
    assert log_pi[1, -1] == 0  # no valid edge: stop with probability 1
    # gradients stay finite for the row without a valid edge
    logits.requires_grad_(True)
    log_policy(logits, stop, masks)[:, -1].sum().backward()
    assert torch.isfinite(logits.grad).all()

    uniform = uniform_log_policy(masks)
    assert torch.allclose(uniform.exp().sum(1), torch.ones(4), atol=1e-6)
    assert torch.allclose(uniform[0, [0, 1, 4, 6]].exp(), torch.full((4,), 0.25))
    assert uniform[1, -1] == 0


@pytest.mark.parametrize("backbone", ["mlp", "gnn"])
@pytest.mark.parametrize("K", [1, 3])
def test_network_respects_the_shared_masks(backbone, K):
    torch.manual_seed(0)
    structure = EpidemicStructure(K)
    network = JSPNetwork(structure, backbone=backbone, hidden_dim=32)
    states = random_states(structure, 40, seed=1)
    env = EpidemicGraphEnvs.from_states(states, structure)
    masks = env.forward_mask[:, :-1]
    log_pi, dist = network(states, masks)
    A = K + 1
    assert log_pi.shape == (40, 3 * A * A + 1)
    assert torch.allclose(log_pi.exp().sum(1), torch.ones(40), atol=1e-5)
    assert (log_pi[:, :-1][masks == 0] == -float("inf")).all()
    assert torch.isfinite(log_pi[:, :-1][masks == 1]).all()
    # every sampled action keeps the structure valid (acyclic intra, no forbidden edge)
    actions = log_pi.exp().multinomial(1).squeeze(1)
    env.step(actions)
    assert structure.is_valid(env.state).all()


def test_masks_of_stored_states_match_the_environment():
    structure = EpidemicStructure(3)
    torch.manual_seed(0)
    env = EpidemicGraphEnvs(64, structure, "cpu")
    for _ in range(6):
        active = ~env.done
        rebuilt = EpidemicGraphEnvs.from_states(env.state[active], structure)
        assert torch.equal(rebuilt.forward_mask, env.forward_mask[active])
        assert torch.equal(rebuilt.backward_mask, env.backward_mask[active])
        assert torch.equal(rebuilt.closure, env.closure[active])
        env.step_random(0.05)


# --------------------------------------------------------------- theta head
@heads
@pytest.mark.parametrize("K", [1, 3])
def test_theta_head_masks_and_density(head, K):
    torch.manual_seed(0)
    structure = EpidemicStructure(K)
    A, D = K + 1, 3 * (K + 1) + 1
    states = random_states(structure, 30, seed=2)
    mask = parameter_mask(states, structure.allowed.float())
    assert mask.shape == (30, A, D)
    module = make_theta_head(head, A, 16, (32,))
    for param in module.parameters():  # not the zero initialisation
        torch.nn.init.normal_(param, std=0.1)
    dist = module(torch.randn(30, A, 16), torch.randn(30, 16), mask, n_obs=4.0)
    phi = dist.sample(5)
    assert phi.shape == (30, 5, A, D)
    theta, bias = split_parameters(phi)
    assert theta.shape == (30, 5, 3, A, A) and bias.shape == (30, 5, A)
    assert torch.equal(join_parameters(theta, bias), phi)
    present = (states * structure.allowed)[:, None].expand_as(theta) > 0
    assert (theta[~present] == 0).all()  # parameters only for present edges
    assert (theta[present] != 0).all()
    assert (theta[:, :, CONTACT, K, K] == 0).all()  # the gate has no parameter
    assert (theta[:, :, SELF, K, K] == 0).all()
    assert (bias != 0).all()  # every bias exists

    # the density equals the Gaussian over the existing parameters only
    log_prob = dist.log_prob(phi)
    assert log_prob.shape == (30, 5)
    for g in range(30):
        expected = 0.0
        for c in range(A):
            keep = mask[g, c] > 0
            if head == "diag":
                normal = torch.distributions.Normal(
                    dist.loc[g, c, keep], dist.scale[g, c, keep]
                )
                expected = expected + normal.log_prob(phi[g, :, c, keep]).sum(-1)
            else:
                U = dist.precision_triu[g, c][keep][:, keep].double()
                normal = torch.distributions.MultivariateNormal(
                    dist.loc[g, c, keep].double(), precision_matrix=U.T @ U
                )
                expected = expected + normal.log_prob(phi[g, :, c, keep].double())
        assert torch.allclose(
            log_prob[g].double(), expected.double(), atol=1e-3, rtol=1e-4
        )


@heads
def test_theta_head_samples_follow_the_density(head):
    torch.manual_seed(0)
    structure = EpidemicStructure(1)
    states = structure.enumerate_states()[-1:]  # the densest structure
    mask = parameter_mask(states, structure.allowed.float())
    module = make_theta_head(head, 2, 8, (16,))
    for param in module.parameters():
        torch.nn.init.normal_(param, std=0.1)
    dist = module(torch.randn(1, 2, 8), torch.randn(1, 8), mask)
    samples = dist.sample(40000)[0]
    assert torch.allclose(samples.mean(0), dist.mean()[0], atol=0.05)
    if head == "full":
        keep = mask[0, 0] > 0
        U = dist.precision_triu[0, 0][keep][:, keep]
        cov = torch.linalg.inv(U.T @ U)
        assert torch.allclose(torch.cov(samples[:, 0, keep].T), cov, atol=0.1, rtol=0.1)
        assert (cov - torch.diag(torch.diagonal(cov))).abs().max() > 1e-3  # correlated


# --------------------------------------------------------------------- loss
def test_sub_trajectory_balance_loss():
    torch.manual_seed(0)
    n, S = 5, 3
    log_pF, log_pB, stop_t, stop_tp1 = (-torch.rand(n) for _ in range(4))
    q_t, q_tp1, r_t = torch.randn(n, S), torch.randn(n, S), torch.randn(n, S)
    # choose R(G', theta') so that every pair (i, j) is balanced
    balanced = r_t - stop_t[:, None] - q_t + log_pF[:, None] - log_pB[:, None]
    assert torch.allclose(balanced, balanced[:, :1].expand(-1, S)) is False
    q_t = r_t - (r_t - q_t).mean(1, keepdim=True)  # log R - log q constant in theta
    c = (r_t - q_t)[:, 0]
    r_tp1 = (c + log_pF - log_pB - stop_t + stop_tp1)[:, None] + q_tp1
    loss, error = sub_trajectory_balance_loss(
        log_pF, log_pB, stop_t, stop_tp1, q_t, q_tp1, r_t, r_tp1
    )
    assert error.shape == (n, S, S) and loss.shape == (n,)
    assert error.abs().max() < 1e-5 and loss.abs().max() < 1e-9

    # one unbalanced pair: error[b, i, j] pairs sample i of G' with sample j of G
    r_tp1 = r_tp1.clone()
    r_tp1[2, 1] += 3.0
    loss, error = sub_trajectory_balance_loss(
        log_pF, log_pB, stop_t, stop_tp1, q_t, q_tp1, r_t, r_tp1, delta=1.0
    )
    assert torch.allclose(error[2, 1], torch.full((S,), 3.0), atol=1e-5)
    assert error[2, [0, 2]].abs().max() < 1e-5
    assert loss[2].item() == pytest.approx((3.0 - 0.5) / S, abs=1e-5)  # Huber
    loss, _ = sub_trajectory_balance_loss(
        log_pF, log_pB, stop_t, stop_tp1, q_t, q_tp1, r_t, r_tp1, normalization=10.0
    )
    assert loss[2].item() == pytest.approx(0.5 * 0.3**2 / S, abs=1e-6)


@heads
def test_gradient_flows_through_the_theta_density(head, tmpdir):
    dm, conf = make_dm(tmpdir)
    batch = full_batch(dm)

    def head_gradient(**kwargs):
        torch.manual_seed(0)
        model = EpidemicDynGFNJSPModule(dm_conf=conf, theta_head=head, **kwargs)
        for param in model.network.theta_head.out.parameters():
            torch.nn.init.normal_(param, std=0.1)
        torch.manual_seed(1)
        loss, logs = model.loss(*transitions(model.structure, 16), batch)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.network.theta_head.parameters()]
        policy = [p.grad for p in model.network.backbone.rep.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in policy)
        assert sum(g.abs().sum() for g in policy) > 0
        return sum(g.abs().sum().item() for g in grads if g is not None)

    # the balance loss alone trains the Gaussian head through log P_F(theta | G) ...
    assert head_gradient(diff_weight=0.0) > 0
    # ... and only through it: no gradient once the density term is cut
    assert head_gradient(diff_weight=0.0, density_gradient=False) == 0
    # the differential penalty (second-order gradient through the reward) does too
    assert head_gradient(density_gradient=False) > 0


def test_density_term_is_the_gaussian_log_density(tmpdir):
    dm, conf = make_dm(tmpdir)
    batch = full_batch(dm)
    torch.manual_seed(0)
    model = EpidemicDynGFNJSPModule(dm_conf=conf, num_theta_samples=3)
    states = random_states(model.structure, 8, seed=3)
    model.set_data_size(batch)
    assert model.n_obs == len(dm.data_x) * dm.hparams.N
    data = model.energy_model.data(batch)
    torch.manual_seed(5)
    state = model.get_state(states, data, 3)
    torch.manual_seed(5)
    phi = state.dist.sample(3)
    assert torch.allclose(state.log_p_theta, state.dist.log_prob(phi))
    theta, bias = split_parameters(phi.reshape(24, *phi.shape[2:]))
    energy = model.energy_model.energy_from(
        states.repeat_interleave(3, 0), theta, bias, data
    )
    assert torch.allclose(state.scores, -energy.reshape(8, 3), rtol=1e-5)
    assert state.diffs.shape == (8,) and (state.diffs > 0).all()


# -------------------------------------------------------------------- replay
def test_replay_buffer():
    structure = EpidemicStructure(2)
    states, actions, next_states = transitions(structure, 30)
    buffer = ReplayBuffer(20, states.shape[1:])
    assert len(buffer) == 0
    buffer.add(states[:12], actions[:12], next_states[:12])
    assert len(buffer) == 12
    s, a, s_next = buffer.sample(8, "cpu")
    assert s.shape == (8, 3, 3, 3) and a.shape == (8,)
    added = (s_next - s).reshape(8, -1)
    assert (added.sum(1) == 1).all()  # exactly the edge of the stored action
    assert torch.equal(added.argmax(1), a)
    buffer.add(states[12:], actions[12:], next_states[12:])
    assert len(buffer) == 20  # ring buffer
    assert buffer.sample(100, "cpu")[0].shape[0] == 20


# ------------------------------------------------------------------ training
def test_jsp_marginal_matches_exact_posterior(tmpdir):
    """K = 1: all 96 structures are enumerated and theta is integrated numerically.
    Unlike DynGFN-hypernet, whose target is the profile posterior, the graph marginal
    of JSP approaches the theta-integrated posterior."""
    dm, conf = make_dm(tmpdir)
    pl.seed_everything(0)
    model = EpidemicDynGFNJSPModule(
        dm_conf=conf, steps_per_batch=10, alpha=0.5, alpha_decay=0.95, lr=3e-3
    )
    fit(model, dm, epochs=40, limit_val_batches=0)
    batch = full_batch(dm)
    post = exact.exact_posterior(model.energy_model, batch)
    states = post["states"]
    assert states.shape[0] == 96

    samples, theta, bias = model.sample_posterior(10000)
    assert model.structure.is_valid(samples).all()
    assert samples.shape == theta.shape == (10000, 3, 2, 2) and bias.shape == (10000, 2)
    assert (theta[(samples * model.network.allowed) == 0] == 0).all()
    q = exact.empirical_distribution(samples, states)
    assert q.sum().item() == pytest.approx(1.0)
    uniform = torch.full((96,), 1 / 96)
    tv = {
        "jsp_vs_marginal": exact.total_variation(q, post["marginal"]),
        "jsp_vs_profile": exact.total_variation(q, post["profile"]),
        "profile_vs_marginal": exact.total_variation(post["profile"], post["marginal"]),
        "uniform_vs_marginal": exact.total_variation(uniform, post["marginal"]),
    }
    print(tv)
    assert tv["uniform_vs_marginal"] > 0.5  # the posterior is far from flat
    assert tv["jsp_vs_marginal"] < 0.17
    # closer to P(G | D) than the profile posterior, the best DynGFN-hypernet can do
    assert tv["jsp_vs_marginal"] < tv["profile_vs_marginal"]
    assert tv["jsp_vs_marginal"] < tv["jsp_vs_profile"]


def test_posterior_mean_of_theta_is_near_the_truth(tmpdir):
    dm, conf = make_dm(tmpdir, n_epidemics=40, N=8)
    pl.seed_everything(0)
    model = EpidemicDynGFNJSPModule(
        dm_conf=conf, steps_per_batch=10, alpha=0.5, alpha_decay=0.95
    )
    fit(model, dm, epochs=30, limit_val_batches=0)
    true_state = dm.G.float()
    dist = model.theta_distribution(true_state[None])
    theta, bias = split_parameters(dist.mean()[0])
    present = (true_state * model.network.allowed) > 0
    true_theta = torch.as_tensor(dm.theta).float()
    true_bias = torch.as_tensor(dm.beta).float()
    print("theta", theta[present].tolist(), "true", true_theta[present].tolist())
    print("bias", bias.tolist(), "true", true_bias.tolist())
    assert (theta[~present] == 0).all()
    assert (theta[present] - true_theta[present]).abs().max() < 0.4
    assert (bias - true_bias).abs().max() < 0.4

    # and near the exact posterior mode of the true graph
    lik = copy.deepcopy(model.energy_model).double().cpu()
    lik.n_transitions = None
    data = TransitionData([torch.as_tensor(v) for v in full_batch(dm)], torch.float64)
    for child in range(2):
        f = exact.ChildIntegrand(lik, data, child, true_state[:, child, :])
        mode, H = exact.find_mode(f)
        std = torch.diagonal(torch.linalg.inv(H)).sqrt()
        mean = torch.cat(
            [theta[:, child, :][f.pattern & present[:, child]], bias[child : child + 1]]
        )
        assert ((mean.double() - mode).abs() < 0.1 + 2 * std).all()
        # the Gaussian head has the right scale
        idx = torch.cat([(f.slots[:, 0] * 2 + f.slots[:, 1]), torch.tensor([6])])
        U = dist.precision_triu[0, child][idx][:, idx].double()
        q_std = torch.diagonal(torch.linalg.inv(U.T @ U)).sqrt()
        assert ((q_std / std) > 0.4).all() and ((q_std / std) < 2.5).all()


@pytest.mark.parametrize(
    "options",
    [
        dict(backbone="gnn"),
        dict(theta_head="diag", num_theta_samples=2),
        dict(exploration="replay", prefill=5, replay_batch_size=16, env_batch_size=8),
        dict(normalization="dataset", grad_clip=1.0, lr_decay=0.9),
    ],
    ids=["gnn", "diag", "replay", "dataset-normalization"],
)
def test_options_train_and_log(options, tmpdir):
    dm, conf = make_dm(tmpdir, K=2, N=8, n_epidemics=20, batch_size=64)
    pl.seed_everything(1)
    kwargs = dict(env_batch_size=16, eval_batch_size=100, alpha=0.3, hidden_dim=32)
    model = EpidemicDynGFNJSPModule(dm_conf=conf, **{**kwargs, **options})
    trainer = fit(model, dm, epochs=2, check_val_every_n_epoch=2)
    assert model.energy_model.n_transitions == len(dm.data_train)
    assert model.n_obs == len(dm.data_train) * 8
    assert torch.equal(model.true_state, dm.G.float())
    metrics = trainer.callback_metrics
    for key in (
        "train/loss",
        "train/subtb",
        "train/diffs",
        "val/loss",
        "val/nll",
        "val/mse",
    ):
        assert torch.isfinite(metrics[key]), key
    for name in ("intra", "self", "contact", "all"):  # the same logs as the others
        assert f"val/bayes_shd_{name}" in metrics
    states, theta, bias = model.sample_posterior(50)
    assert states.shape == theta.shape == (50, 3, 3, 3) and bias.shape == (50, 3)
    assert model.structure.is_valid(states).all()
    if options.get("exploration") == "replay":
        assert len(model.replay) > 0
        assert model.exploration_probability() < 1.0
    # the data size is part of the checkpoint: the heads are expressed in its units
    clone = EpidemicDynGFNJSPModule(dm_conf=conf, **{**kwargs, **options})
    clone.load_state_dict(model.state_dict())
    assert clone.n_obs == model.n_obs


def test_short_training_reduces_the_loss(tmpdir):
    dm, conf = make_dm(tmpdir, K=2, N=8, n_epidemics=30)
    pl.seed_everything(1)
    model = EpidemicDynGFNJSPModule(
        dm_conf=conf, env_batch_size=32, alpha=0.3, steps_per_batch=10
    )
    batch = full_batch(dm)
    sample = transitions(model.structure, 200, seed=4)

    def loss():
        torch.manual_seed(0)
        return model.loss(*sample, batch)[0].item()

    model.energy_model.n_transitions = len(dm.data_train)
    before = loss()
    fit(model, dm, epochs=4, limit_val_batches=0)
    assert loss() < 0.5 * before


# --------------------------------------------------------------- comparability
def test_same_target_and_interface_as_the_hypernet_version(tmpdir):
    dm, conf = make_dm(tmpdir, K=2)
    batch = full_batch(dm)
    hyper = EpidemicDynGFNModule(dm_conf=conf)
    jsp = EpidemicDynGFNJSPModule(dm_conf=conf)
    assert type(jsp.energy_model) is EpidemicLikelihood  # no hypernetwork
    assert jsp.likelihood_kwargs() == hyper.likelihood_kwargs()
    assert torch.equal(jsp.structure.allowed, hyper.structure.allowed)
    # the same reward for the same (G, theta)
    states, theta, bias = hyper.sample_posterior(12)
    phi = join_parameters(theta, bias)[:, None]
    data = jsp.energy_model.data(batch)
    assert torch.allclose(
        jsp.log_reward(states, phi, data)[:, 0],
        -hyper.energy_model(states, batch),
        rtol=1e-5,
    )
    # the same masks as the hypernet version's environment
    env = hyper.env_constructor(12, "cpu")
    for _ in range(3):
        env.step_random(0.0)
    assert torch.equal(jsp.masks(env.state), env.forward_mask[:, :-1])
    out = jsp.sample_posterior(7)
    assert [o.shape for o in out] == [o.shape for o in hyper.sample_posterior(7)]


# ----------------------------------------------------------------------- hydra
def test_hydra_configs(tmpdir):
    with initialize(version_base="1.2", config_path="../../configs"):
        cfg = compose(
            "train",
            overrides=[
                "experiment=epidemic_dyn_gfn_jsp",
                f"data_dir={tmpdir}",
                "datamodule.n_epidemics=10",
            ],
        )
        hyper = compose("train", overrides=["experiment=epidemic_dyn_gfn"])
    assert cfg.model._target_.endswith("EpidemicDynGFNJSPModule")
    assert hyper.model._target_.endswith("EpidemicDynGFNModule")  # still the hypernet
    assert cfg.trainer.accelerator == "gpu"
    for key in ("N", "K", "T", "beta_inf_mean", "test_policy", "batch_size", "seed"):
        assert cfg.datamodule[key] == hyper.datamodule[key]
    assert cfg.model.backbone == "mlp" and cfg.model.theta_head == "full"
    assert cfg.model.exploration == "on_policy"
    dm = instantiate(cfg.datamodule)
    model = instantiate(cfg.model, dm_conf=cfg.datamodule, _recursive_=False)
    assert isinstance(model, EpidemicDynGFNJSPModule)
    assert model.hparams.rho_intra == cfg.datamodule.p_intra
    assert model.hparams.temperature == hyper.model.temperature == 1.0
    batch = next(iter(dm.train_dataloader()))
    loss, _ = model.loss(*transitions(model.structure, 8), batch)
    assert torch.isfinite(loss)
