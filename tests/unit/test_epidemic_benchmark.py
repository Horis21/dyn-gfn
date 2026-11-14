"""The shared evaluation module and the benchmark runner of the epidemic methods."""

import logging
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

from src.datamodules.epidemic import EpidemicDataModule
from src.eval import epidemic_eval as ev
from src.eval.epidemic_benchmark import (
    DATA_COLUMNS,
    METHODS,
    CheckpointData,
    checkpoint_times,
    data_config,
    heldout_epidemics,
    run_benchmark,
)
from src.models.components.epidemic_likelihood import (
    CONTACT,
    INTRA,
    SELF,
    EpidemicLikelihood,
    EpidemicStructure,
)
from src.models.epidemic_base import PRIOR_DEFAULTS

from .test_epidemic_gfn import make_dm, random_states

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def make_likelihood(conf):
    structure = EpidemicStructure(conf["K"])
    priors = {k: conf[v] for k, v in PRIOR_DEFAULTS.items()}
    return EpidemicLikelihood(structure, **priors)


def truth_of(dm):
    return {"G": dm.G, "theta": dm.theta, "beta": dm.beta}


def perfect_samples(dm, n=200, noise=0.0, seed=0):
    torch.manual_seed(seed)
    states = dm.G.float()[None].repeat(n, 1, 1, 1)
    theta = dm.theta.float()[None].repeat(n, 1, 1, 1)
    theta = theta + noise * torch.randn_like(theta) * (theta != 0)
    bias = dm.beta.float()[None].repeat(n, 1) + noise * torch.randn(n, dm.beta.shape[0])
    return states, theta, bias


def cfg_for(tmpdir, *overrides):
    with initialize(version_base="1.2", config_path="../../configs"):
        return compose(
            "benchmark",
            overrides=[
                f"original_work_dir={ROOT}",
                f"data_dir={tmpdir}",
                "budget.n_steps=3",
                "budget.warm_steps=2",
                "budget.n_samples=100",
                "checkpoints.fractions=[0.5,1.0]",
                *overrides,
            ],
        )


# ------------------------------------------------------------------ evaluation
@pytest.mark.parametrize("K", [1, 3])
def test_perfect_posterior_scores_perfectly(K, tmpdir):
    dm, conf = make_dm(tmpdir, K=K, n_epidemics=20, train_val_test_split=[0.8, 0, 0.2])
    likelihood = make_likelihood(conf)
    states, theta, bias = perfect_samples(dm)
    metrics, artifacts = ev.evaluate_posterior(
        likelihood, truth_of(dm), states, theta, bias, heldout=heldout_epidemics(dm)
    )
    assert metrics["valid_fraction"] == 1.0 and metrics["n_samples"] == 200
    assert metrics["true_graph_prob"] == 1.0 and metrics["map_graph_shd"] == 0
    assert metrics["graph_entropy"] == 0.0 and metrics["n_unique_graphs"] == 1
    assert metrics["bayes_shd_all"] == 0 and metrics["theta_rmse_all"] < 1e-6
    assert metrics["theta_edge_prob_all"] == 1.0
    free_true = (dm.G.bool() & likelihood.structure.allowed).numpy()
    for e, name in enumerate(("intra", "self", "contact")):
        assert f"bayes_shd_{name}" in metrics and f"edge_ece_{name}" in metrics
        block = free_true[e][likelihood.structure.allowed[e].numpy()]
        if block.min() != block.max():  # both classes among the free edges of the set
            assert metrics[f"shd_{name}"] == 0
            assert metrics[f"edge_auroc_{name}"] == 1.0
            assert metrics[f"edge_auprc_{name}"] == 1.0
    assert metrics["edge_ece_all"] == 0.0
    for key in ("heldout_ll", "heldout_ll_y", "forecast_brier", "forecast_curve_rmse"):
        assert np.isfinite(metrics[key]), key
    assert set(artifacts) == {
        "theta_table",
        "graphs",
        "graph_comparison",
        "edge_marginals",
        "truth",
    }
    assert "(= ground truth)" in artifacts["graph_comparison"]

    # a random posterior is worse on every kind of metric
    structure = likelihood.structure
    rand = random_states(structure, 200, seed=1)
    torch.manual_seed(2)
    rand_theta = torch.randn(200, 3, K + 1, K + 1) * rand * structure.allowed
    worse, _ = ev.evaluate_posterior(
        likelihood,
        truth_of(dm),
        rand,
        rand_theta,
        torch.randn(200, K + 1),
        heldout=heldout_epidemics(dm),
    )
    assert worse["bayes_shd_all"] > 0 and worse["true_graph_prob"] < 1
    assert worse["theta_rmse_bias"] > metrics["theta_rmse_bias"]
    assert worse["heldout_ll"] < metrics["heldout_ll"]
    assert worse["graph_entropy"] > 0


def test_fixed_and_forbidden_edges_are_excluded(tmpdir):
    dm, conf = make_dm(tmpdir, K=2)
    likelihood = make_likelihood(conf)
    states, theta, bias = perfect_samples(dm, 50)
    reference, _ = ev.evaluate_posterior(likelihood, truth_of(dm), states, theta, bias)
    changed = states.clone()
    changed[:, CONTACT, 2, 2] = 0  # the gate
    changed[:, SELF, 2, 2] = 1  # forbidden entries
    changed[:, INTRA, 0, 0] = 1
    other, artifacts = ev.evaluate_posterior(
        likelihood, truth_of(dm), changed, theta, bias
    )
    skip = {"valid_fraction"}
    for key, value in reference.items():
        if key not in skip:
            assert other[key] == pytest.approx(value, nan_ok=True), key
    assert other["valid_fraction"] == 0.0
    allowed = likelihood.structure.allowed.numpy()
    assert (artifacts["edge_marginals"][~allowed] == 0).all()
    assert (artifacts["truth"][~allowed] == 0).all()


def test_theta_table_and_metrics():
    structure = EpidemicStructure(1)
    G = np.zeros((3, 2, 2))
    G[CONTACT, 1, 1] = 1  # the gate
    G[SELF, 0, 0] = G[CONTACT, 1, 0] = 1
    true_theta = np.zeros((3, 2, 2))
    true_theta[SELF, 0, 0], true_theta[CONTACT, 1, 0] = 1.0, -2.0
    truth = {"G": G, "theta": true_theta, "beta": np.array([0.5, -1.0])}
    states = torch.zeros(4, 3, 2, 2)
    states[:, CONTACT, 1, 1] = 1
    states[:, SELF, 0, 0] = 1  # the true self edge: always
    states[:2, SELF, 1, 0] = 1  # a wrong edge in half of the samples
    theta = torch.zeros(4, 3, 2, 2)
    theta[:, SELF, 0, 0] = torch.tensor([1.0, 1.2, 1.4, 1.6])
    theta[:2, SELF, 1, 0] = 0.3
    bias = torch.tensor([[0.5, -1.0]] * 4)
    table = ev.theta_table(structure, truth, states, theta, bias)
    rows = {(r.group, r.child, r.parent): r for r in table.itertuples()}
    self_edge = rows[("self", 0, 0)]
    assert self_edge.true == 1.0 and self_edge.edge_prob == 1.0
    assert self_edge.mean == pytest.approx(1.3) and self_edge.error == pytest.approx(
        0.3
    )
    missed = rows[("contact", 1, 0)]  # true edge that no sample contains
    assert missed.true_edge and missed.edge_prob == 0 and np.isnan(missed.mean)
    wrong = rows[("self", 1, 0)]
    assert not wrong.true_edge and wrong.edge_prob == 0.5 and np.isnan(wrong.true)
    assert rows[("bias", 1, -1)].error == pytest.approx(0.0)
    assert ("contact", 1, 1) not in rows  # the gate has no parameter

    metrics = ev.theta_metrics(table)
    assert metrics["theta_rmse_self"] == pytest.approx(0.3)
    assert metrics["theta_rmse_bias"] == pytest.approx(0.0)
    assert metrics["theta_edge_prob_contact"] == 0.0
    assert "theta_rmse_contact" not in metrics  # nothing to estimate from
    assert metrics["theta_rmse_all"] == pytest.approx(np.sqrt(0.3**2 / 3))
    assert metrics["theta_edge_prob_all"] == pytest.approx(0.75)


def test_edge_marginal_and_distribution_metrics():
    structure = EpidemicStructure(1)
    truth = torch.zeros(3, 2, 2)
    truth[CONTACT, 1, 1] = truth[SELF, 0, 0] = truth[INTRA, 1, 0] = 1
    wrong = truth.clone()
    wrong[SELF, 0, 0], wrong[SELF, 0, 1] = 0, 1
    states = torch.stack([truth] * 3 + [wrong])
    marginals = ev.edge_marginals(structure, states)
    assert marginals[SELF, 0, 0] == 0.75 and marginals[SELF, 0, 1] == 0.25
    assert marginals[CONTACT, 1, 1] == 0  # fixed edge excluded
    metrics = ev.edge_marginal_metrics(structure, truth, states)
    assert metrics["edge_auroc_all"] == 1.0 and metrics["edge_auroc_self"] == 1.0
    assert metrics["edge_brier_self"] == pytest.approx((0.25**2 + 0.25**2) / 3)
    table, dist = ev.graph_distribution(structure, truth, states)
    assert list(table["prob"]) == [0.75, 0.25] and list(table["shd"]) == [0, 2]
    assert dist["true_graph_prob"] == 0.75 and dist["map_graph_shd"] == 0
    assert dist["graph_entropy"] == pytest.approx(0.8112781, abs=1e-6)
    text = ev.graph_comparison(structure, truth, table)
    assert "missing" in text and "X0->X0" in text and "Inf->X0" in text


def test_exact_posterior_only_on_tiny_instances(tmpdir):
    dm, conf = make_dm(tmpdir)
    likelihood = make_likelihood(conf)
    batch = ev.transitions_batch(dm.X, dm.Y, dm.contact)
    post = ev.cached_exact_posterior(likelihood, batch, str(tmpdir))
    again = ev.cached_exact_posterior(likelihood, batch, str(tmpdir))  # from disk
    assert torch.equal(post["marginal"], again["marginal"])
    assert len([f for f in os.listdir(tmpdir) if f.startswith("exact_posterior")]) == 1
    idx = torch.multinomial(post["marginal"], 4000, replacement=True)
    metrics = ev.exact_posterior_metrics(likelihood, post["states"][idx], batch)
    assert metrics["tv_exact_marginal"] < 0.1 < metrics["tv_uniform_marginal"]
    assert metrics["tv_exact_profile"] > metrics["tv_exact_marginal"]
    dm3, conf3 = make_dm(tmpdir, K=3)
    big = make_likelihood(conf3)
    states = random_states(big.structure, 10)
    batch3 = ev.transitions_batch(dm3.X, dm3.Y, dm3.contact)
    assert ev.exact_posterior_metrics(big, states, batch3) == {}


# ------------------------------------------------------------------ checkpoints
def test_checkpoint_times_and_data(tmpdir):
    assert checkpoint_times(10, [0.25, 0.5, 0.75, 1.0]) == [2, 5, 8, 10]
    assert checkpoint_times(6, [0.25, 0.5, 0.75, 1.0]) == [2, 3, 4, 6]
    assert checkpoint_times(5, [0.1, 0.2, 1.0]) == [2, 5]  # clipped, no duplicates
    dm, conf = make_dm(tmpdir, n_epidemics=10, T=6, train_val_test_split=[0.8, 0, 0.2])
    heldout = heldout_epidemics(dm)
    assert heldout["X"].shape[:2] == (2, 6)
    previous = set()
    for t in (2, 4, 6):
        data = CheckpointData(dm, t)
        indices = set(data.data_train.indices)
        assert len(indices) == 8 * (t - 1)  # training epidemics x transitions
        assert all(i % 5 < t - 1 for i in indices)
        assert previous <= indices  # D_t grows with t
        previous = indices
        batch = data.full_batch()
        assert batch[0].shape[0] == 8 * (t - 1) and len(batch) == 5
        assert torch.equal(data.G, dm.G)
    train_epidemics = {i // 5 for i in previous}
    test_epidemics = {i // 5 for i in dm.data_test.indices}
    assert not train_epidemics & test_epidemics
    with pytest.raises(ValueError):
        CheckpointData(dm, 7)


# ---------------------------------------------------------------------- runner
def test_all_methods_see_the_same_data_and_report_the_same_metrics(tmpdir):
    tables = {}
    for method in METHODS:
        out = os.path.join(tmpdir, method)
        os.makedirs(out)
        table = run_benchmark(cfg_for(tmpdir, f"method={method}"), out)
        assert os.path.exists(os.path.join(out, "results.csv"))
        for t in (3, 6):
            folder = os.path.join(out, "artifacts", f"t{t:03d}")
            names = {"theta_table.csv", "graphs.txt", "edge_marginals.npy", "truth.npy"}
            assert set(os.listdir(folder)) == names
        tables[method] = table
    reference = tables["dyn_gfn_hypernet"]
    assert list(reference.columns) == [
        "method",
        "cell",
        "seed",
        *DATA_COLUMNS,
        "refit",
        "t",
        "n_transitions",
        "metric",
        "value",
    ]
    assert set(reference["t"]) == {3, 6}
    ref_wide = reference.pivot(index="t", columns="metric", values="value")
    for key in (
        "shd_all",
        "bayes_shd_intra",
        "edge_auroc_all",
        "theta_rmse_all",
        "heldout_ll",
        "forecast_brier",
        "forecast_curve_rmse",
        "tv_exact_marginal",
        "optimizer_steps",
        "likelihood_evaluations",
        "wall_clock_train_s",
        "n_samples",
    ):
        assert key in ref_wide.columns, key
    truth = np.load(
        os.path.join(tmpdir, "dyn_gfn_hypernet", "artifacts", "t006", "truth.npy")
    )
    for method, table in tables.items():
        assert set(table["metric"]) >= set(reference["metric"]) - {"cyclic_fraction"}
        wide = table.pivot(index="t", columns="metric", values="value")
        # identical D_t: same size, same exact posterior, same ground truth
        assert list(table["n_transitions"].unique()) == list(
            reference["n_transitions"].unique()
        )
        assert np.allclose(wide["tv_uniform_marginal"], ref_wide["tv_uniform_marginal"])
        assert np.allclose(wide["tv_profile_marginal"], ref_wide["tv_profile_marginal"])
        other = np.load(os.path.join(tmpdir, method, "artifacts", "t006", "truth.npy"))
        assert np.array_equal(truth, other)
        # matched compute: the same number of optimiser steps, all of them counted
        assert (wide["optimizer_steps"] == 3).all() and (wide["n_samples"] == 100).all()
        assert (wide["likelihood_evaluations"] > 0).all()
        assert (wide["valid_fraction"] == 1).all()


def test_warm_start_accumulates_the_budget(tmpdir):
    table = run_benchmark(cfg_for(tmpdir, "method=dyn_bcd", "refit=warm"), str(tmpdir))
    wide = table.pivot(index="t", columns="metric", values="value")
    assert list(wide["optimizer_steps"]) == [3, 5]  # n_steps, then warm_steps more
    assert wide["likelihood_evaluations"].is_monotonic_increasing
    assert wide["wall_clock_train_s"].is_monotonic_increasing
    assert set(table["refit"]) == {"warm"}
    scratch = run_benchmark(cfg_for(tmpdir, "method=dyn_bcd"), str(tmpdir))
    wide = scratch.pivot(index="t", columns="metric", values="value")
    assert list(wide["optimizer_steps"]) == [3, 3]


def test_dataset_depends_on_cell_and_seed_only(tmpdir):
    a = data_config(cfg_for(tmpdir, "method=dyn_dibs", "seed=3"))
    b = data_config(cfg_for(tmpdir, "method=dyn_gfn_jsp", "seed=3"))
    assert a == b and a["seed"] == 3
    assert a["p_intra"] == a["p_self"] == a["p_contact_edge"] == 0.5
    assert a["train_val_test_split"] == [0.8, 0.0, 0.2]
    other = data_config(cfg_for(tmpdir, "seed=4"))
    assert other["seed"] == 4
    cell = data_config(cfg_for(tmpdir, "cell=N_12", "seed=3"))
    assert {k for k in a if a[k] != cell[k]} == {"N"}
    dm_a = EpidemicDataModule(data_dir=str(tmpdir), **a)
    dm_b = EpidemicDataModule(data_dir=str(tmpdir), **b)
    assert torch.equal(dm_a.X, dm_b.X) and torch.equal(dm_a.G, dm_b.G)
    with pytest.raises(KeyError):
        data_config(cfg_for(tmpdir, "cell=unknown"))
    with pytest.raises(
        NotImplementedError
    ):  # the axis exists; only "all" is implemented
        run_benchmark(
            cfg_for(tmpdir, "data.test_policy=random", "data.B=2"), str(tmpdir)
        )


@pytest.mark.parametrize("grid,n_cells,n_seeds", [("quick", 4, 2), ("full", 11, 5)])
def test_grid_configs(grid, n_cells, n_seeds, tmpdir):
    with initialize(version_base="1.2", config_path="../../configs"):
        cfg = compose(
            "benchmark",
            overrides=[
                f"grid={grid}",
                f"original_work_dir={ROOT}",
                f"data_dir={tmpdir}",
            ],
            return_hydra_config=True,
        )
    params = cfg.hydra.sweeper.params
    assert params.method.split(",") == list(METHODS)
    cells = params.cell.split(",")
    assert cells == list(cfg.cells) and len(cells) == n_cells and cells[0] == "base"
    assert len(str(params.seed).split(",")) == n_seeds
    base = data_config(OmegaConf.merge(cfg, {"cell": "base"}))
    assert base["test_policy"] == "all"
    for cell in cells[1:]:  # one hyperparameter at a time
        conf = data_config(OmegaConf.merge(cfg, {"cell": cell}))
        changed = {k for k in conf if conf[k] != base[k]}
        assert changed in (
            {"N"},
            {"K"},
            {"T"},
            {"p_contact"},
            {"p_intra", "p_self", "p_contact_edge"},
        ), cell


def test_report_script(tmpdir):
    for method in ("dyn_dibs", "dyn_bcd"):
        for seed in (0, 1):
            out = os.path.join(tmpdir, "sweep", method, "base", f"seed{seed}")
            os.makedirs(out)
            run_benchmark(cfg_for(tmpdir, f"method={method}", f"seed={seed}"), out)
    out = os.path.join(tmpdir, "sweep", "dyn_bcd", "N_12", "seed0")
    os.makedirs(out)
    run_benchmark(cfg_for(tmpdir, "method=dyn_bcd", "cell=N_12"), out)
    root = os.path.join(tmpdir, "sweep")
    script = os.path.join(ROOT, "benchmark_report.py")
    metrics = ["shd_all", "theta_rmse_all", "tv_exact_marginal"]
    command = [sys.executable, script, root, "--metrics", *metrics]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = os.path.join(root, "report")
    for name in (
        "results.csv",
        "summary.csv",
        "summary.md",
        "graphs.txt",
        "theta_errors.csv",
        "theta_scatter.png",
        "theta_base_seed0.md",
        "edge_marginals_base_seed0.png",
        os.path.join("vs_t", "shd_all.png"),
        os.path.join("vs_N", "shd_all.png"),
    ):
        assert os.path.exists(os.path.join(report, name)), name
    results = pd.read_csv(os.path.join(report, "results.csv"))
    assert set(results["method"]) == {"dyn_dibs", "dyn_bcd"}
    summary = pd.read_csv(os.path.join(report, "summary.csv"))
    row = summary[
        (summary.method == "dyn_dibs")
        & (summary.cell == "base")
        & (summary.t == 6)
        & (summary.metric == "shd_all")
    ].iloc[0]
    values = results[
        (results.method == "dyn_dibs")
        & (results.cell == "base")
        & (results.t == 6)
        & (results.metric == "shd_all")
    ]["value"]
    assert row["n_seeds"] == 2 and row["mean"] == pytest.approx(values.mean())
    assert row["std"] == pytest.approx(values.std())
    markdown = open(os.path.join(report, "summary.md")).read()
    assert "±" in markdown and "### base" in markdown and "### N_12" in markdown
    assert "ground truth" in open(os.path.join(report, "graphs.txt")).read()
    assert "| bias |" in open(os.path.join(report, "theta_base_seed0.md")).read()
