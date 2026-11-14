"""Benchmark of the four inference methods on synthetic epidemics.

One call of :func:`run_benchmark` is one ``(method, data cell, seed)`` run: it
simulates (or reloads) the dataset of that cell and seed, fits the method on ``D_t``
at every time checkpoint ``t`` and evaluates the posterior samples with
:mod:`src.eval.epidemic_eval`. The result is a tidy table with one row per
``(checkpoint, metric)``. Grids are Hydra multiruns over ``method``, ``cell`` and
``seed`` (``configs/benchmark.yaml``, ``configs/grid/``).

The dataset depends on the cell and the seed only, never on the method, so every
method sees identical ``D_t`` and identical held-out epidemics.
"""

import logging
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Subset

from src.datamodules.epidemic import EpidemicDataModule
from src.eval.epidemic_eval import evaluate_posterior
from src.models.components.epidemic_likelihood import EpidemicLikelihood

log = logging.getLogger(__name__)

# method name -> model config in configs/model/ and the settings that make one
# training step exactly one optimiser step (the unit of the compute budget)
METHODS = {
    "dyn_gfn_hypernet": ("epidemic_dyn_gfn", {"gfn_freq": 1, "energy_freq": 1}),
    "dyn_gfn_jsp": ("epidemic_dyn_gfn_jsp", {"steps_per_batch": 1}),
    "dyn_dibs": ("epidemic_dyn_dibs", {}),
    "dyn_bcd": ("epidemic_dyn_bcd", {}),
}
# columns that identify the data configuration of a run in the tidy table
DATA_COLUMNS = (
    "N",
    "K",
    "T",
    "n_epidemics",
    "p_contact",
    "p_intra",
    "p_self",
    "p_contact_edge",
    "test_policy",
    "B",
)


class CheckpointData(LightningDataModule):
    """``D_t``: the transitions of the training epidemics up to slice ``t`` (``t``
    observed slices, ``t - 1`` transitions per epidemic), served as one full batch."""

    def __init__(self, datamodule: EpidemicDataModule, t: int):
        super().__init__()
        steps = datamodule.hparams.T - 1
        if not 2 <= t <= steps + 1:
            raise ValueError(f"checkpoint t={t} must be in [2, {steps + 1}]")
        train = datamodule.data_train
        base = train.dataset if isinstance(train, Subset) else train
        indices = train.indices if isinstance(train, Subset) else range(len(train))
        self.t = t
        self.data_train = Subset(base, [i for i in indices if i % steps < t - 1])
        self.G = datamodule.G

    def train_dataloader(self):
        return DataLoader(self.data_train, batch_size=len(self.data_train))

    def full_batch(self):
        return next(iter(self.train_dataloader()))


def checkpoint_times(T: int, fractions) -> List[int]:
    """Checkpoints as numbers of observed slices: ``round(f * T)`` clipped to
    ``[2, T]``, without duplicates."""
    return sorted({int(min(max(round(f * T), 2), T)) for f in fractions})


def heldout_epidemics(datamodule: EpidemicDataModule) -> Dict:
    """Whole trajectories of the test epidemics: ``X [E, T, N, K]``, ``Y [E, T, N]``
    and their contact graph(s)."""
    steps = datamodule.hparams.T - 1
    test = datamodule.data_test
    if not isinstance(test, Subset):
        return None
    ids = sorted({i // steps for i in test.indices})
    if not ids:
        return None
    contact = datamodule.contact
    return {
        "X": datamodule.X[ids],
        "Y": datamodule.Y[ids],
        "contact": contact if contact.dim() == 2 else contact[ids],
    }


def data_config(cfg: DictConfig) -> dict:
    """Arguments of :class:`EpidemicDataModule` for this run: the datamodule defaults,
    then ``cfg.data``, then the overrides of the grid cell ``cfg.cell``. ``edge_prob``
    sets ``p_intra``, ``p_self`` and ``p_contact_edge`` together."""
    base = OmegaConf.load(os.path.join(cfg.config_dir, "datamodule", "epidemic.yaml"))
    conf = OmegaConf.to_container(base, resolve=False)
    conf.pop("_target_", None)
    conf.pop("data_dir", None)
    if cfg.cell not in cfg.cells:
        raise KeyError(f"cell {cfg.cell!r} is not defined; known: {list(cfg.cells)}")
    conf.update(OmegaConf.to_container(cfg.data, resolve=True))
    conf.update(OmegaConf.to_container(cfg.cells[cfg.cell], resolve=True))
    edge_prob = conf.pop("edge_prob", None)
    if edge_prob is not None:
        conf.update(p_intra=edge_prob, p_self=edge_prob, p_contact_edge=edge_prob)
    heldout = float(conf.pop("heldout_fraction", 0.0))
    conf["train_val_test_split"] = [1.0 - heldout, 0.0, heldout] if heldout else None
    conf["seed"] = int(cfg.seed)  # the dataset depends on the cell and the seed only
    conf["batch_size"] = 10**9
    return conf


def model_config(cfg: DictConfig, n_steps: int) -> DictConfig:
    """The model config of ``cfg.method``: ``configs/model/<method>.yaml``, then the
    method's overrides in ``cfg.methods``, then the one-step-per-batch settings."""
    if cfg.method not in METHODS:
        raise KeyError(f"unknown method {cfg.method!r}; known: {list(METHODS)}")
    name, fixed = METHODS[cfg.method]
    conf = OmegaConf.load(os.path.join(cfg.config_dir, "model", f"{name}.yaml"))
    overrides = cfg.methods.get(cfg.method) or {}
    conf = OmegaConf.merge(conf, overrides, fixed)
    if "alpha_decay" in conf and cfg.exploration.final_fraction is not None:
        # uniform exploration decays from `alpha` to `alpha * final_fraction` over a fit
        conf.alpha_decay = float(cfg.exploration.final_fraction) ** (
            1.0 / max(n_steps, 1)
        )
    conf.eval_batch_size = int(cfg.budget.n_samples)
    return conf


def fit(model, data: CheckpointData, n_steps: int, accelerator: str):
    trainer = pl.Trainer(
        max_epochs=n_steps,
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.fit(model, data)


def run_benchmark(cfg: DictConfig, out_dir: str = ".") -> pd.DataFrame:
    """Run one ``(method, cell, seed)`` and write ``results.csv`` (tidy) and the
    per-checkpoint artifacts under ``out_dir``. Returns the tidy table."""
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
    dm_conf = data_config(cfg)
    datamodule = EpidemicDataModule(data_dir=cfg.data_dir, **dm_conf)
    truth = {"G": datamodule.G, "theta": datamodule.theta, "beta": datamodule.beta}
    heldout = heldout_epidemics(datamodule)
    times = checkpoint_times(dm_conf["T"], cfg.checkpoints.fractions)
    warm = cfg.refit == "warm"
    if cfg.refit not in ("scratch", "warm"):
        raise ValueError("refit must be 'scratch' or 'warm'")

    identity = {"method": cfg.method, "cell": cfg.cell, "seed": int(cfg.seed)}
    identity.update({k: dm_conf[k] for k in DATA_COLUMNS})
    identity["refit"] = cfg.refit
    rows, model, total_steps, total_time = [], None, 0, 0.0
    for index, t in enumerate(times):
        data = CheckpointData(datamodule, t)
        n_steps = int(
            cfg.budget.warm_steps if warm and index > 0 else cfg.budget.n_steps
        )
        if model is None or not warm:
            # the same initialisation and sampling noise at every checkpoint
            pl.seed_everything(int(cfg.seed), workers=True)
            model = instantiate(
                model_config(cfg, n_steps), dm_conf=dm_conf, _recursive_=False
            )
            total_steps, total_time = 0, 0.0
        elif hasattr(model, "data_size"):
            model.data_size.zero_()  # DynGFN-JSP: the data size changed
        start = time.time()
        fit(model, data, n_steps, cfg.accelerator)
        train_time = time.time() - start
        total_steps += n_steps
        total_time += train_time
        evaluations = int(model.energy_model.n_evaluations)

        model.eval()
        torch.manual_seed(int(cfg.seed))
        start = time.time()
        states, theta, bias = model.sample_posterior(int(cfg.budget.n_samples))
        sample_time = time.time() - start

        likelihood = EpidemicLikelihood(model.structure, **model.likelihood_kwargs())
        metrics, artifacts = evaluate_posterior(
            likelihood,
            truth,
            states,
            theta,
            bias,
            train_batch=data.full_batch(),
            heldout=heldout,
            seed=int(cfg.seed),
            exact_cache_dir=os.path.join(cfg.data_dir, "benchmark_cache"),
            **OmegaConf.to_container(cfg.eval, resolve=True),
        )
        metrics.update(
            {
                # compute actually spent to reach this checkpoint's posterior
                "optimizer_steps": float(total_steps),
                "likelihood_evaluations": float(evaluations),
                "wall_clock_train_s": total_time,
                "wall_clock_sample_s": sample_time,
            }
        )
        n_transitions = len(data.data_train)
        for name, value in metrics.items():
            rows.append(
                {
                    **identity,
                    "t": t,
                    "n_transitions": n_transitions,
                    "metric": name,
                    "value": float(value),
                }
            )
        save_artifacts(
            os.path.join(out_dir, "artifacts", f"t{t:03d}"), artifacts, identity, t
        )
        log.info(
            f"{cfg.method} {cfg.cell} seed={cfg.seed} t={t}: "
            f"{n_steps} steps in {train_time:.1f}s, "
            f"expected SHD {metrics.get('shd_all', float('nan')):.2f}"
        )

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    return table


def save_artifacts(folder: str, artifacts: dict, identity: dict, t: int):
    """``theta_table.csv`` (true vs inferred parameters), ``graphs.txt`` (ground truth
    vs the most probable sampled graphs), ``edge_marginals.npy`` and ``truth.npy``
    (the free edges of the ground truth)."""
    os.makedirs(folder, exist_ok=True)
    table = artifacts["theta_table"].copy()
    for key in ("method", "cell", "seed"):
        table.insert(0, key, identity[key])
    table.insert(3, "t", t)
    table.to_csv(os.path.join(folder, "theta_table.csv"), index=False)
    header = (
        " ".join(f"{k}={identity[k]}" for k in ("method", "cell", "seed")) + f" t={t}"
    )
    with open(os.path.join(folder, "graphs.txt"), "w") as f:
        f.write(header + "\n" + artifacts["graph_comparison"] + "\n")
    np.save(os.path.join(folder, "edge_marginals.npy"), artifacts["edge_marginals"])
    np.save(os.path.join(folder, "truth.npy"), artifacts["truth"])
