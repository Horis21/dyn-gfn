"""One evaluation for every inference method of the epidemic 2TPRM.

Everything here is computed from posterior samples ``(states, theta, bias)`` (the
output of ``sample_posterior``) and the ground truth ``(G*, theta*, beta*)``; nothing
depends on which method produced the samples. See ``docs/epidemic_extension.md``.

``evaluate_posterior`` returns a flat ``{metric: value}`` dict and a dict of artifacts
(per-parameter table, most probable graphs). Metric names end in the edge set they
refer to (``_intra``, ``_self``, ``_contact``, ``_all``) where that applies. Fixed and
forbidden edges are excluded everywhere.
"""

import hashlib
import math
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.datamodules.epidemic.prm import EDGE_SETS, TwoTPRM
from src.models.components import epidemic_exact as exact
from src.models.components.epidemic_likelihood import (
    EpidemicLikelihood,
    EpidemicStructure,
    edge_set_metrics,
)

GROUPS = (*EDGE_SETS, "bias", "all")


# ------------------------------------------------------------------------ data
def transitions_batch(X, Y, contact):
    """All transitions of epidemics ``X [E, T, N, K]``, ``Y [E, T, N]`` as one batch
    ``(x, y, dx, dy, GC)`` in the format of :class:`EpidemicDataModule`."""
    X, Y = torch.as_tensor(X).float(), torch.as_tensor(Y).float()
    E, T, N, K = X.shape
    contact = torch.as_tensor(contact)
    if contact.dim() == 3:  # one graph per epidemic -> one per transition
        contact = contact.repeat_interleave(T - 1, dim=0)
    return (
        X[:, :-1].reshape(-1, N, K),
        Y[:, :-1].reshape(-1, N),
        (X[:, 1:] - X[:, :-1]).reshape(-1, N, K),
        (Y[:, 1:] - Y[:, :-1]).reshape(-1, N),
        contact,
    )


def _numpy(value):
    return np.asarray(torch.as_tensor(value).detach().cpu(), dtype=np.float64)


def _set_views(structure: EpidemicStructure):
    """``{name: bool [3, K+1, K+1]}``: the free edges of each edge set and of all."""
    allowed = structure.allowed.numpy()
    views = {}
    for e, name in enumerate(EDGE_SETS):
        mask = np.zeros_like(allowed)
        mask[e] = allowed[e]
        views[name] = mask
    views["all"] = allowed
    return views


# ---------------------------------------------------------------------- graphs
def edge_marginals(structure: EpidemicStructure, states) -> np.ndarray:
    """Posterior marginal probability of every edge, ``[3, K+1, K+1]`` (0 on fixed and
    forbidden entries)."""
    return _numpy(states).mean(0) * structure.allowed.numpy()


def edge_marginal_metrics(structure, truth_G, states, n_bins: int = 10) -> dict:
    """Edge-marginal AUROC, AUPRC and expected calibration error over the free edges,
    per edge set and overall. AUROC / AUPRC are skipped where the truth has a single
    class."""
    marginals = edge_marginals(structure, states)
    truth = _numpy(truth_G) > 0.5
    out = {}
    for name, mask in _set_views(structure).items():
        y, p = truth[mask], marginals[mask]
        if y.min() != y.max():
            out[f"edge_auroc_{name}"] = float(roc_auc_score(y, p))
            out[f"edge_auprc_{name}"] = float(average_precision_score(y, p))
        bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
        ece = sum(
            (bins == b).mean() * abs(y[bins == b].mean() - p[bins == b].mean())
            for b in np.unique(bins)
        )
        out[f"edge_ece_{name}"] = float(ece)
        out[f"edge_brier_{name}"] = float(((p - y) ** 2).mean())
    return out


def graph_distribution(structure, truth_G, states):
    """The empirical distribution over sampled graphs: ``(table, metrics)``.

    ``table`` has one row per distinct sampled graph, most probable first: ``prob``,
    ``shd`` (to the truth, free edges), ``is_truth`` and ``state`` ``[3, K+1, K+1]``.
    """
    allowed = structure.allowed.numpy()
    samples = (_numpy(states) > 0.5) & allowed
    truth = (_numpy(truth_G) > 0.5) & allowed
    flat = samples.reshape(len(samples), -1)
    unique, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    unique, probs = unique[order], counts[order] / len(samples)
    shd = (unique != truth.reshape(-1)).sum(1)
    table = pd.DataFrame(
        {
            "prob": probs,
            "shd": shd,
            "is_truth": shd == 0,
            "state": [u.reshape(truth.shape).astype(int) for u in unique],
        }
    )
    metrics = {
        "graph_entropy": float(-(probs * np.log2(probs)).sum()),
        "n_unique_graphs": float(len(unique)),
        "map_graph_prob": float(probs[0]),
        "map_graph_shd": float(shd[0]),
        "true_graph_prob": float(probs[shd == 0].sum()),
        "min_shd": float(shd.min()),
    }
    return table, metrics


def cached_exact_posterior(likelihood, batch, cache_dir: Optional[str] = None):
    """:func:`exact_posterior` of ``batch``, cached on disk by a hash of the data and
    of the likelihood / prior buffers: it depends on neither the method nor the
    samples, so all methods of a benchmark share it."""
    if cache_dir is None:
        return exact.exact_posterior(likelihood, batch)
    digest = hashlib.md5()
    for value in batch[:5]:
        digest.update(np.ascontiguousarray(_numpy(value)).tobytes())
    for name, buffer in sorted(likelihood.named_buffers()):
        digest.update(name.encode() + np.ascontiguousarray(_numpy(buffer)).tobytes())
    digest.update(repr(likelihood.temperature).encode())
    path = os.path.join(cache_dir, f"exact_posterior_{digest.hexdigest()[:16]}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    post = exact.exact_posterior(likelihood, batch)
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(post, path)
    return post


def exact_posterior_metrics(
    likelihood, states, batch, max_free: int = 12, cache_dir: Optional[str] = None
) -> dict:
    """Distance of the sampled graphs to the exact posterior over ``G`` given the
    transitions in ``batch`` (tiny instances only: at most ``max_free`` free edges).
    Empty when the instance is too large."""
    structure = likelihood.structure
    if int(structure.allowed.sum()) > max_free:
        return {}
    post = cached_exact_posterior(likelihood, batch, cache_dir)
    q = exact.empirical_distribution(torch.as_tensor(states).cpu(), post["states"])
    uniform = torch.full_like(post["marginal"], 1.0 / len(post["marginal"]))
    return {
        "tv_exact_marginal": exact.total_variation(q, post["marginal"]),
        "tv_exact_profile": exact.total_variation(q, post["profile"]),
        "tv_uniform_marginal": exact.total_variation(uniform, post["marginal"]),
        "tv_profile_marginal": exact.total_variation(post["profile"], post["marginal"]),
    }


# ---------------------------------------------------------------------- theta
def theta_table(structure, truth, states, theta, bias) -> pd.DataFrame:
    """One row per parameter that exists in the truth or in a sample.

    Columns: ``group`` (``intra`` / ``self`` / ``contact`` / ``bias``), ``child``,
    ``parent`` (attribute indices, ``K`` = ``Inf``; ``parent = -1`` for a bias),
    ``true_edge``, ``true`` (generating value, NaN without a true edge),
    ``edge_prob`` (posterior probability that the parameter exists) and, over the
    samples that have the edge, ``mean``, ``std``, ``q05``, ``q95``; ``error`` =
    ``mean - true``.
    """
    allowed = structure.allowed.numpy()
    G = (_numpy(truth["G"]) > 0.5) & allowed
    true_theta, true_beta = _numpy(truth["theta"]), _numpy(truth["beta"])
    S, TH, B = _numpy(states) > 0.5, _numpy(theta), _numpy(bias)
    rows = []

    def row(group, child, parent, true_edge, true, values, edge_prob):
        stats = dict(mean=np.nan, std=np.nan, q05=np.nan, q95=np.nan)
        if len(values):
            stats = dict(
                mean=values.mean(),
                std=values.std(),
                q05=np.quantile(values, 0.05),
                q95=np.quantile(values, 0.95),
            )
        rows.append(
            dict(
                group=group,
                child=child,
                parent=parent,
                true_edge=bool(true_edge),
                true=true if true_edge else np.nan,
                edge_prob=edge_prob,
                **stats,
            )
        )

    for e, c, p in zip(*np.nonzero(allowed)):
        present = S[:, e, c, p]
        if not (G[e, c, p] or present.any()):
            continue
        row(
            EDGE_SETS[e],
            c,
            p,
            G[e, c, p],
            true_theta[e, c, p],
            TH[present, e, c, p],
            present.mean(),
        )
    for c in range(structure.A):
        row("bias", c, -1, True, true_beta[c], B[:, c], 1.0)
    table = pd.DataFrame(rows)
    table["error"] = table["mean"] - table["true"]
    return table


def theta_metrics(table: pd.DataFrame) -> dict:
    """Parameter error on the true edges (and biases), from :func:`theta_table`:
    RMSE and MAE of the posterior mean, mean posterior std, coverage of the true value
    by the central 90% interval, and the mean posterior probability of the true edges.
    A true edge that no sample contains has no estimate and is left out of the error
    (it lowers ``theta_edge_prob``)."""
    out = {}
    true = table[table["true_edge"]]
    for group in GROUPS:
        part = true if group == "all" else true[true["group"] == group]
        if len(part) == 0:
            continue
        out[f"theta_edge_prob_{group}"] = float(part["edge_prob"].mean())
        part = part.dropna(subset=["mean"])
        if len(part) == 0:
            continue
        error = part["error"].to_numpy()
        covered = (part["q05"] <= part["true"]) & (part["true"] <= part["q95"])
        out[f"theta_rmse_{group}"] = float(np.sqrt((error**2).mean()))
        out[f"theta_mae_{group}"] = float(np.abs(error).mean())
        out[f"theta_std_{group}"] = float(part["std"].mean())
        out[f"theta_cover90_{group}"] = float(covered.mean())
    return out


# ------------------------------------------------------------------ held-out
@torch.no_grad()
def predictive_metrics(likelihood, states, theta, bias, heldout, chunk: int = 64):
    """Held-out one-step prediction under the posterior predictive
    ``mean_s P(next | previous, G_s, theta_s)`` (teacher-forced intra-slice parents).

    * ``heldout_ll_x``: mean log-probability of a feature value.
    * ``heldout_ll_y``: mean log-probability of the infection (test) outcome of an
      individual that was susceptible (infected ones stay infected under SI).
    * ``heldout_ll``: the mean over both kinds of variables.
    * ``forecast_brier`` / ``forecast_auroc``: the predicted infection probability of
      susceptible individuals against what happened.
    """
    batch = transitions_batch(heldout["X"], heldout["Y"], heldout["contact"])
    device = likelihood.allowed.device
    data = likelihood.data([v.to(device) for v in batch])
    n = len(states)
    log_mix, mean_prob = None, 0.0
    for idx in torch.arange(n).split(chunk):
        args = (states[idx].to(device), theta[idx].to(device), bias[idx].to(device))
        log_prob, prob = likelihood.cpds(*args, data)
        part = torch.logsumexp(log_prob.double(), dim=0)
        log_mix = part if log_mix is None else torch.logaddexp(log_mix, part)
        mean_prob = mean_prob + prob.double().sum(0) / n
    log_mix = log_mix - math.log(n)
    K = data.A - 1
    susceptible = data.S_t[..., K] < 0.5
    outcome = data.S_next[..., K][susceptible].cpu().numpy()
    p_inf = mean_prob[..., K][susceptible].cpu().numpy()
    ll_x, ll_y = log_mix[..., :K], log_mix[..., K][susceptible]
    out = {
        "heldout_ll_x": float(ll_x.mean()) if K > 0 else float("nan"),
        "heldout_ll_y": float(ll_y.mean()) if len(ll_y) else float("nan"),
        "heldout_ll": float(torch.cat([ll_x.reshape(-1), ll_y]).mean()),
    }
    if len(outcome):
        out["forecast_brier"] = float(((p_inf - outcome) ** 2).mean())
        if outcome.min() != outcome.max():
            out["forecast_auroc"] = float(roc_auc_score(outcome, p_inf))
    return out


def forecast_curve_metrics(
    structure, states, theta, bias, heldout, n_sim: int = 20, seed: int = 0
) -> dict:
    """Multi-step infection forecast: from the first slice of every held-out epidemic,
    simulate ``n_sim`` posterior samples forward and compare the mean infected fraction
    with the observed one. ``forecast_curve_rmse`` is over epidemics and steps,
    ``forecast_final_error`` the mean absolute error at the last slice."""
    X, Y = (
        torch.as_tensor(heldout["X"]).double(),
        torch.as_tensor(heldout["Y"]).double(),
    )
    contact = torch.as_tensor(heldout["contact"])
    T = X.shape[1]
    if T < 2 or len(states) == 0:
        return {}
    generator = torch.Generator().manual_seed(seed)
    pick = torch.randperm(len(states), generator=generator)[:n_sim]
    curves = []
    for s in pick.tolist():
        G = (_numpy(states[s]) > 0.5).astype(np.int64)
        prm = TwoTPRM(
            G=G,
            theta=_numpy(theta[s]) * (G > 0) * structure.allowed.numpy(),
            beta=_numpy(bias[s]),
            model=structure.model,
        )
        x, y, curve = X[:, 0], Y[:, 0], [Y[:, 0].mean(-1)]
        for _ in range(T - 1):
            x, y = prm.sample_transition(x, y, contact, generator)
            curve.append(y.mean(-1))
        curves.append(torch.stack(curve, dim=1))  # [E, T]
    predicted = torch.stack(curves).mean(0)
    observed = Y.mean(-1)
    error = predicted[:, 1:] - observed[:, 1:]
    return {
        "forecast_curve_rmse": float((error**2).mean().sqrt()),
        "forecast_final_error": float(error[:, -1].abs().mean()),
    }


# ------------------------------------------------------------------ artifacts
def format_graph(structure, state, names=None) -> str:
    """The free edges of a structure as text, one line per edge set."""
    A = structure.A
    names = names or [f"X{k}" for k in range(A - 1)] + ["Inf"]
    allowed = structure.allowed.numpy()
    lines = []
    for e, name in enumerate(EDGE_SETS):
        edges = [
            f"{names[p]}->{names[c]}"
            for c in range(A)
            for p in range(A)
            if allowed[e, c, p] and state[e, c, p] > 0.5
        ]
        lines.append(f"  {name:8s}: " + (", ".join(edges) if edges else "-"))
    return "\n".join(lines)


def graph_comparison(structure, truth_G, table: pd.DataFrame, top_k: int = 5) -> str:
    """Text comparison of the ground-truth graph with the ``top_k`` most probable
    sampled graphs: probability, SHD and the missing / extra edges of each."""
    truth = (_numpy(truth_G) > 0.5).astype(int)
    out = ["ground truth", format_graph(structure, truth)]
    for rank, row in enumerate(table.head(top_k).itertuples(), start=1):
        state = row.state
        out.append(
            f"#{rank}  prob={row.prob:.3f}  shd={int(row.shd)}"
            + ("  (= ground truth)" if row.is_truth else "")
        )
        out.append(format_graph(structure, state))
        if not row.is_truth:
            missing = np.clip(truth - state, 0, 1)
            extra = np.clip(state - truth, 0, 1) * structure.allowed.numpy()
            out.append(
                "  missing:\n  "
                + format_graph(structure, missing).replace("\n", "\n  ")
            )
            out.append(
                "  extra:\n  " + format_graph(structure, extra).replace("\n", "\n  ")
            )
    return "\n".join(out)


# ----------------------------------------------------------------------- main
def evaluate_posterior(
    likelihood: EpidemicLikelihood,
    truth: Dict,
    states,
    theta,
    bias,
    train_batch=None,
    heldout: Optional[Dict] = None,
    exact_max_free: int = 12,
    exact_cache_dir: Optional[str] = None,
    n_predictive_samples: int = 200,
    n_forecast_samples: int = 20,
    top_k: int = 5,
    seed: int = 0,
):
    """All metrics of one posterior approximation.

    Args:
        likelihood: the shared :class:`EpidemicLikelihood` (explicit ``theta``) with
            the priors used for inference.
        truth: ``{"G", "theta", "beta"}``, the generating model.
        states, theta, bias: posterior samples ``[n, 3, K+1, K+1]``,
            ``[n, 3, K+1, K+1]``, ``[n, K+1]``.
        train_batch: the data ``D_t`` the posterior conditions on, as one batch; used
            only for the exact posterior on tiny instances.
        heldout: ``{"X" [E, T, N, K], "Y" [E, T, N], "contact"}`` of epidemics that
            were not used for inference, or ``None``.

    Returns:
        ``(metrics, artifacts)``: ``metrics`` is ``{name: float}``; ``artifacts`` has
        ``theta_table`` (DataFrame), ``graphs`` (DataFrame of sampled graphs),
        ``graph_comparison`` (text), ``edge_marginals`` and ``truth`` (arrays
        ``[3, K+1, K+1]`` over the free edges).
    """
    structure = likelihood.structure
    states, theta, bias = (
        torch.as_tensor(v).detach().cpu().float() for v in (states, theta, bias)
    )
    valid = structure.is_valid(states)
    metrics = {
        "n_samples": float(len(states)),
        "valid_fraction": float(valid.float().mean()),
    }

    # existing dyn-gfn metrics, per edge set and overall, on the free edges
    metrics.update(edge_set_metrics(structure, truth["G"], states))
    metrics.update(edge_marginal_metrics(structure, truth["G"], states))
    graphs, distribution = graph_distribution(structure, truth["G"], states)
    metrics.update(distribution)
    if train_batch is not None:
        metrics.update(
            exact_posterior_metrics(
                likelihood, states, train_batch, exact_max_free, exact_cache_dir
            )
        )

    table = theta_table(structure, truth, states, theta, bias)
    metrics.update(theta_metrics(table))

    if heldout is not None and len(heldout["X"]) > 0:
        generator = torch.Generator().manual_seed(seed)
        pick = torch.randperm(len(states), generator=generator)[:n_predictive_samples]
        metrics.update(
            predictive_metrics(
                likelihood, states[pick], theta[pick], bias[pick], heldout
            )
        )
        usable = torch.nonzero(valid).flatten()
        metrics.update(
            forecast_curve_metrics(
                structure,
                states[usable],
                theta[usable],
                bias[usable],
                heldout,
                n_forecast_samples,
                seed,
            )
        )

    artifacts = {
        "theta_table": table,
        "graphs": graphs,
        "graph_comparison": graph_comparison(structure, truth["G"], graphs, top_k),
        "edge_marginals": edge_marginals(structure, states),
        "truth": (_numpy(truth["G"]) > 0.5) * structure.allowed.numpy(),
    }
    return metrics, artifacts
