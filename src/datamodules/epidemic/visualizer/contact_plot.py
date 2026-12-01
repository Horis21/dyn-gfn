"""The contact graph ``G_C``, coloured by the state of the epidemic at one slice."""

from typing import Dict, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import ScaledTranslation

from . import style
from .analysis import active_contacts


def contact_layout(contact, seed: int = 0, method: str = "spring") -> np.ndarray:
    """Node positions ``[N, 2]`` in ``[-1, 1]^2``. Compute once and reuse across slices so
    that the graph does not jump between frames."""
    g = nx.from_numpy_array(np.asarray(contact))
    if method == "circular":
        pos = nx.circular_layout(g)
    elif method == "spring":
        # spring layout of the largest component; the other components (often isolated
        # nodes) sit on a ring around it instead of being pushed far away
        comps = sorted(nx.connected_components(g), key=len, reverse=True)
        pos = {}

        def lay(nodes, scale):
            sub = g.subgraph(nodes)
            if len(sub) == 1:
                return {next(iter(nodes)): np.zeros(2)}
            p = nx.spring_layout(sub, seed=seed, iterations=300)
            xy = np.array(list(p.values()))
            xy = (xy - xy.mean(0)) / max(np.abs(xy - xy.mean(0)).max(), 1e-9)
            return {n: scale * c for n, c in zip(p.keys(), xy)}

        pos.update(lay(comps[0], 1.0))
        rest = comps[1:]
        for i, comp in enumerate(rest):
            ang = 2 * np.pi * (i + 0.5) / max(len(rest), 1)
            center = (1.55 + 0.35 * (i % 2)) * np.array([np.cos(ang), np.sin(ang)])
            for n, c in lay(comp, 0.12 * np.sqrt(len(comp))).items():
                pos[n] = center + c
    else:
        raise ValueError(f"Unknown layout: {method}")
    xy = np.array([pos[i] for i in range(len(g))], dtype=float)
    xy -= (xy.max(0) + xy.min(0)) / 2
    return xy / max(np.abs(xy).max(), 1e-9)


def plot_contact_graph(
    contact,
    X=None,
    Y=None,
    pos: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    risk=None,
    transmission=None,
    show_features: bool = True,
    show_labels: bool = True,
    show_legend: bool = True,
    node_size: float = 430,
    title: Optional[str] = None,
    seed: int = 0,
):
    """Draw ``G_C`` for one slice.

    Args:
        contact: ``[N, N]`` symmetric 0/1 matrix.
        X: ``[N, K]`` features at the slice; drawn as a row of ``K`` chips under each node
            (filled = 1).
        Y: ``[N]`` infection state (1 = infected). Infected nodes are red.
        pos: ``[N, 2]`` layout from :func:`contact_layout`.
        risk: ``[N]`` in ``[0, 1]``; if given, susceptible nodes are coloured by it
            (e.g. :func:`infection_risk`) and infected ones are dark red.
        transmission: ``[N, N]`` ``p[j, i]`` (see :func:`transmission_probs`); if given the
            width of each active arrow scales with the transmission probability.

    Edges that can transmit at this slice (``Exists = 1``: infected -> susceptible) are
    drawn as red arrows, the rest of ``G_C`` in grey.
    """
    contact = np.asarray(contact)
    N = contact.shape[0]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if pos is None:
        pos = contact_layout(contact, seed)
    Y = None if Y is None else np.asarray(Y).astype(int)
    X = None if X is None else np.asarray(X).astype(int)

    # ---- edges
    active = set(active_contacts(contact, Y)) if Y is not None else set()
    plain = [
        (pos[i], pos[j])
        for i, j in zip(*np.nonzero(np.triu(contact, 1)))
        if (i, j) not in active and (j, i) not in active
    ]
    ax.add_collection(LineCollection(plain, colors=style.EDGE_INACTIVE, linewidths=1.0, zorder=1))
    shrink = np.sqrt(node_size) / 2 + 1.5
    for i, j in active:
        w = 2.0 if transmission is None else 1.0 + 6.0 * float(transmission[i, j])
        ax.add_patch(
            FancyArrowPatch(
                pos[i], pos[j], arrowstyle="-|>", mutation_scale=11, lw=w,
                color=style.EDGE_ACTIVE, shrinkA=shrink, shrinkB=shrink, zorder=2, alpha=0.9,
            )
        )

    # ---- nodes
    if Y is None:
        colors = np.array([style.EDGE_INACTIVE] * N, dtype=object)
        colors[:] = "#9AA5B1"
    elif risk is None:
        colors = np.where(Y == 1, style.INFECTED, style.SUSCEPTIBLE)
    else:
        cmap = plt.get_cmap(style.RISK_CMAP)
        colors = np.array([style.INFECTED_DARK if y else cmap(0.08 + 0.85 * r)
                           for y, r in zip(Y, np.asarray(risk))], dtype=object)
    ax.scatter(pos[:, 0], pos[:, 1], s=node_size, c=list(colors), edgecolors="white",
               linewidths=1.5, zorder=3)
    if show_labels:
        for i in range(N):
            ax.text(*pos[i], str(i), ha="center", va="center", fontsize=7.5,
                    color="white", fontweight="bold", zorder=4)

    # ---- feature chips (offsets in inches so they do not depend on the data scale)
    if show_features and X is not None:
        K = X.shape[1]
        chip, gap = 4.4, 1.0  # points
        total = K * chip + (K - 1) * gap
        down = (np.sqrt(node_size) / 2 + chip / 2 + 2.0) / 72
        for k in range(K):
            dx = (-total / 2 + chip / 2 + k * (chip + gap)) / 72
            tr = ax.transData + ScaledTranslation(dx, -down, ax.figure.dpi_scale_trans)
            ax.scatter(pos[:, 0], pos[:, 1], s=chip**2, marker="s", transform=tr, zorder=3,
                       c=[style.FEATURE_ON if v else style.FEATURE_OFF for v in X[:, k]],
                       edgecolors="#777777", linewidths=0.5)

    if show_legend:
        handles = []
        if Y is not None:
            handles += [
                Line2D([], [], marker="o", ls="", color=style.SUSCEPTIBLE, label="susceptible"),
                Line2D([], [], marker="o", ls="", color=style.INFECTED, label="infected"),
                Line2D([], [], color=style.EDGE_ACTIVE, lw=2, label="active contact"),
            ]
        if X is not None and show_features:
            handles.append(Line2D([], [], marker="s", ls="", mfc=style.FEATURE_ON, mec="#777777",
                                  label="feature = 1 (chips $f_1..f_K$)"))
        if handles:
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                      ncol=len(handles), fontsize=7.5, handletextpad=0.3, columnspacing=1.0)
    if risk is not None and Y is not None:
        sm = plt.cm.ScalarMappable(cmap=style.RISK_CMAP, norm=plt.Normalize(0, 1))
        ax.figure.colorbar(sm, ax=ax, shrink=0.55, pad=0.01, label=r"$P(\mathrm{infected}_{t+1})$")

    pad = 0.18
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    ax.set_ylim(pos[:, 1].min() - pad - 0.06, pos[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    if title is not None:
        ax.set_title(title)
    return ax
