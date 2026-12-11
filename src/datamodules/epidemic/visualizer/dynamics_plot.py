"""How the epidemic, the active contacts and the features evolve over time."""

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from . import style
from .analysis import active_contacts, first_infection_time
from .contact_plot import contact_layout, plot_contact_graph


def _snapshot_title(t, Y_t, contact):
    n_active = len(active_contacts(contact, Y_t))
    return f"t = {t}   infected {int(Y_t.sum())}/{len(Y_t)}   active contacts {n_active}"


def plot_snapshots(
    contact,
    X,
    Y,
    times: Optional[Sequence[int]] = None,
    ncols: int = 4,
    pos: Optional[np.ndarray] = None,
    panel_size: float = 3.6,
    **kwargs,
):
    """Grid of contact-graph snapshots of one epidemic (``X [T, N, K]``, ``Y [T, N]``)."""
    X, Y = np.asarray(X), np.asarray(Y)
    T = Y.shape[0]
    if times is None:
        times = np.unique(np.linspace(0, T - 1, min(T, 8)).round().astype(int))
    times = list(times)
    pos = contact_layout(contact) if pos is None else pos
    nrows = int(np.ceil(len(times) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows + 0.3 * nrows),
                             squeeze=False, constrained_layout=True)
    kwargs.setdefault("show_labels", False)
    for ax, t in zip(axes.ravel(), times):
        plot_contact_graph(contact, X[t], Y[t], pos=pos, ax=ax, show_legend=False, **kwargs)
        ax.set_title(_snapshot_title(t, Y[t], contact), fontsize=9)
    for ax in axes.ravel()[len(times):]:
        ax.axis("off")
    return fig


def animate_epidemic(
    contact,
    X,
    Y,
    pos: Optional[np.ndarray] = None,
    interval: int = 700,
    figsize=(6.4, 6.6),
    **kwargs,
):
    """``FuncAnimation`` over the ``T`` slices of one epidemic. In a notebook display with
    ``HTML(anim.to_jshtml())``; save with ``anim.save('x.gif', writer='pillow')``."""
    X, Y = np.asarray(X), np.asarray(Y)
    pos = contact_layout(contact) if pos is None else pos
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    def draw(t):
        ax.clear()
        plot_contact_graph(contact, X[t], Y[t], pos=pos, ax=ax, title=_snapshot_title(t, Y[t], contact), **kwargs)
        return []

    anim = FuncAnimation(fig, draw, frames=Y.shape[0], interval=interval, blit=False)
    plt.close(fig)  # avoid a duplicate static figure in notebooks
    return anim


def animate_epidemics(
    contact,
    Xs: Sequence,
    Ys: Sequence,
    titles: Optional[Sequence[str]] = None,
    pos: Optional[np.ndarray] = None,
    ncols: Optional[int] = None,
    panel_size: float = 3.6,
    interval: int = 700,
    **kwargs,
):
    """Side-by-side ``FuncAnimation`` of several epidemics on the same ``G_C``, all at the
    same slice ``t`` in every frame (``Xs[e] [T, N, K]``, ``Ys[e] [T, N]``). Display with
    ``HTML(anim.to_jshtml())``."""
    Xs, Ys = [np.asarray(x) for x in Xs], [np.asarray(y) for y in Ys]
    E, T = len(Ys), Ys[0].shape[0]
    titles = list(titles) if titles is not None else [f"epidemic {e}" for e in range(E)]
    pos = contact_layout(contact) if pos is None else pos
    ncols = ncols or E
    nrows = int(np.ceil(E / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows + 0.9),
                             squeeze=False, constrained_layout=True)
    axes = axes.ravel()
    for ax in axes[E:]:
        ax.axis("off")
    kwargs.setdefault("show_labels", False)
    handles = [
        Line2D([], [], marker="o", ls="", color=style.SUSCEPTIBLE, label="susceptible"),
        Line2D([], [], marker="o", ls="", color=style.INFECTED, label="infected"),
        Line2D([], [], color=style.EDGE_ACTIVE, lw=2, label="active contact"),
        Line2D([], [], marker="s", ls="", mfc=style.FEATURE_ON, mec="#777777",
               label="feature = 1 (chips $f_1..f_K$)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8.5)

    def draw(t):
        for ax, X, Y, name in zip(axes, Xs, Ys, titles):
            ax.clear()
            plot_contact_graph(contact, X[t], Y[t], pos=pos, ax=ax, show_legend=False, **kwargs)
            ax.set_title(f"{name}\ninfected {int(Y[t].sum())}/{Y.shape[1]}", fontsize=10)
        fig.suptitle(f"t = {t}", fontweight="bold")
        return []

    anim = FuncAnimation(fig, draw, frames=T, interval=interval, blit=False)
    plt.close(fig)
    return anim


def plot_timeline(X, Y, axes=None, sort: bool = True, feature_names: Optional[Sequence[str]] = None):
    """Individuals x time heatmaps of every feature and of the infection (one epidemic).

    Individuals are ordered by first infection time so that the epidemic front is visible.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    T, N, K = X.shape
    names = list(feature_names) if feature_names is not None else style.feature_names(K)
    order = np.argsort(first_infection_time(Y), kind="stable") if sort else np.arange(N)
    panels = [X[:, order, k].T for k in range(K)] + [Y[:, order].T]
    titles = names + ["Inf"]
    if axes is None:
        fig, axes = plt.subplots(1, K + 1, figsize=(2.5 * (K + 1) + 0.6, 3.8), sharey=True,
                                 constrained_layout=True)
    axes = np.atleast_1d(axes)
    feat_cmap = LinearSegmentedColormap.from_list("feat", [style.FEATURE_OFF, style.FEATURE_ON])
    inf_cmap = LinearSegmentedColormap.from_list("inf", [style.SUSCEPTIBLE, style.INFECTED])
    for k, (ax, mat, name) in enumerate(zip(axes, panels, titles)):
        ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=1,
                  cmap=inf_cmap if name == "Inf" else feat_cmap)
        ax.set_title(name)
        ax.set_xlabel("time $t$")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("individual (sorted by infection time)" if sort else "individual")
    return axes


def plot_epidemic_curves(Y, ax: Optional[plt.Axes] = None, label: Optional[str] = None, color=None):
    """Fraction infected over time for ``Y [n_epidemics, T, N]`` (thin = each epidemic,
    thick = mean)."""
    Y = np.asarray(Y)
    if Y.ndim == 2:
        Y = Y[None]
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.6))
    frac = Y.mean(-1)
    color = color or style.INFECTED
    for f in frac:
        ax.plot(f, color=color, alpha=0.15, lw=0.8)
    ax.plot(frac.mean(0), color=color, lw=2.6, label=label)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("fraction infected")
    ax.set_ylim(0, 1.02)
    ax.set_title("Epidemic curves")
    return ax


def plot_feature_prevalence(X, ax: Optional[plt.Axes] = None, feature_names: Optional[Sequence[str]] = None):
    """Mean value of every feature over time for ``X [n_epidemics, T, N, K]`` (shaded = std
    across epidemics)."""
    X = np.asarray(X)
    if X.ndim == 3:
        X = X[None]
    K = X.shape[-1]
    names = list(feature_names) if feature_names is not None else style.feature_names(K)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.6))
    per_epi = X.mean(2)  # [E, T, K]
    cmap = plt.get_cmap("viridis")
    for k in range(K):
        c = cmap(k / max(K - 1, 1) * 0.85)
        m, s = per_epi[..., k].mean(0), per_epi[..., k].std(0)
        ax.plot(m, color=c, lw=2, label=names[k])
        ax.fill_between(np.arange(len(m)), m - s, m + s, color=c, alpha=0.15)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("feature prevalence")
    ax.set_ylim(0, 1)
    ax.set_title("Feature dynamics")
    ax.legend(ncol=min(K, 4), fontsize=8)
    return ax
