"""Plots of the 2TPRM template: the unrolled two-slice graph and the structure matrices."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from ..prm import CONTACT, EDGE_SETS, INTRA, SELF, TwoTPRM, fixed_edge_mask
from ..prm import forbidden_edge_mask
from . import style

NODE_W, NODE_H, ROW_DY, AGG_W, AGG_H = 1.7, 0.6, 0.95, 2.6, 0.5


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _bezier_mid(a, b, rad: float, frac: float = 0.5):
    """Point at parameter ``frac`` of matplotlib's ``arc3`` curve from ``a`` to ``b``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dx, dy = b - a
    ctrl = (a + b) / 2 + rad * np.array([dy, -dx])
    return (1 - frac) ** 2 * a + 2 * (1 - frac) * frac * ctrl + frac**2 * b


def _node(ax, xy, text, sub=None, face="white", edge="#333333", lw=1.2, ls="-",
          w=NODE_W, h=NODE_H, fontsize=11, color="black"):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       fc=face, ec=edge, lw=lw, ls=ls, zorder=3)
    )
    dy = 0.1 if sub is not None else 0.0
    ax.text(x, y + dy, text, ha="center", va="center", zorder=4, fontsize=fontsize, color=color)
    if sub is not None:
        ax.text(x, y - 0.15, sub, ha="center", va="center", zorder=4, fontsize=7.5, color="#555555")


def _group_box(ax, x, y_top, n_rows, title, title_below=False):
    """Class box (``Person`` / ``Contact``) around ``n_rows`` stacked nodes."""
    bottom = y_top - (n_rows - 1) * ROW_DY - NODE_H / 2 - 0.38
    height = (n_rows - 1) * ROW_DY + NODE_H + 0.5
    ax.add_patch(
        FancyBboxPatch((x - NODE_W / 2 - 0.3, bottom), NODE_W + 0.6, height,
                       boxstyle="round,pad=0.0,rounding_size=0.08", fc="white", ec="black", lw=1.4, zorder=1)
    )
    if title_below:
        ax.text(x, bottom - 0.1, title, ha="center", va="top", fontsize=10, fontweight="bold",
                style="italic", zorder=4)
    else:
        ax.text(x, bottom + height + 0.08, title, ha="center", va="bottom", fontsize=10,
                fontweight="bold", style="italic", zorder=4)
    return bottom, bottom + height


def _edge(ax, a, b, color, lw, rad, ls="-", alpha=0.95, shrink=2, zorder=2, head=True, mutation=13):
    ax.add_patch(
        FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>" if head else "-",
                        mutation_scale=mutation, lw=lw, color=color, ls=ls, alpha=alpha,
                        shrinkA=shrink, shrinkB=shrink, zorder=zorder)
    )


def _chip(ax, xy, text, value=None, vmax=1.0, color="#333333", fontsize=8.5):
    """White (or theta-tinted) label chip sitting on an edge."""
    face = "white"
    if value is not None:
        face = plt.get_cmap(style.THETA_CMAP)(0.5 + 0.5 * np.clip(value / max(vmax, 1e-9), -1, 1))
        face = tuple(0.55 * np.array(face[:3]) + 0.45) + (1.0,)
    ax.text(*xy, text, ha="center", va="center", fontsize=fontsize, color=color, zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", fc=face, ec="#888888", lw=0.6, alpha=0.97))


def _attr_label(a: int, K: int, sl: str) -> str:
    return rf"$\mathrm{{Inf}}_{{{sl}}}$" if a == K else rf"$f_{{{a + 1},{sl}}}$"


def plot_prm(
    prm: TwoTPRM,
    ax: Optional[plt.Axes] = None,
    show_theta: bool = True,
    show_beta: bool = True,
    theta_fmt: str = "{:+.2f}",
    title: Optional[str] = None,
):
    """Draw the epidemic 2TPRM in the style of the proposal's Fig. 1, with ``theta`` on the
    learned edges.

    ``Person`` and ``Contact`` boxes at slices ``t`` and ``t+1``. Green: learned intra-slice
    edges. Blue: learned inter-slice self edges. Red: learned parents of ``Inf`` through the
    aggregates ``K.Tgt.f`` (susceptibility) and ``gamma(K.Src.f)`` (infectivity). Black
    dashed: fixed dependencies (``Exists`` through ``Src.Inf`` / ``Tgt.Inf``, the number of
    infected neighbours, the persistence of the infection). Thin grey: inputs of the
    aggregates. Dotted grey: reference slots. The chip on an edge is ``theta`` (red tint =
    positive, blue = negative); the biases ``beta`` are printed in the ``t+1`` nodes.
    """
    K, n, inf = prm.K, prm.K + 1, prm.inf
    theta = prm.theta * prm.param_mask()
    vmax = max(float(np.abs(theta).max()), 1e-9)
    width = lambda t: 1.2 + 3.0 * abs(t) / vmax  # noqa: E731
    label = theta_fmt.format
    tgt = [k for k in range(K) if prm.G[SELF, inf, k]]  # susceptibility: K.Tgt.f_k -> Inf
    src = [k for k in range(K) if prm.G[CONTACT, inf, k]]  # infectivity: gamma(K.Src.f_k) -> Inf
    aggs = [("tgt", k) for k in tgt] + [("src", k) for k in src]

    ys = -np.arange(n) * ROW_DY
    y_inf = ys[inf]
    y_ex = min(y_inf - 2.4, y_inf - 0.85 - 0.72 * len(aggs))  # Exists / gamma(Exists) row
    X0, X1, XM = 0.0, 8.8, 4.4
    if ax is None:
        _, ax = plt.subplots(figsize=(12.5, 4.6 + 0.75 * (n + len(aggs))))

    # ---- class boxes
    for x, sl in ((X0, "t"), (X1, "t+1")):
        _group_box(ax, x, ys[0], n, rf"Person ($\mathit{{{sl}}}$)")
        _group_box(ax, x, y_ex, 1, rf"Contact ($\mathit{{{sl}}}$)", title_below=True)
    p_bottom = y_inf - NODE_H / 2 - 0.38

    # ---- aggregate nodes
    agg_xy = {}
    for i, (kind, k) in enumerate(aggs):
        agg_xy[(kind, k)] = (XM, y_inf - 0.85 - 0.72 * i)
    agg_xy[("ex", 0)] = (XM, y_ex)

    # ---- left -> right edges (collected so that shared end points can be fanned out)
    edges = []

    def add(a, aw, b, bw, **kw):
        edges.append(dict(a=a, aw=aw, b=b, bw=bw, **kw))

    hw = NODE_W / 2
    for b, a in zip(*np.nonzero(prm.G[SELF])):  # blue: A_t -> f_{t+1}  (not the Inf row)
        if b == inf:
            continue
        t = theta[SELF, b, a]
        add((X0, ys[a]), hw, (X1, ys[b]), hw, color=style.EDGE_COLORS["self"], lw=width(t),
            rad=-(0.17 + 0.035 * a), text=label(t), value=t)
    add((X0, y_inf), hw, (X1, y_inf), hw, color=style.GATE_COLOR, lw=1.8, rad=0.0, ls=(0, (5, 3)),
        text="persistence", value=None, small=True)
    for (kind, k), xy in agg_xy.items():  # red / black-dashed into Inf_{t+1}
        if kind == "ex":
            add(xy, AGG_W / 2, (X1, y_inf), hw, color=style.GATE_COLOR, lw=1.8, rad=-0.05,
                ls=(0, (5, 3)), text=None, value=None)
            continue
        t = theta[SELF, inf, k] if kind == "tgt" else theta[CONTACT, inf, k]
        add(xy, AGG_W / 2, (X1, y_inf), hw, color=style.EDGE_COLORS["contact"], lw=width(t),
            rad=0.08 if xy[1] < y_inf else -0.08, text=label(t), value=t)
    for xy in agg_xy.values():  # thin grey: Exists_t -> aggregate inputs
        add((X0, y_ex), hw, xy, AGG_W / 2, color="#9A9A9A", lw=0.9, rad=0.0, text=None, value=None,
            grey=True)

    def fan(key):
        groups = {}
        for e in edges:
            groups.setdefault(e[key], []).append(e)
        other = "b" if key == "a" else "a"
        for es in groups.values():
            es.sort(key=lambda e: -e[other][1])
            for i, e in enumerate(es):
                e[key + "_off"] = (i - (len(es) - 1) / 2) * min(0.2, 0.55 / max(len(es), 1))

    fan("a")
    fan("b")
    fracs = [0.5, 0.32, 0.68, 0.42, 0.58]
    k_lab = 0
    for e in edges:
        pa = (e["a"][0] + e["aw"], e["a"][1] + e["a_off"])
        pb = (e["b"][0] - e["bw"], e["b"][1] + e["b_off"])
        _edge(ax, pa, pb, e["color"], e["lw"], e["rad"], ls=e.get("ls", "-"),
              head=not e.get("grey"), zorder=1 if e.get("grey") else 2)
        if show_theta and e["text"] is not None:
            frac = 0.3 if e["color"] == style.EDGE_COLORS["contact"] else 0.25 + 0.5 * ((k_lab * 0.618) % 1.0)
            if e.get("small"):
                frac = 0.5
            k_lab += 1
            _chip(ax, _bezier_mid(pa, pb, e["rad"], frac), e["text"], e["value"], vmax,
                  color=style.FIXED_COLOR if e.get("small") else "#333333",
                  fontsize=7.5 if e.get("small") else 8.5)

    # ---- intra-slice edges (green): straight between neighbours, curved otherwise
    for b, a in zip(*np.nonzero(prm.G[INTRA])):
        t = theta[INTRA, b, a]
        for x, sl, side in ((X0, "t", -1), (X1, "t+1", +1)):
            ya, yb = ys[a], ys[b]
            if abs(a - b) == 1:  # vertical arrow in the gap between adjacent nodes
                sgn = -1 if yb < ya else 1
                pa, pb, rad = (x, ya + sgn * NODE_H / 2), (x, yb - sgn * NODE_H / 2), 0.0
                chip_xy = (x + NODE_W / 2 + 0.28, (ya + yb) / 2)
            else:
                pa, pb = (x + side * hw, ya), (x + side * hw, yb)
                rad = side * (0.45 if ya < yb else -0.45)
                chip_xy = _bezier_mid(pa, pb, rad)
            _edge(ax, pa, pb, style.EDGE_COLORS["intra"], width(t), rad, alpha=0.95 if sl == "t+1" else 0.6)
            if show_theta and sl == "t+1":
                _chip(ax, chip_xy, label(t), t, vmax)

    # ---- Exists (deterministic) and the fixed Src.Inf / Tgt.Inf dependencies
    for x, sl in ((X0, "t"), (X1, "t+1")):
        _node(ax, (x, y_ex), rf"$\mathrm{{Exists}}_{{{sl}}}$")
        for dx, lab in ((-0.38, "Src.Inf"), (0.38, "Tgt.Inf")):
            _edge(ax, (x + dx, y_inf - NODE_H / 2 - 0.02), (x + dx, y_ex + NODE_H / 2 + 0.02),
                  style.GATE_COLOR, 1.3, 0.0, ls=(0, (4, 2.5)), shrink=0, mutation=9)
            ax.text(x + dx, (y_inf + y_ex) / 2 + 0.15 + (0.0 if dx < 0 else 0.0), lab, ha="center", va="center",
                    fontsize=6.5, color="#555555", zorder=5, rotation=90,
                    bbox=dict(fc="white", ec="none", pad=0.4))

    # ---- reference slots (dotted grey): previous (top / bottom) and Src / Tgt (sides)
    def dotted(a, b, rad, text, frac=0.5):
        _edge(ax, a, b, "#8C8C8C", 1.1, rad, ls=(0, (1, 2)), shrink=0, mutation=9)
        ax.text(*_bezier_mid(a, b, rad, frac), text, ha="center", va="center", fontsize=7,
                color="#777777", style="italic", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))

    y_top = ys[0] + NODE_H / 2 + 0.75
    dotted((X1, y_top), (X0, y_top), 0.1, "previous")
    y_bot = p_bottom - 1.0 - (y_inf - y_ex) + 0.0
    y_bot = y_ex - NODE_H / 2 - 0.38 - 0.55
    dotted((X0, y_bot), (X1, y_bot), 0.1, "previous")
    for x, s, names_ in ((X0, -1, ("Tgt", "Src")), (X1, +1, ("Src", "Tgt"))):
        xe = x + s * (NODE_W / 2 + 0.3)
        for rad, nm in zip((0.32, 0.62), names_):
            dotted((xe, y_ex), (xe, y_inf), s * rad * (1 if True else -1), nm)

    # ---- aggregates and nodes drawn last
    for (kind, k), xy in agg_xy.items():
        text = {"tgt": rf"$K.Tgt.f_{{{k + 1}}}$", "src": rf"$\gamma(K.Src.f_{{{k + 1}}})$",
                "ex": r"$\gamma(K.Exists)$"}[kind]
        _node(ax, xy, text, face="white", edge="#555555", lw=1.0, ls=(0, (4, 2)), w=AGG_W, h=AGG_H,
              fontsize=9.5, color="#333333")
    p_base = _sigmoid(prm.beta[inf])
    for a in range(n):
        face = "#FDECEA" if a == inf else "white"
        sub = None
        if show_beta:
            sub = rf"$\beta$ = {prm.beta[a]:+.2f}" + (rf"  ($\sigma$ = {p_base:.2f})" if a == inf else "")
        _node(ax, (X0, ys[a]), _attr_label(a, K, "t"), face=face)
        _node(ax, (X1, ys[a]), _attr_label(a, K, "t+1"), sub=sub, face=face)

    handles = [
        Line2D([], [], color=style.EDGE_COLORS["intra"], lw=3, label="intra-slice $A_{t+1}\\to f_{t+1}$"),
        Line2D([], [], color=style.EDGE_COLORS["self"], lw=3, label="self $A_t\\to f_{t+1}$"),
        Line2D([], [], color=style.EDGE_COLORS["contact"], lw=3, label="susceptibility / infectivity $\\to$ Inf"),
        Line2D([], [], color=style.GATE_COLOR, lw=1.8, ls="--", label="fixed"),
        Line2D([], [], color="#9A9A9A", lw=1, label="aggregate input"),
        Line2D([], [], color="#8C8C8C", lw=1.2, ls=":", label="reference slot"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=6,
              fontsize=8, handlelength=2.0, columnspacing=1.2)
    ax.set_xlim(X0 - 3.0, X1 + 3.0)
    ax.set_ylim(y_bot - 0.9, y_top + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        title or f"Ground-truth 2TPRM  (K={K}; chip = $\\theta$, tinted by its sign)", loc="left")
    return ax


def plot_structure(prm: TwoTPRM, axes=None, annotate: bool = True, figsize=None):
    """Three heatmaps (intra / self / contact) of ``theta`` with rows = child, cols = parent.

    Cell categories: coloured = edge present (value ``theta``), white = free but absent,
    grey hatched = forbidden by construction, black = fixed transmission gate.
    """
    K, names = prm.K, prm.attribute_names
    n = K + 1
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=figsize or (4.1 * 3, 4.3), constrained_layout=True)
    else:
        fig = axes[0].figure
    forbidden, fixed = forbidden_edge_mask(K), fixed_edge_mask(K)
    theta = prm.theta * prm.param_mask()
    vmax = max(float(np.abs(theta).max()), 1e-9)
    cmap = plt.get_cmap(style.THETA_CMAP)
    sub = {
        INTRA: r"intra  ($A_{t+1}\to B_{t+1}$)",
        SELF: r"self  ($A_t\to B_{t+1}$)",
        CONTACT: r"contact  ($A_{j,t}\to B_{i,t+1}$)",
    }
    for e, ax in zip((INTRA, SELF, CONTACT), axes):
        for b in range(n):
            for a in range(n):
                xy = (a - 0.5, b - 0.5)
                if fixed[e, b, a]:
                    ax.add_patch(Rectangle(xy, 1, 1, fc=style.GATE_COLOR, ec="white", lw=1.5))
                    if annotate:
                        ax.text(a, b, "gate", ha="center", va="center", color="white", fontsize=8)
                elif forbidden[e, b, a]:
                    ax.add_patch(Rectangle(xy, 1, 1, fc="#EDEDED", ec="white", lw=1.5,
                                           hatch="////", alpha=0.9))
                elif prm.G[e, b, a]:
                    t = theta[e, b, a]
                    ax.add_patch(Rectangle(xy, 1, 1, fc=cmap(0.5 + 0.5 * t / vmax), ec="white", lw=1.5))
                    if annotate:
                        ax.text(a, b, f"{t:+.2f}", ha="center", va="center", fontsize=8.5)
                else:
                    ax.add_patch(Rectangle(xy, 1, 1, fc="white", ec="#DDDDDD", lw=1.0))
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(n), names, rotation=45, ha="right")
        ax.set_yticks(range(n), names)
        ax.set_xlabel("parent $A$")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(sub[e], fontsize=10)
    axes[0].set_ylabel("child $B$")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-vmax, vmax))
    fig.colorbar(sm, ax=list(axes), shrink=0.7, pad=0.02, label=r"$\theta$")
    return axes
