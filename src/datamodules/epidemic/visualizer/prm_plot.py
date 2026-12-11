"""Plots of the 2TPRM template: the two-slice diagram and the structure matrices."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path

from ..prm import CONTACT, EDGE_SETS, INTRA, SELF, TwoTPRM, fixed_edge_mask
from ..prm import forbidden_edge_mask
from . import style

NODE_W, NODE_H, ROW_DY, AGG_H = 1.9, 0.62, 1.1, 0.55
FIXED_LS = (0, (4, 2.5))
DOTTED_LS = (0, (1, 2))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _dir(angle: float) -> np.ndarray:
    a = np.deg2rad(angle)
    return np.array([np.cos(a), np.sin(a)])


def _cubic(p0, p1, out: float, into: float, k: float = 0.4):
    """Control points of a TikZ-like ``to[out=.., in=..]`` cubic from ``p0`` to ``p1``."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = k * np.linalg.norm(p1 - p0)
    return p0, p0 + d * _dir(out), p1 + d * _dir(into), p1


def _cubic_point(ctrl, frac: float) -> np.ndarray:
    a, b, c, d = ctrl
    s = 1 - frac
    return s**3 * a + 3 * s**2 * frac * b + 3 * s * frac**2 * c + frac**3 * d


def _curve(ax, ctrl, color, lw=1.4, ls="-", head=True, mutation=13, zorder=2, alpha=1.0):
    path = Path(np.array(ctrl), [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>" if head else "-", mutation_scale=mutation,
                                 lw=lw, color=color, ls=ls, alpha=alpha, zorder=zorder,
                                 shrinkA=0, shrinkB=0))


def _polyline(ax, pts, color, lw=1.1, ls=DOTTED_LS, mutation=10):
    pts = np.asarray(pts, float)
    path = Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=mutation, lw=lw,
                                 color=color, ls=ls, zorder=2, shrinkA=0, shrinkB=0))


def _node(ax, xy, text, sub=None, face="white", edge="#222222", lw=1.0, ls="-",
          w=NODE_W, h=NODE_H, fontsize=11, color="black", style_="normal"):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.12",
                       fc=face, ec=edge, lw=lw, ls=ls, zorder=3)
    )
    dy = 0.1 if sub is not None else 0.0
    ax.text(x, y + dy, text, ha="center", va="center", zorder=4, fontsize=fontsize, color=color,
            style=style_)
    if sub is not None:
        ax.text(x, y - 0.17, sub, ha="center", va="center", zorder=4, fontsize=7.5, color="#555555")


def _chip(ax, xy, text, value=None, vmax=1.0, fontsize=8.5):
    """Label chip with ``theta`` sitting on an edge (tinted by the sign of ``value``)."""
    face = "white"
    if value is not None:
        face = plt.get_cmap(style.THETA_CMAP)(0.5 + 0.5 * np.clip(value / max(vmax, 1e-9), -1, 1))
        face = tuple(0.55 * np.array(face[:3]) + 0.45) + (1.0,)
    ax.text(*xy, text, ha="center", va="center", fontsize=fontsize, color="#222222", zorder=6,
            bbox=dict(boxstyle="round,pad=0.18", fc=face, ec="#888888", lw=0.6, alpha=0.97))


def _ref_label(ax, xy, text):
    ax.text(*xy, text, ha="center", va="center", fontsize=7.5, color="#7A7A7A", style="italic",
            zorder=6, bbox=dict(fc="white", ec="none", pad=0.5))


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
    """Draw the epidemic 2TPRM like Fig. 1 of the proposal (Sec. 1.3.2), with ``theta``.

    One ``Person`` box per slice holds the attributes and the set-valued reference slot
    ``Contacts`` (dotted). Below, between the slices, the aggregates over the neighbours
    ``K = previous.Contacts``: ``gamma(K.Inf)`` and ``gamma(K.f_k)`` for every infectivity
    parent. Green: intra-slice edges. Blue: inter-slice self edges. Orange: susceptibility
    edges ``Person.previous.f_k -> Inf``. Red: infectivity edges ``gamma(K.f_k) -> Inf``.
    Black dashed: fixed parents of ``Inf`` (persistence and the number of infected
    neighbours). Thin grey: inputs of the aggregates. Dotted grey: reference slots
    (``previous``; the ``Contacts`` loops show that the slot refers to other ``Person``
    objects). The chip on an edge is ``theta`` (red tint = positive, blue = negative); the
    biases ``beta`` are printed in the ``t+1`` nodes. The interaction weights ``theta_S`` of
    the non-linear CPD are not drawn.
    """
    K, n, inf = prm.K, prm.K + 1, prm.inf
    theta = prm.theta * prm.param_mask()
    vmax = max(float(np.abs(theta).max()), 1e-9)
    width = lambda t: 1.1 + 2.6 * abs(t) / vmax  # noqa: E731
    label = theta_fmt.format
    col = style.EDGE_COLORS
    hw = NODE_W / 2

    # ---- geometry
    X0, X1 = 0.0, 9.5
    XM = (X0 + X1) / 2
    ys = -np.arange(n + 1) * ROW_DY  # rows 0..K-1 features, K = Inf, K+1 = Contacts
    y_inf, y_con = ys[inf], ys[n]
    box_half = hw + 0.35
    box_top = ys[0] + NODE_H / 2 + 0.6
    box_bot = y_con - NODE_H / 2 - 0.3
    src = [k for k in range(K) if prm.G[CONTACT, inf, k]]  # infectivity parents
    aggs = [K] + src  # gamma(K.Inf) first, then gamma(K.f_k)
    agg_w = {a: 1.55 if a == K else 1.75 for a in aggs}
    agg_xy = {a: (XM, box_bot - 0.55 - 0.78 * i) for i, a in enumerate(aggs)}
    y_low = agg_xy[aggs[-1]][1] - AGG_H / 2
    if ax is None:
        _, ax = plt.subplots(figsize=(12.5, 3.2 + 0.85 * (n + 1 + len(aggs))))

    # ---- class boxes
    for x, sl in ((X0, "t"), (X1, "t+1")):
        ax.add_patch(Rectangle((x - box_half, box_bot), 2 * box_half, box_top - box_bot,
                               fc="white", ec="black", lw=1.4, zorder=1))
        ax.text(x, box_top - 0.3, rf"$\mathbf{{\mathit{{Person}}}}$ ($\mathit{{{sl}}}$)",
                ha="center", va="center", fontsize=10.5, zorder=4)

    # ---- left -> right edges, collected so that shared end points can be fanned out
    edges = []

    def add(a_key, a_xy, b_key, b_xy, **kw):
        edges.append(dict(a_key=a_key, a=np.array(a_xy, float), b_key=b_key, b=np.array(b_xy, float), **kw))

    for b, a in zip(*np.nonzero(prm.G[SELF])):
        if b == inf:  # orange: susceptibility A_{i,t} -> Inf_{i,t+1}
            t = theta[SELF, b, a]
            add(("L", a), (X0 + hw, ys[a]), ("R", b), (X1 - hw, ys[b]), color=col["susceptibility"],
                lw=width(t), text=label(t), value=t, straight=True)
        else:  # blue: inter-slice self A_{i,t} -> f_{i,t+1}
            t = theta[SELF, b, a]
            add(("L", a), (X0 + hw, ys[a]), ("R", b), (X1 - hw, ys[b]), color=col["self"],
                lw=width(t), text=label(t), value=t, straight=a == b)
    add(("L", inf), (X0 + hw, y_inf), ("R", inf), (X1 - hw, y_inf), color=style.GATE_COLOR, lw=1.3,
        ls=FIXED_LS, text=None, straight=True)
    for a in aggs:  # into Inf_{t+1}: dashed from gamma(K.Inf), red from gamma(K.f_k)
        xy = (agg_xy[a][0] + agg_w[a] / 2, agg_xy[a][1])
        if a == K:
            add(("A", a), xy, ("R", inf), (X1 - hw, y_inf), color=style.GATE_COLOR, lw=1.3,
                ls=FIXED_LS, text=None, agg=True)
        else:
            t = theta[CONTACT, inf, a]
            add(("A", a), xy, ("R", inf), (X1 - hw, y_inf), color=col["contact"], lw=width(t),
                text=label(t), value=t, agg=True)

    # fan out: spread the end points that share a node along its side
    for key, end in (("a_key", "a"), ("b_key", "b")):
        groups = {}
        for e in edges:
            groups.setdefault(e[key], []).append(e)
        other = "b" if end == "a" else "a"
        for es in groups.values():
            es.sort(key=lambda e: -e[other][1])
            span = min(NODE_H * 0.7, 0.16 * (len(es) - 1))
            for i, e in enumerate(es):
                off = 0.0 if len(es) == 1 else span * (0.5 - i / (len(es) - 1))
                e[end] = e[end] + np.array([0.0, off])

    fracs = [0.22, 0.5, 0.78, 0.36, 0.64]
    for i, e in enumerate(edges):
        if e.get("straight"):
            ctrl = (e["a"], e["a"] + (e["b"] - e["a"]) / 3, e["a"] + 2 * (e["b"] - e["a"]) / 3, e["b"])
        elif e.get("agg"):
            ctrl = _cubic(e["a"], e["b"], 0, 200, k=0.45)
        else:
            ctrl = _cubic(e["a"], e["b"], 0, 180, k=0.4)
        _curve(ax, ctrl, e["color"], e["lw"], ls=e.get("ls", "-"))
        if show_theta and e["text"] is not None:
            frac = 0.2 if e.get("agg") else fracs[i % len(fracs)]
            _chip(ax, _cubic_point(ctrl, frac), e["text"], e["value"], vmax)

    # ---- aggregate inputs: thin grey from the attributes of the neighbours, dotted from Contacts
    for i, a in enumerate(aggs):
        ax_, ay = agg_xy[a]
        tip = np.array([ax_ - agg_w[a] / 2, ay])
        p0 = np.array([X0 + hw, ys[a] - 0.12])
        _curve(ax, _cubic(p0, tip + [0, 0.07], -20, 180, k=0.45), style.AGG_INPUT_COLOR, 0.8,
               mutation=9, zorder=1)
        c0 = np.array([X0 + 0.15 * (i - (len(aggs) - 1) / 2), y_con - NODE_H / 2])
        _curve(ax, _cubic(c0, tip - [0, 0.07], -90, 180, k=0.5), style.REFERENCE_COLOR, 1.0,
               ls=DOTTED_LS, mutation=9, zorder=1)

    # ---- intra-slice edges (green), in both slices
    for b, a in zip(*np.nonzero(prm.G[INTRA])):
        t = theta[INTRA, b, a]
        for x, side in ((X0, -1), (X1, +1)):
            ya, yb = ys[a], ys[b]
            if abs(a - b) == 1:  # vertical arrow between adjacent nodes
                sgn = 1 if yb > ya else -1
                p0, p1 = np.array([x, ya + sgn * NODE_H / 2]), np.array([x, yb - sgn * NODE_H / 2])
                ctrl = (p0, p0 + (p1 - p0) / 3, p0 + 2 * (p1 - p0) / 3, p1)
                chip_xy = (x + side * 0.0 + 0.42, (ya + yb) / 2)
            else:  # curve along the inner side of the box
                p0, p1 = (x - side * hw, ya), (x - side * hw, yb)
                ang = 0 if side < 0 else 180
                ctrl = _cubic(p0, p1, ang, ang, k=0.35)
                chip_xy = _cubic_point(ctrl, 0.5)
            _curve(ax, ctrl, col["intra"], width(t), mutation=11)
            if show_theta and x == X1:
                _chip(ax, chip_xy, label(t), t, vmax)

    # ---- reference slots (dotted grey)
    y_prev = box_top + 0.55
    _polyline(ax, [(X1, box_top), (X1, y_prev), (X0, y_prev), (X0, box_top)], style.REFERENCE_COLOR)
    _ref_label(ax, (XM, y_prev + 0.18), "previous")
    for x, s in ((X0, -1), (X1, +1)):  # Contacts -> Person loop on the outer side
        p0 = (x + s * hw, y_con)
        p1 = (x + s * box_half, ys[1] if n > 2 else ys[0])
        ctrl = _cubic(p0, p1, 90 - s * 90, 90 - s * 90, k=0.6)
        _curve(ax, ctrl, style.REFERENCE_COLOR, 1.1, ls=DOTTED_LS, mutation=10)
        _ref_label(ax, _cubic_point(ctrl, 0.5), "Contacts")

    # ---- nodes, drawn last
    for a in aggs:
        text = r"$\gamma(K.\mathrm{Inf})$" if a == K else rf"$\gamma(K.f_{{{a + 1}}})$"
        _node(ax, agg_xy[a], text, edge="#444444", lw=0.9, ls=FIXED_LS, w=agg_w[a], h=AGG_H,
              fontsize=10)
    p_base = _sigmoid(prm.beta[inf])
    for x, sl in ((X0, "t"), (X1, "t+1")):
        for a in range(n):
            sub = None
            if show_beta and sl == "t+1":
                sub = rf"$\beta$ = {prm.beta[a]:+.2f}" + (rf"  ($\sigma$ = {p_base:.2f})" if a == inf else "")
            _node(ax, (x, ys[a]), _attr_label(a, K, sl), sub=sub)
        _node(ax, (x, y_con), "Contacts", ls=DOTTED_LS, lw=1.4, color="#666666", style_="italic",
              fontsize=10)

    handles = [
        Line2D([], [], color=col["intra"], lw=2.5, label="intra-slice"),
        Line2D([], [], color=col["self"], lw=2.5, label="inter-slice self"),
        Line2D([], [], color=col["susceptibility"], lw=2.5, label="susceptibility"),
        Line2D([], [], color=col["contact"], lw=2.5, label="infectivity"),
        Line2D([], [], color=style.GATE_COLOR, lw=1.3, ls="--", label="fixed"),
        Line2D([], [], color=style.AGG_INPUT_COLOR, lw=0.9, label="aggregate input"),
        Line2D([], [], color=style.REFERENCE_COLOR, lw=1.2, ls=":", label="reference slot"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=7,
              fontsize=8, handlelength=2.0, columnspacing=1.1)
    ax.set_xlim(X0 - box_half - 1.9, X1 + box_half + 1.9)
    ax.set_ylim(y_low - 0.35, y_prev + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or rf"Ground-truth 2TPRM  ({K} features, $K$ = previous.Contacts; chip = $\theta$)",
                 loc="left")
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
