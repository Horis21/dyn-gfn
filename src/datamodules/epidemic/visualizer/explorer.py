"""One-stop entry point: ``EpidemicVisualizer(datamodule)``."""

from typing import Optional, Sequence

import numpy as np
import torch

from ..prm import TwoTPRM
from .analysis import infection_risk, transmission_probs
from .contact_plot import contact_layout, plot_contact_graph
from .dynamics_plot import (
    animate_epidemic,
    plot_epidemic_curves,
    plot_feature_prevalence,
    plot_snapshots,
    plot_timeline,
)
from .prm_plot import plot_prm, plot_structure
from .style import apply_style


def _np(a):
    return a.numpy() if isinstance(a, torch.Tensor) else np.asarray(a)


class EpidemicVisualizer:
    """Bundle a ground-truth ``prm`` with simulated data and expose every plot as a method.

    Build it from a datamodule (``EpidemicVisualizer(dm)``) or from raw arrays
    (``EpidemicVisualizer(prm=prm, contact=C, X=X, Y=Y)`` with ``X [E, T, N, K]``,
    ``Y [E, T, N]`` and ``contact [N, N]`` or ``[E, N, N]``). Every method returns the
    matplotlib figure / axes / animation, so it can be saved or tweaked further.
    """

    def __init__(self, datamodule=None, prm: Optional[TwoTPRM] = None, contact=None, X=None, Y=None, seed: int = 0):
        if datamodule is not None:
            prm, contact, X, Y = datamodule.prm, datamodule.contact, datamodule.X, datamodule.Y
        if prm is None:
            raise ValueError("Give a datamodule or a prm")
        apply_style()
        self.prm = prm
        self.contact = None if contact is None else _np(contact)
        self.X = None if X is None else _np(X)
        self.Y = None if Y is None else _np(Y)
        self.seed = seed
        self._layouts = {}

    # ------------------------------------------------------------------- helpers
    def contact_of(self, epidemic: int = 0) -> np.ndarray:
        """``G_C`` of one epidemic (the shared one if the graph is shared)."""
        return self.contact if self.contact.ndim == 2 else self.contact[epidemic]

    def layout(self, epidemic: int = 0) -> np.ndarray:
        key = 0 if self.contact.ndim == 2 else epidemic
        if key not in self._layouts:
            self._layouts[key] = contact_layout(self.contact_of(epidemic), self.seed)
        return self._layouts[key]

    # --------------------------------------------------------------------- model
    def model(self, **kwargs):
        """The 2TPRM template with ``theta`` on the edges."""
        return plot_prm(self.prm, **kwargs)

    def structure(self, **kwargs):
        """``G`` / ``theta`` as three heatmaps (intra, self, contact)."""
        return plot_structure(self.prm, **kwargs)

    # ------------------------------------------------------------- contact graph
    def graph(self, epidemic: int = 0, t: Optional[int] = 0, risk: bool = False, transmission: bool = False, **kwargs):
        """``G_C`` at slice ``t`` (nodes = infection, chips = features, red arrows = active
        contacts). ``risk=True`` colours susceptible nodes by their next-step infection
        probability, ``transmission=True`` scales active arrows by ``p_ji``."""
        c, X_t, Y_t = self.contact_of(epidemic), self.X[epidemic, t], self.Y[epidemic, t]
        if risk:
            kwargs["risk"] = infection_risk(self.prm, X_t, Y_t, c)
        if transmission:
            kwargs["transmission"] = transmission_probs(self.prm, X_t, Y_t, c)
        kwargs.setdefault("title", f"epidemic {epidemic}, t = {t}")
        return plot_contact_graph(c, X_t, Y_t, pos=self.layout(epidemic), **kwargs)

    # ------------------------------------------------------------------ dynamics
    def snapshots(self, epidemic: int = 0, times: Optional[Sequence[int]] = None, **kwargs):
        return plot_snapshots(self.contact_of(epidemic), self.X[epidemic], self.Y[epidemic],
                              times=times, pos=self.layout(epidemic), **kwargs)

    def animate(self, epidemic: int = 0, **kwargs):
        return animate_epidemic(self.contact_of(epidemic), self.X[epidemic], self.Y[epidemic],
                                pos=self.layout(epidemic), **kwargs)

    def timeline(self, epidemic: int = 0, **kwargs):
        return plot_timeline(self.X[epidemic], self.Y[epidemic], **kwargs)

    def curves(self, **kwargs):
        return plot_epidemic_curves(self.Y, **kwargs)

    def feature_prevalence(self, **kwargs):
        return plot_feature_prevalence(self.X, **kwargs)

    # --------------------------------------------------------------- interactive
    def explore(self):
        """Live widget (needs a running kernel): slider over ``t`` and a dropdown over
        epidemics."""
        import ipywidgets as w
        import matplotlib.pyplot as plt

        E, T = self.Y.shape[:2]

        def show(epidemic, t, mode):
            self.graph(epidemic, t, risk=mode == "infection risk", transmission=mode == "transmission",
                       ax=plt.subplots(figsize=(6.4, 6.6))[1])
            plt.show()

        w.interact(show, epidemic=w.IntSlider(0, 0, E - 1, description="epidemic"),
                   t=w.IntSlider(0, 0, T - 1, description="t"),
                   mode=w.ToggleButtons(options=["state", "infection risk", "transmission"],
                                        description="colour"))
