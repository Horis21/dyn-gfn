"""Visualisation framework for the epidemic 2TPRM simulator.

Quick start::

    from src.datamodules.epidemic.visualizer import EpidemicVisualizer
    viz = EpidemicVisualizer(datamodule)
    viz.model(); viz.structure(); viz.graph(t=5); viz.snapshots(); viz.timeline()

The building blocks (``plot_prm``, ``plot_contact_graph``, ``animate_epidemic``, ...) are
plain functions on numpy arrays and can be used without a datamodule.
"""

from .analysis import (
    active_contacts,
    first_infection_time,
    infection_risk,
    transmission_probs,
)
from .contact_plot import contact_layout, plot_contact_graph
from .dynamics_plot import (
    animate_epidemic,
    animate_epidemics,
    plot_epidemic_curves,
    plot_feature_prevalence,
    plot_snapshots,
    plot_timeline,
)
from .explorer import EpidemicVisualizer
from .prm_plot import plot_prm, plot_structure
from .style import apply_style

__all__ = [
    "EpidemicVisualizer",
    "active_contacts",
    "animate_epidemic",
    "animate_epidemics",
    "apply_style",
    "contact_layout",
    "first_infection_time",
    "infection_risk",
    "plot_contact_graph",
    "plot_epidemic_curves",
    "plot_feature_prevalence",
    "plot_prm",
    "plot_snapshots",
    "plot_structure",
    "plot_timeline",
    "transmission_probs",
]
