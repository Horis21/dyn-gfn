"""Shared look (palette, rcParams) of all epidemic visualisations."""

import matplotlib as mpl
import matplotlib.pyplot as plt

# infection state
SUSCEPTIBLE = "#4C78A8"
INFECTED = "#E45756"
INFECTED_DARK = "#8E1B2C"  # infected node when node colour encodes a risk

# binary features (a chip is filled when the feature is 1)
FEATURE_ON = "#F2B134"
FEATURE_OFF = "#EDEDED"

# contact graph
EDGE_INACTIVE = "#C9C9C9"
EDGE_ACTIVE = "#E45756"

# template edge sets of the 2TPRM
# (colours of the proposal's Fig. 1: green intra, blue self, orange susceptibility,
# red infectivity)
EDGE_COLORS = {
    "intra": "#1E8A1E",
    "self": "#1A1AA6",
    "susceptibility": "#E07000",
    "contact": "#B71C1C",
}
REFERENCE_COLOR = "#8C8C8C"
AGG_INPUT_COLOR = "#8F8F8F"
GATE_COLOR = "#222222"
FIXED_COLOR = "#8A8A8A"

THETA_CMAP = "RdBu_r"  # diverging: red = positive weight, blue = negative weight
RISK_CMAP = "YlOrRd"


def apply_style() -> None:
    """Set the matplotlib defaults used by the visualizer (call once per session)."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "animation.embed_limit": 80,  # MB, for HTML animations
        }
    )


def feature_names(K: int):
    """``f_1 .. f_K``."""
    return [f"f_{k + 1}" for k in range(K)]


def new_figure(*args, **kwargs):
    """``plt.subplots`` with constrained layout on by default."""
    kwargs.setdefault("constrained_layout", True)
    return plt.subplots(*args, **kwargs)
