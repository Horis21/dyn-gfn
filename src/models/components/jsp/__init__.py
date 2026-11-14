"""PyTorch port of JSP-GFN (Deleu et al. 2023, "Joint Bayesian Inference of Graphical
Structure and Parameters with a Single Generative Flow Network";
https://github.com/tristandeleu/jax-jsp-gfn) for the epidemic 2TPRM.

* :mod:`.policy`: forward policy over edge actions with the stop action, backbones.
* :mod:`.theta_head`: Gaussian heads ``P_F(theta | G)`` (diagonal / full per child).
* :mod:`.loss`: sub-trajectory balance loss with the density term.
* :mod:`.replay`: replay buffer of graph transitions.

Comments starting with ``JAX:`` mark where the port deviates from the reference code.
"""

from .loss import sub_trajectory_balance_loss  # noqa: F401
from .policy import JSPNetwork, log_policy, uniform_log_policy  # noqa: F401
from .replay import ReplayBuffer  # noqa: F401
from .theta_head import (  # noqa: F401
    DiagGaussianHead,
    FullGaussianHead,
    MaskedGaussian,
    make_theta_head,
)
