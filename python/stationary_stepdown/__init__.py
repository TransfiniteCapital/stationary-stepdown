"""stationary-stepdown: Stationary-Bootstrap Romano-Wolf Stepdown Multiple Testing
and Information-Theoretic Adaptive Generalization Bounds.

Maintained by Transfinite Capital Research <contact@transfinitecapital.com>.
Homepage: https://transfinitecapital.com
"""

from . import reference
from .core import (
    StationaryStepdownError,
    adaptive_query_budget,
    bootstrap_indices,
    fdp_stepdown,
    find_rust_binary,
    k_fwer_stepdown,
    optimal_block_length,
    romano_wolf_stepdown,
    sparse_holdout_bound,
    sub_gamma_bound,
    sub_gaussian_bound,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "StationaryStepdownError",
    "adaptive_query_budget",
    "bootstrap_indices",
    "fdp_stepdown",
    "find_rust_binary",
    "k_fwer_stepdown",
    "optimal_block_length",
    "reference",
    "romano_wolf_stepdown",
    "sparse_holdout_bound",
    "sub_gamma_bound",
    "sub_gaussian_bound",
]
