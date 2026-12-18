"""hidraft-lab: simulation of HiDraft hierarchical drafter KV (arXiv:2612.14420)."""

from .core import (
    CostModel,
    SimConfig,
    SimResult,
    acceptance,
    accepted_length,
    captured_mass,
    concurrent_requests,
    greedy_verify,
    implied_alpha_from_length,
    run_strategies,
    simulate,
    top_b,
    zipf_weights,
)

__version__ = "0.1.0"

__all__ = [
    "CostModel", "SimConfig", "SimResult", "acceptance", "accepted_length",
    "captured_mass", "concurrent_requests", "greedy_verify",
    "implied_alpha_from_length", "run_strategies", "simulate", "top_b",
    "zipf_weights", "__version__",
]
