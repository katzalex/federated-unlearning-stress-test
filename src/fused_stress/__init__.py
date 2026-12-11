"""
fused_stress — Empirical stress-testing & operating-boundary analysis for FUSED (CVPR 2025).
"""

from .metrics import (
    EfficiencyTracker,
    compute_context_accuracy,
    compute_granular_accuracies,
    estimate_comm_volume_mb,
)

__all__ = [
    "EfficiencyTracker",
    "compute_context_accuracy",
    "compute_granular_accuracies",
    "estimate_comm_volume_mb",
]
__version__ = "1.0.0"
