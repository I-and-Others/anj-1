"""WFC and backtracking inference utilities for ANJ-1 block diffusion models."""

from .verifier import (
    EXTRA_FEATURE_DIM,
    WFCVerifierHead,
    binary_classification_metrics,
    calibrate_verifier_threshold,
    extract_verifier_features,
)
from .visualizer import render_step_rich, render_trace_html, run_rich_live_demo
from .wfc_solver import SolveResult, SolveStep, WFCConfig, WFCSolver

__all__ = [
    "EXTRA_FEATURE_DIM",
    "WFCConfig",
    "WFCVerifierHead",
    "SolveStep",
    "SolveResult",
    "WFCSolver",
    "binary_classification_metrics",
    "calibrate_verifier_threshold",
    "extract_verifier_features",
    "render_step_rich",
    "render_trace_html",
    "run_rich_live_demo",
]
