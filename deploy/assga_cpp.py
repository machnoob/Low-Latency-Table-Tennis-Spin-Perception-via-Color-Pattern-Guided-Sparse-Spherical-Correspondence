"""Stable Python adapter for the compiled ASSGA binding."""
from __future__ import annotations
from dataclasses import fields
from pathlib import Path
import sys
import numpy as np
from utils.module.matching.assga import ASSGAConfig

_BUILD = Path(__file__).resolve().parent / "build/python"
if str(_BUILD) not in sys.path:
    sys.path.insert(0, str(_BUILD))
try:
    import _assga_cpp
except ImportError as exc:
    raise ImportError("Build the C++ matcher first with deploy/build_assga.sh") from exc

def run_assga_cpp(observation_points, template_points, observation_distances,
                  template_distances, observation_color_ids, valid_confidences,
                  template_color_ids, config: ASSGAConfig):
    config.validate()
    if config.hypothesis_strategy != "maximal_clique":
        raise ValueError("The C++ matcher supports only maximal_clique; use the Python matcher for greedy clique experiments")
    if config.maximal_clique_selection != "node_guided":
        raise ValueError("Use the Python matcher for the all-cliques node-pruning ablation")
    native = _assga_cpp.ASSGAConfig()
    for field in fields(config):
        value = getattr(config, field.name)
        if hasattr(native, field.name) and value is not None:
            setattr(native, field.name, value)
    return _assga_cpp.assga(
        np.asarray(observation_points, np.float64), np.asarray(template_points, np.float64),
        np.asarray(observation_distances, np.float64), np.asarray(template_distances, np.float64),
        np.asarray(observation_color_ids, np.int32), np.asarray(valid_confidences, np.float64),
        np.asarray(template_color_ids, np.int32), native,
    )

__all__ = ["run_assga_cpp"]
