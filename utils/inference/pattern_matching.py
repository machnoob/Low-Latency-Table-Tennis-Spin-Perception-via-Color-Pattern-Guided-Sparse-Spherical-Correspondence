"""Unified correspondence interface for active matching methods.

ASSGA is the project method. GA, SpinDOE, RANSAC, and Color-RANSAC remain
independent baselines and share this input/output contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from utils.inference.config import AppConfig
from utils.io.serialization import TemplateData
from utils.module.matching.assga import assga
from utils.module.matching.graduated_assignment import graduated_assignment
from utils.module.matching.spindoe_hashing import spindoe_match_centers
from utils.module.matching.wahba_ransac import wahba_ransac
from utils.module.pose.wahba import PoseResult, weighted_wahba_soft

MATCHING_METHODS = ("assga", "ga", "spindoe", "wahba_ransac", "color_ransac")
MATCHING_METHOD_ALIASES: dict[str, str] = {
    "ransac": "wahba_ransac",
    "colored-ransac": "color_ransac",
    "colored_ransac": "color_ransac",
    "color-ransac": "color_ransac",
}
MATCHING_METHOD_CHOICES = (*MATCHING_METHODS, *MATCHING_METHOD_ALIASES)


@dataclass(frozen=True)
class MatchingMethodSpec:
    name: str
    display_name: str
    output_directory: str


MATCHING_METHOD_SPECS = {
    "assga": MatchingMethodSpec("assga", "ASSGA (primary)", "ASSGA"),
    "ga": MatchingMethodSpec("ga", "Full Graduated Assignment", "Full_GA"),
    "spindoe": MatchingMethodSpec("spindoe", "SpinDOE Bayesian Geometric Hashing", "SpinDOE"),
    "wahba_ransac": MatchingMethodSpec("wahba_ransac", "RANSAC", "RANSAC"),
    "color_ransac": MatchingMethodSpec("color_ransac", "Color-RANSAC", "Color-RANSAC"),
}


@dataclass
class PatternMatchingResult:
    method: str
    pose: PoseResult
    hard_correspondences: list[dict[str, object]]
    timing_ms: dict[str, float]
    matching_time_ms: float
    diagnostic_matrix: np.ndarray
    diagnostic_matrix_name: str
    payload: dict[str, object]

    @property
    def correspondences(self):
        return self.hard_correspondences

    @property
    def rotation_matrix(self):
        return self.pose.rotation_matrix

    @property
    def matched_count(self):
        return sum(bool(row.get("match_mass", 0.0)) for row in self.hard_correspondences)

    @property
    def success(self):
        return bool(self.pose.valid)


def resolve_matching_method(cli_method: str | None, configured_method: str) -> str:
    method = configured_method if cli_method is None else cli_method
    method = method.lower()
    method = MATCHING_METHOD_ALIASES.get(method, method)
    if method not in MATCHING_METHOD_SPECS:
        raise ValueError(f"Unknown matching method {method!r}; choose one of {MATCHING_METHODS}")
    return method


def matching_output_directory(output_root, method: str, config: AppConfig | None = None):
    if method not in MATCHING_METHOD_SPECS:
        raise ValueError(f"Unknown matching method: {method}")
    directory = MATCHING_METHOD_SPECS[method].output_directory
    return output_root / directory


def matching_method_metadata(method: str, config: AppConfig):
    method = resolve_matching_method(method, config.matcher.method)
    section = {
        "assga": "assga",
        "ga": "ga",
        "spindoe": "spindoe_hashing",
        "wahba_ransac": "wahba_ransac",
        "color_ransac": "wahba_ransac",
    }[method]
    implementation = {
        "assga": "Python/NumPy/SciPy Adaptive Sparse Graph Assignment with conditional pose verification",
        "ga": "Python/NumPy/SciPy dense Graduated Assignment with beta annealing and Softassign/Sinkhorn",
        "spindoe": "Faithful Python/NumPy/SciPy port of SpinDOE BayGeoHasher",
        "wahba_ransac": "Python/NumPy/SciPy geometric RANSAC with common Wahba rotation refinement",
        "color_ransac": "Python/NumPy/SciPy hard predicted-color-gated RANSAC with common Wahba rotation refinement",
    }[method]
    return {"name": method, "display_name": MATCHING_METHOD_SPECS[method].display_name,
            "output_directory": MATCHING_METHOD_SPECS[method].output_directory,
            "implementation": implementation, "parameters": config.to_dict()[section]}


def _point_id(point_ids, index):
    value = point_ids[int(index)]
    return value.item() if isinstance(value, np.generic) else value


def _hard_correspondences(assignment, accepted, weights, point_ids, residuals=None):
    rows = []
    for obs, template_index in enumerate(np.asarray(assignment)):
        ok = bool(accepted[obs]) and int(template_index) >= 0
        row = {"observation_index": obs,
               "template_index": int(template_index) if ok else None,
               "template_point_id": _point_id(point_ids, template_index) if ok else None,
               "match_mass": float(weights[obs]) if ok else 0.0,
               "row_probability": float(weights[obs]) if ok else 0.0,
               "entropy": 0.0, "ratio": float("inf"), "dustbin": not ok}
        if residuals is not None:
            row["residual"] = float(residuals[obs])
        rows.append(row)
    return rows


def _pose(template, points, transport, config):
    return weighted_wahba_soft(template, points, transport, config.pose)


def spindoe_pose_result(template, matched):
    """Expose SpinDOE's native rotation and acceptance without a common refit.

    Angular residuals and pair counts support the shared temporal fitter; they
    are diagnostics only. Spectral diagnostics are unavailable on this path.
    """
    selected = np.flatnonzero(matched.assignment >= 0)
    geodesic = float('inf')
    if len(selected):
        observed = matched.observation_points[selected]
        rotated = template[matched.assignment[selected]] @ matched.rotation_matrix.T
        angles = np.arccos(np.clip(np.sum(observed * rotated, axis=1), -1., 1.))
        geodesic = float(np.degrees(np.mean(angles)))
    return PoseResult(
        rotation_matrix=matched.rotation_matrix,
        singular_values=np.empty(0, dtype=np.float64),
        weighted_residual=float(matched.verification_rmse ** 2),
        geodesic_residual_deg=geodesic,
        effective_match_count=float(matched.matched_count),
        information_eigenvalues=np.empty(0, dtype=np.float64),
        valid=bool(matched.success),
        invalid_reason=matched.invalid_reason,
    )


def run_pattern_matcher(method, observation_points, observation_distances,
                        color_probabilities, valid_confidences, template,
                        config, observation_centers_xy=None,
                        observation_ball_center_xy=None,
                        observation_ball_radius_px=None, *,
                        observation_color_ids=None):
    """Time each algorithm call using ASSGA's outer perf_counter boundary.

    Shared input preparation, final Wahba pose and output diagnostics are excluded.
    Algorithm-internal preprocessing/refinement (including SpinDOE's adapter and
    lazy template preparation) is included. No warm-up or repeated timing runs.
    """
    method = resolve_matching_method(method, config.matcher.method)
    points = np.asarray(observation_points, dtype=np.float64)
    distances = np.asarray(observation_distances, dtype=np.float64)
    colors = (
        None
        if color_probabilities is None
        else np.asarray(color_probabilities, dtype=np.float64)
    )
    confidences = np.asarray(valid_confidences, dtype=np.float64)
    hard_colors = (
        None
        if observation_color_ids is None
        else np.asarray(observation_color_ids, dtype=np.int64)
    )
    count = len(points)
    if points.shape != (count, 3) or distances.shape != (count, count):
        raise ValueError("Matcher expects Mx3 unit points and an MxM distance matrix")

    if method == "spindoe":
        config.spindoe_hashing.validate()
        if observation_centers_xy is None:
            raise ValueError("SpinDOE requires original 60x60 center coordinates")
        started = perf_counter()
        matched = spindoe_match_centers(observation_centers_xy, template.points,
                                        config.spindoe_hashing, observation_ball_center_xy,
                                        observation_ball_radius_px)
        elapsed = (perf_counter() - started) * 1000.0
        accepted = (matched.assignment >= 0) if matched.success else np.zeros(count, dtype=bool)
        pose = spindoe_pose_result(template.points, matched)
        rotated = template.points @ matched.rotation_matrix.T
        diagnostic = np.degrees(np.arccos(np.clip(matched.observation_points @ rotated.T, -1, 1)))
        payload = {"spindoe": {"rotation_matrix": matched.rotation_matrix,
            "basis_indices": matched.basis_indices, "verification_rmse": matched.verification_rmse,
            "candidate_bases": matched.candidate_bases, "hash_entry_count": matched.hash_entry_count,
            "matched_count": matched.matched_count, "success": matched.success,
            "invalid_reason": matched.invalid_reason, "uses_color": False}}
        return PatternMatchingResult(method, pose,
            _hard_correspondences(matched.assignment, accepted, accepted.astype(float), template.point_ids),
            {"spindoe_hashing_ms": elapsed}, elapsed,
            diagnostic, "spindoe_reprojection_geodesic_deg", payload)

    if method == "ga":
        config.ga.validate()
        if hard_colors is not None:
            if hard_colors.shape != (count,) or np.any(hard_colors < 0) or np.any(hard_colors >= 4):
                raise ValueError("GA requires M hard predicted color IDs in [0,4)")
            colors = np.eye(4, dtype=np.float64)[hard_colors]
        if colors is None:
            raise ValueError("GA requires hard predicted colors (or legacy probabilities reduced to argmax)")
        started = perf_counter()
        matched = graduated_assignment(
            distances, template.pairwise_geodesic, colors, confidences,
            template.color_ids, config.ga,
        )
        elapsed = (perf_counter() - started) * 1000.0
        accepted = matched.assignment >= 0
        pose = _pose(template.points, points, matched.transport, config)
        return PatternMatchingResult(
            method, pose,
            _hard_correspondences(
                matched.assignment, accepted, matched.matched_probabilities,
                template.point_ids,
            ),
            {"full_ga_ms": elapsed}, elapsed,
            matched.node_affinity, "full_ga_node_affinity",
            {"ga": {
                "color_source": "hard predicted color; confidence-weighted equality unary",
                "beta_schedule": matched.beta_schedule,
                "objective": matched.objective,
                "matched_count": matched.matched_count,
                "dummy_assignment_count": int(np.count_nonzero(matched.assignment < 0)),
            }, "ga_augmented_transport": matched.augmented_transport},
        )

    if method in {"wahba_ransac", "color_ransac"}:
        config.wahba_ransac.validate()
        use_color = method == "color_ransac"
        started = perf_counter()
        matched = wahba_ransac(
            points, template.points, colors, confidences, template.color_ids,
            config.wahba_ransac, use_color=use_color,
        )
        elapsed = (perf_counter() - started) * 1000.0
        accepted = matched.inlier_mask & (matched.assignment >= 0)
        pose = _pose(template.points, points, matched.transport, config)
        weights = np.where(accepted, 1.0, 0.0)
        return PatternMatchingResult(method, pose,
            _hard_correspondences(matched.assignment, accepted, weights, template.point_ids, matched.angular_residual_deg),
            {"color_ransac_ms" if use_color else "ransac_ms": elapsed}, elapsed,
            matched.diagnostic_cost, "ransac_angular_residual_deg",
            {"color_ransac" if use_color else "ransac": {"rotation_matrix": matched.rotation_matrix,
                "tentative_count": matched.tentative_count, "hypotheses_evaluated": matched.hypotheses_evaluated,
                "iterations_executed": matched.iterations_executed, "score": matched.score,
                "matched_count": matched.matched_count, "inlier_count": matched.inlier_count,
                "success": matched.success, "invalid_reason": matched.invalid_reason,
                "use_color": use_color,
                "color_source": "predicted argmax posterior" if use_color else None}})

    config.assga.validate()
    if hard_colors is None:
        raise ValueError("ASSGA requires hard predicted color IDs")
    if hard_colors.shape != (count,):
        raise ValueError("ASSGA hard predicted color IDs must have shape (M,)")
    started = perf_counter()
    matched = assga(points, template.points, distances,
        template.pairwise_geodesic, hard_colors, confidences, template.color_ids,
        config.assga)
    elapsed = (perf_counter() - started) * 1000.0
    accepted = matched.assignment >= 0
    pose = _pose(template.points, points, matched.transport, config)
    stats = {"ambiguous": matched.ambiguous, "ambiguity_reasons": matched.ambiguity_reasons,
        "refinement_triggered": matched.refinement_triggered,
        "selected_hypothesis_type": matched.selected_hypothesis_type,
        "mean_assignment_margin": matched.mean_assignment_margin,
        "minimum_assignment_margin": matched.minimum_assignment_margin,
        "graph_consistency_score": matched.graph_consistency_score,
        "assignment_hypotheses_evaluated": matched.assignment_hypotheses_evaluated,
        "hypothesis_strategy": matched.hypothesis_strategy,
        "clique_seed_count": matched.clique_seed_count,
        "clique_candidate_count": matched.clique_candidate_count,
        "clique_search_time_ms": matched.clique_search_time_ms,
        "maximal_clique_selection": matched.maximal_clique_selection,
        "maximal_cliques_enumerated": matched.maximal_cliques_enumerated,
        "node_guided_clique_count": matched.node_guided_clique_count,
        "clique_hypotheses_retained": matched.clique_hypotheses_retained,
        "one_step_time_ms": matched.one_step_time_ms, "refinement_time_ms": matched.refinement_time_ms,
        "easy_frame_runtime_ms": matched.matching_time_ms if not matched.ambiguous else None,
        "ambiguous_frame_runtime_ms": matched.matching_time_ms if matched.ambiguous else None,
        "original_candidate_count": matched.original_candidate_count,
        "retained_candidate_count": matched.retained_candidate_count, "graph_edge_count": matched.graph_edge_count,
        "pruning_ratio": matched.pruning_ratio, "hungarian_matrix_shape": matched.hungarian_matrix_shape,
        "candidate_counts_per_observation": matched.candidate_counts_per_observation,
        "candidate_set_sha256": matched.candidate_set_sha256,
        "color_representation": "hard_predicted_label" if config.assga.use_color_prior else "none",
        "uses_color_candidate_reduction": matched.uses_color_candidate_reduction}
    return PatternMatchingResult(method, pose,
        _hard_correspondences(matched.assignment, accepted, matched.matched_scores, template.point_ids, matched.angular_residual_deg),
        {"assga_ms": elapsed}, elapsed,
        matched.node_affinity, "assga_node_affinity",
        {"assga": stats})


__all__ = ["MATCHING_METHODS", "MATCHING_METHOD_ALIASES", "MATCHING_METHOD_CHOICES",
           "MATCHING_METHOD_SPECS", "MatchingMethodSpec", "PatternMatchingResult",
           "matching_method_metadata", "matching_output_directory", "resolve_matching_method",
           "run_pattern_matcher"]
