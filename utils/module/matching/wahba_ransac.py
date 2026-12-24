"""Shared geometric RANSAC core for the RANSAC and Color-RANSAC baselines."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from utils.module.pose.wahba import estimate_rotation_hard


@dataclass(frozen=True)
class WahbaRansacConfig:
    iterations: int = 2000
    threshold_deg: float = 12.0
    min_inliers: int = 3  # Legacy config field; final acceptance uses PoseConfig.
    confidence: float = 0.99
    random_seed: int = 42

    def validate(self) -> None:
        if self.iterations < 1:
            raise ValueError("RANSAC iterations must be positive")
        if not math.isfinite(self.threshold_deg) or not 0.0 < self.threshold_deg < 180.0:
            raise ValueError("RANSAC angular threshold must lie in (0,180) degrees")
        if self.min_inliers < 3:
            raise ValueError("RANSAC min_inliers must be at least 3")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("RANSAC confidence must lie in (0,1)")


@dataclass(frozen=True)
class WahbaRansacResult:
    rotation_matrix: np.ndarray
    assignment: np.ndarray
    inlier_mask: np.ndarray
    angular_residual_deg: np.ndarray
    transport: np.ndarray
    diagnostic_cost: np.ndarray
    tentative_count: int
    hypotheses_evaluated: int
    iterations_executed: int
    score: float
    success: bool  # A candidate was generated; final pose acceptance is external.
    invalid_reason: str
    matching_time_ms: float

    @property
    def matched_count(self) -> int:
        return int(np.count_nonzero(self.inlier_mask))

    @property
    def inlier_count(self) -> int:
        return self.matched_count


def _validate_inputs(
    observation_points: np.ndarray,
    template_points: np.ndarray,
    color_probabilities: np.ndarray | None,
    valid_confidences: np.ndarray,
    template_color_ids: np.ndarray,
    require_color: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    observations = np.asarray(observation_points, dtype=np.float64)
    template = np.asarray(template_points, dtype=np.float64)
    probabilities = (
        np.empty((len(observations), 0), dtype=np.float64)
        if color_probabilities is None
        else np.asarray(color_probabilities, dtype=np.float64)
    )
    confidences = np.asarray(valid_confidences, dtype=np.float64)
    colors = np.asarray(template_color_ids, dtype=np.int64)
    if observations.ndim != 2 or observations.shape[1:] != (3,) or not len(observations):
        raise ValueError("observation_points must have non-empty shape (M,3)")
    if template.ndim != 2 or template.shape[1:] != (3,) or not len(template):
        raise ValueError("template_points must have non-empty shape (N,3)")
    if probabilities.ndim != 2 or probabilities.shape[0] != len(observations):
        raise ValueError("color_probabilities must have shape (M,C)")
    if confidences.shape != (len(observations),):
        raise ValueError("valid_confidences must have shape (M,)")
    if colors.shape != (len(template),):
        raise ValueError("template_color_ids must have shape (N,)")
    if require_color and (
        probabilities.shape[1] == 0
        or np.any(colors < 0)
        or np.any(colors >= probabilities.shape[1])
    ):
        raise ValueError("Template color id is outside detector posterior range")
    if not all(np.all(np.isfinite(value)) for value in (
        observations, template, probabilities, confidences,
    )):
        raise ValueError("RANSAC inputs must be finite")
    if np.any(confidences < 0.0) or np.any(confidences > 1.0):
        raise ValueError("valid confidences must lie in [0,1]")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("color probabilities must lie in [0,1]")
    observation_norm = np.linalg.norm(observations, axis=1)
    template_norm = np.linalg.norm(template, axis=1)
    if np.any(observation_norm <= 1e-12) or np.any(template_norm <= 1e-12):
        raise ValueError("RANSAC points must have non-zero norm")
    observations = observations / observation_norm[:, None]
    template = template / template_norm[:, None]
    return observations, template, probabilities, confidences, colors


def _color_candidate_mask(
    probabilities: np.ndarray,
    template_color_ids: np.ndarray,
) -> np.ndarray:
    """Hard predicted-color gate used only by Color-RANSAC.

    This intentionally uses only the detector argmax, never a soft color
    affinity or ground-truth color.  Each observation can therefore sample
    only template points bearing its predicted color.
    """
    winning_colors = np.argmax(probabilities, axis=1)
    return template_color_ids[None, :] == winning_colors[:, None]


def _angular_residual_matrix(
    rotation_matrix: np.ndarray,
    observations: np.ndarray,
    template: np.ndarray,
) -> np.ndarray:
    rotated_template = template @ rotation_matrix.T
    return np.arccos(np.clip(observations @ rotated_template.T, -1.0, 1.0))


def _assign_and_score(
    rotation_matrix: np.ndarray,
    observations: np.ndarray,
    template: np.ndarray,
    allowed: np.ndarray,
    threshold_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """One-to-one pose-conditioned assignment and geometric consensus."""

    angular = _angular_residual_matrix(rotation_matrix, observations, template)
    assignment_cost = angular.copy()
    assignment_cost[~allowed] = 1e6
    rows, columns = linear_sum_assignment(assignment_cost)
    assignment = np.full(len(observations), -1, dtype=np.int64)
    residual = np.full(len(observations), np.inf, dtype=np.float64)
    assignment[rows] = columns
    residual[rows] = angular[rows, columns]
    inliers = np.zeros(len(observations), dtype=bool)
    inliers[rows] = allowed[rows, columns] & (residual[rows] <= threshold_rad)
    score = float(np.count_nonzero(inliers))
    return assignment, inliers, residual, angular, score


def _required_iterations(confidence: float, inlier_ratio: float, sample_size: int) -> int:
    if inlier_ratio <= 0.0:
        return np.iinfo(np.int32).max
    all_inlier_probability = min(max(inlier_ratio**sample_size, 1e-15), 1.0 - 1e-15)
    return max(
        1,
        int(math.ceil(math.log(1.0 - confidence) / math.log(1.0 - all_inlier_probability))),
    )


def wahba_ransac(
    observation_points: np.ndarray,
    template_points: np.ndarray,
    color_probabilities: np.ndarray | None,
    valid_confidences: np.ndarray,
    template_color_ids: np.ndarray,
    config: WahbaRansacConfig,
    *,
    use_color: bool = False,
) -> WahbaRansacResult:
    """Estimate template-to-observation rotation from unknown correspondences.

    ``use_color=False`` is the geometry-only RANSAC baseline.  With
    ``use_color=True``, Color-RANSAC changes only the tentative candidate mask
    to the detector's hard argmax-color-compatible template points.
    """

    config.validate()
    started = perf_counter()
    observations, template, probabilities, confidences, colors = _validate_inputs(
        observation_points, template_points, color_probabilities,
        valid_confidences, template_color_ids, use_color,
    )
    count, template_count = len(observations), len(template)
    allowed = (
        _color_candidate_mask(probabilities, colors)
        if use_color
        else np.ones((count, template_count), dtype=bool)
    )
    tentative_observations, tentative_templates = np.nonzero(allowed)
    tentative_count = len(tentative_observations)
    empty_assignment = np.full(count, -1, dtype=np.int64)
    if count < 2 or tentative_count < 2:
        return WahbaRansacResult(
            np.eye(3), empty_assignment, np.zeros(count, dtype=bool),
            np.full(count, np.inf), np.zeros((count, template_count)),
            np.full((count, template_count), np.inf), tentative_count, 0, 0,
            0.0, False, "Need at least two tentative correspondences",
            (perf_counter() - started) * 1000.0,
        )

    # Both baselines use the same confidence-weighted sampling rule.  Color-
    # RANSAC differs only in which candidate pairs are admissible.
    tentative_weights = confidences[tentative_observations]
    tentative_weights = np.maximum(tentative_weights, 1e-12)
    tentative_weights = tentative_weights / tentative_weights.sum()
    threshold_rad = math.radians(config.threshold_deg)
    rng = np.random.default_rng(config.random_seed)
    best: tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    evaluated = 0
    executed = 0
    iteration_limit = config.iterations
    while executed < iteration_limit:
        executed += 1
        sample = rng.choice(tentative_count, size=2, replace=False, p=tentative_weights)
        observation_indices = tentative_observations[sample]
        template_indices = tentative_templates[sample]
        if (
            observation_indices[0] == observation_indices[1]
            or template_indices[0] == template_indices[1]
        ):
            continue
        observed_angle = math.acos(float(np.clip(
            observations[observation_indices[0]] @ observations[observation_indices[1]],
            -1.0, 1.0,
        )))
        template_angle = math.acos(float(np.clip(
            template[template_indices[0]] @ template[template_indices[1]],
            -1.0, 1.0,
        )))
        if (
            abs(observed_angle - template_angle) > threshold_rad
            or observed_angle < 1e-4
            or abs(math.pi - observed_angle) < 1e-4
        ):
            continue
        rotation = estimate_rotation_hard(
            template[template_indices], observations[observation_indices],
        )
        assignment, inliers, residual, angular, score = _assign_and_score(
            rotation, observations, template, allowed, threshold_rad,
        )
        evaluated += 1
        inlier_residual = float(np.mean(residual[inliers])) if np.any(inliers) else float("inf")
        candidate_key = (score, -inlier_residual)
        if best is None or candidate_key > (best[0], best[1]):
            best = (score, -inlier_residual, rotation, assignment, inliers, angular)
            # Sampling occurs over the tentative *pair* pool, so the RANSAC
            # inlier ratio must use that same population. Using only the
            # observation count would stop prematurely when each observation
            # has many possible template partners.
            inlier_ratio = float(np.count_nonzero(inliers)) / tentative_count
            iteration_limit = min(
                iteration_limit,
                max(executed, _required_iterations(config.confidence, inlier_ratio, 2)),
            )

    if best is None:
        reason = "No valid two-correspondence rotation hypothesis"
        diagnostic = np.full((count, template_count), np.inf)
        return WahbaRansacResult(
            np.eye(3), empty_assignment, np.zeros(count, dtype=bool),
            np.full(count, np.inf), np.zeros((count, template_count)),
            diagnostic, tentative_count, evaluated, executed, 0.0, False,
            reason, (perf_counter() - started) * 1000.0,
        )

    _, _, best_rotation, best_assignment, best_inliers, _ = best
    selected = np.flatnonzero(best_inliers)
    # Refine the consensus when it supports a two-vector rotation. Candidate
    # generation does not decide final validity; the common pose check does.
    final_rotation = best_rotation
    if len(selected) >= 2:
        final_rotation = estimate_rotation_hard(
            template[best_assignment[selected]], observations[selected],
        )
    assignment, inliers, residual, angular, score = _assign_and_score(
        final_rotation, observations, template, allowed, threshold_rad,
    )
    success = True
    reason = ""
    transport = np.zeros((count, template_count), dtype=np.float64)
    selected = np.flatnonzero(inliers)
    if len(selected):
        # The final baseline is the standard unweighted all-inlier Wahba fit.
        # Detector confidence and color posterior affect tentative sampling and
        # hypothesis scoring, but do not silently turn the final estimator into
        # a different weighted-Wahba variant.
        transport[selected, assignment[selected]] = 1.0
    return WahbaRansacResult(
        final_rotation,
        assignment,
        inliers,
        np.degrees(residual),
        transport,
        np.degrees(angular),
        tentative_count,
        evaluated,
        executed,
        score,
        success,
        reason,
        (perf_counter() - started) * 1000.0,
    )


__all__ = ["WahbaRansacConfig", "WahbaRansacResult", "wahba_ransac"]
