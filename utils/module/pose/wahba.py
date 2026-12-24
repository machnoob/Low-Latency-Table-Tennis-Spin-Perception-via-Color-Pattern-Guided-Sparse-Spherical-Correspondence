"""Weighted soft-correspondence Wahba/Kabsch rotation estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from utils.inference.config import PoseConfig


def estimate_rotation_hard(
    template_points: np.ndarray,
    observation_points: np.ndarray,
) -> np.ndarray:
    """Closed-form rotation mapping paired template vectors to observations."""

    covariance = np.asarray(observation_points).T @ np.asarray(template_points)
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    return u @ correction @ vt


@dataclass
class PoseResult:
    rotation_matrix: np.ndarray
    singular_values: np.ndarray
    weighted_residual: float
    geodesic_residual_deg: float
    effective_match_count: float
    information_eigenvalues: np.ndarray
    valid: bool
    invalid_reason: str = ""


def _invalid(reason: str) -> PoseResult:
    return PoseResult(np.eye(3), np.zeros(3), float("inf"), float("inf"), 0.0, np.zeros(3), False, reason)


def weighted_wahba_soft(
    template_points: np.ndarray,
    observation_points: np.ndarray,
    transport_matrix: np.ndarray,
    config: PoseConfig,
    min_weight: float = 1e-12,
) -> PoseResult:
    """Estimate template-to-observation rotation from a soft ``(M,N)`` transport.

    Returns the rotation plus residual, effective-match, and observability diagnostics.
    """
    template = template_points
    observation = observation_points
    p = transport_matrix
    mass = float(p.sum())
    if mass < max(min_weight, config.min_transport_mass):
        return _invalid(f"real transport mass too low: {mass:.6g}")
    # Count informative observation rows rather than transport cells.  The
    # previous global participation ratio penalized unequal per-observation
    # weights, so three sharp correspondences could never reach three unless
    # their row masses happened to be exactly equal.
    row_mass = p.sum(axis=1)
    row_probability = p / np.maximum(row_mass[:, None], 1e-15)
    row_concentration = np.sum(row_probability**2, axis=1)
    minimum_row_mass = max(
        config.hard_min_row_mass,
        config.min_transport_mass / len(observation),
    )
    row_support = np.clip(row_mass / minimum_row_mass, 0.0, 1.0)
    effective = float(np.sum(row_concentration * row_support))
    if (
        effective + config.effective_match_tolerance
        < config.min_effective_matches
    ):
        return _invalid(f"effective match count too low: {effective:.3f}")
    h = observation.T @ p @ template
    u, singular_values, vt = np.linalg.svd(h)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    rotated = template @ rotation.T
    squared = np.sum((observation[:, None, :] - rotated[None, :, :]) ** 2, axis=2)
    residual = float(np.sum(p * squared) / mass)
    angles = np.arccos(np.clip(observation @ rotated.T, -1.0, 1.0))
    geodesic = float(np.degrees(np.sum(p * angles) / mass))
    weighted_template_second = np.einsum("ai,ij,ik->jk", p, template, template)
    information = mass * np.eye(3) - weighted_template_second
    info_eigenvalues = np.linalg.eigvalsh(information)
    reasons = []
    if residual > config.max_weighted_residual:
        reasons.append(f"weighted residual too high: {residual:.3g}")
    return PoseResult(rotation, singular_values, residual, geodesic, effective, info_eigenvalues, not reasons, "; ".join(reasons))


def evaluate_rotation_soft(
    template_points: np.ndarray,
    observation_points: np.ndarray,
    transport_matrix: np.ndarray,
    rotation_matrix: np.ndarray,
    config: PoseConfig,
    min_weight: float = 1e-12,
    translation_vector: np.ndarray | None = None,
) -> PoseResult:
    """Evaluate a supplied template-to-observation transform under transport.

    This companion keeps a supplied rotation intact while applying the
    project's common residual and observability diagnostics.
    """
    template = np.asarray(template_points, dtype=np.float64)
    observation = np.asarray(observation_points, dtype=np.float64)
    transport = np.asarray(transport_matrix, dtype=np.float64)
    rotation = np.asarray(rotation_matrix, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        return _invalid("supplied rotation is not a finite 3x3 matrix")
    translation = np.zeros(3, dtype=np.float64) if translation_vector is None else np.asarray(
        translation_vector, dtype=np.float64,
    )
    if translation.shape != (3,) or not np.all(np.isfinite(translation)):
        return _invalid("supplied translation is not a finite 3-vector")
    mass = float(transport.sum())
    if mass < max(min_weight, config.min_transport_mass):
        return _invalid(f"real transport mass too low: {mass:.6g}")
    row_mass = transport.sum(axis=1)
    row_probability = transport / np.maximum(row_mass[:, None], 1e-15)
    row_concentration = np.sum(row_probability**2, axis=1)
    minimum_row_mass = max(
        config.hard_min_row_mass,
        config.min_transport_mass / len(observation),
    )
    row_support = np.clip(row_mass / minimum_row_mass, 0.0, 1.0)
    effective = float(np.sum(row_concentration * row_support))
    if effective + config.effective_match_tolerance < config.min_effective_matches:
        return _invalid(f"effective match count too low: {effective:.3f}")
    covariance = observation.T @ transport @ template
    _, singular_values, _ = np.linalg.svd(covariance)
    rotated = template @ rotation.T + translation
    squared = np.sum((observation[:, None, :] - rotated[None, :, :]) ** 2, axis=2)
    residual = float(np.sum(transport * squared) / mass)
    rotated_unit = rotated / np.maximum(np.linalg.norm(rotated, axis=1, keepdims=True), 1e-12)
    angles = np.arccos(np.clip(observation @ rotated_unit.T, -1.0, 1.0))
    geodesic = float(np.degrees(np.sum(transport * angles) / mass))
    weighted_template_second = np.einsum("ai,ij,ik->jk", transport, template, template)
    information = mass * np.eye(3) - weighted_template_second
    info_eigenvalues = np.linalg.eigvalsh(information)
    reasons = []
    if residual > config.max_weighted_residual:
        reasons.append(f"weighted residual too high: {residual:.3g}")
    return PoseResult(
        rotation, singular_values, residual, geodesic, effective,
        info_eigenvalues, not reasons, "; ".join(reasons),
    )
