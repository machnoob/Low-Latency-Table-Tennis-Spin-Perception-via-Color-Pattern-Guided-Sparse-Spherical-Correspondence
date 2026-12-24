"""Rotation-plane fitting, phase unwrapping, and angular-velocity estimation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from utils.inference.config import AngularVelocityConfig
from .types import AngularVelocityEstimate, ProcessedFrame

def _parse_rotation_matrix(result: dict[str, Any]) -> np.ndarray | None:
    """Return a finite proper 3x3 matrix from a valid single-frame result."""

    if not result.get("valid", False):
        return None
    matrix = np.asarray(result.get("rotation_matrix"), dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-3):
        return None
    return matrix


def _quaternions_wxyz(rotation_matrices: np.ndarray) -> np.ndarray:
    """Convert template-to-camera matrices to sign-continuous WXYZ quaternions."""

    xyzw = Rotation.from_matrix(rotation_matrices).as_quat()
    quaternions = xyzw[:, [3, 0, 1, 2]]
    for index in range(1, len(quaternions)):
        if float(quaternions[index - 1] @ quaternions[index]) < 0.0:
            quaternions[index] *= -1.0
    return quaternions


def _rotation_from_wxyz(quaternion: np.ndarray) -> Rotation:
    """Convert one WXYZ quaternion to SciPy's XYZW convention."""

    return Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]])


def _fit_rotation_plane(quaternions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the two-dimensional QuateRA rotation plane in quaternion space."""

    left, singular_values, _ = np.linalg.svd(quaternions.T @ quaternions)
    return left[:, :2].T, singular_values


def _project_to_rotation_plane(
    quaternions: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project quaternions onto a plane and return phase plus plane residuals."""

    coordinates = quaternions @ basis.T
    projected_norm = np.linalg.norm(coordinates, axis=1)
    safe_norm = np.maximum(projected_norm, 1e-12)
    projected = coordinates @ basis / safe_norm[:, None]
    phase = 2.0 * np.arctan2(coordinates[:, 1], coordinates[:, 0])
    residual = np.maximum(0.0, 1.0 - projected_norm)
    return projected, phase, residual


def _interquartile_mean(values: np.ndarray) -> float:
    """Return the robust mean used by the historical spindoe phase unwrap."""

    low, high = np.percentile(values, [25.0, 75.0])
    selected = values[(values >= low) & (values <= high)]
    return float(np.mean(selected if selected.size else values))


def _line_coefficients(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Centered two-parameter OLS; retain LAPACK for rank-deficient designs."""
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx = x - xm
    variance = float(dx @ dx)
    # Match the old solver's minimum-norm behavior for singular/near-singular
    # timestamps instead of dividing by a tiny centered variance.
    if variance <= np.finfo(float).eps * max(1.0, float(x @ x)):
        return tuple(np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0])
    slope = float(dx @ (y - ym)) / variance
    return ym - slope * xm, slope


def _phase_line_fit(times_s: np.ndarray, phase_rad: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Fit phase = intercept + slope * (t - t0) and return fit diagnostics."""

    # Keep the final/unwrap diagnostics on the original numerical path: tiny
    # slope differences can change reference ranking on noiseless trajectories.
    # The repeated RANSAC refits below use the closed-form solver.
    design = np.column_stack((np.ones(len(times_s)), times_s - times_s[0]))
    intercept, slope = np.linalg.lstsq(design, phase_rad, rcond=None)[0]
    fitted = design @ np.array([intercept, slope])
    residual = phase_rad - fitted
    centered = phase_rad - np.mean(phase_rad)
    total = float(centered @ centered)
    r_squared = 1.0 if total <= 1e-15 else 1.0 - float(residual @ residual) / total
    return fitted, float(intercept), float(slope), float(r_squared)


def _reference_pose_score(
    rotations: np.ndarray,
    times_s: np.ndarray,
    candidate_index: int,
    omega_camera: np.ndarray,
    records: list[ProcessedFrame],
    record_positions: np.ndarray,
) -> tuple[float, float, float, int]:
    """Score one observed pose as a constant-spin reference.

    The primary term is the median rotation reconstruction error against every
    temporal inlier.  The secondary term is that frame's single-frame
    template reprojection error, so a geometrically weak but coincidentally
    central pose is not selected as the reference.
    """
    reference = Rotation.from_matrix(rotations[candidate_index])
    relative_times = times_s - times_s[candidate_index]
    predicted = Rotation.from_rotvec(relative_times[:, None] * omega_camera) * reference
    actual = Rotation.from_matrix(rotations)
    trajectory_error_deg = float(np.degrees(np.median((actual * predicted.inv()).magnitude())))
    record = records[int(record_positions[candidate_index])]
    reprojection_error = float(record.result.get("geodesic_residual_deg", np.inf))
    if not np.isfinite(reprojection_error):
        reprojection_error = 180.0
    effective_matches = float(record.result.get("effective_match_count", 0.0))
    # The trajectory score establishes temporal consistency; 0.15 keeps the
    # single-frame reprojection term as a tie-breaker rather than dominating it.
    combined = trajectory_error_deg + 0.15 * reprojection_error
    return combined, trajectory_error_deg, reprojection_error, int(round(-effective_matches * 1000.0))


def _select_reliable_reference_pose(
    rotations: np.ndarray,
    times_s: np.ndarray,
    omega_camera: np.ndarray,
    records: list[ProcessedFrame],
    record_positions: np.ndarray,
    cache=None,
) -> tuple[int, tuple[float, float, float, int]]:
    """Choose the inlier that best anchors the fitted constant-spin trajectory."""
    if cache is None:
        cache = _reference_pose_cache(rotations, times_s)
    actual, references, targets, relative_times, median_time = cache
    count = len(rotations)
    predicted = Rotation.from_rotvec(relative_times[:, None] * omega_camera) * references
    errors = np.degrees(np.median((targets * predicted.inv()).magnitude().reshape(count, count), axis=1))
    scores = []
    for index, error in enumerate(errors):
        record = records[int(record_positions[index])]
        reprojection = float(record.result.get("geodesic_residual_deg", np.inf))
        if not np.isfinite(reprojection):
            reprojection = 180.0
        matches = float(record.result.get("effective_match_count", 0.0))
        scores.append((float(error) + .15 * reprojection, float(error), reprojection, int(round(-matches * 1000.0))))
    best_index = min(range(len(scores)), key=lambda index: (scores[index], abs(times_s[index] - median_time)))
    return best_index, scores[best_index]


def _reference_pose_cache(rotations, times_s):
    """Per-window cache shared by the positive/negative angular-axis tests."""
    actual = Rotation.from_matrix(rotations)
    indices = np.arange(len(rotations))
    return (actual, actual[np.repeat(indices, len(indices))],
            actual[np.tile(indices, len(indices))],
            (times_s[None, :] - times_s[:, None]).ravel(), float(np.median(times_s)))


def _legacy_phase_unwrap(
    times_s: np.ndarray,
    phase_rad: np.ndarray,
    opposite_sign: bool,
) -> tuple[np.ndarray, float]:
    """Port the direction-aware phase unwrap used by the original spindoe code."""

    unwrapped = np.asarray(phase_rad, dtype=np.float64).copy()
    delta_t = np.diff(times_s)
    phase_delta = np.diff(unwrapped)
    median_delta = float(np.median(phase_delta))
    direction = 1.0 if median_delta > 0.0 else -1.0
    if opposite_sign:
        direction *= -1.0

    # First force the phase into a directionally monotonic sequence.  This is
    # the historical logic, expressed without an unbounded while loop.
    for index in range(1, len(unwrapped)):
        delta = direction * (unwrapped[index] - unwrapped[index - 1])
        if delta < 0.0:
            turns = np.ceil(-delta / (2.0 * np.pi))
            unwrapped[index:] += direction * turns * 2.0 * np.pi

    angular_steps = np.diff(unwrapped) / delta_t
    robust_speed = _interquartile_mean(angular_steps)
    ratio = 0.5 + np.exp(np.clip(-direction * robust_speed / 300.0, -40.0, 40.0))
    for index, angular_step in enumerate(angular_steps, start=1):
        if direction * angular_step < direction * (1.0 - ratio) * robust_speed:
            unwrapped[index:] += direction * 2.0 * np.pi
        elif direction * angular_step > direction * (1.0 + ratio) * robust_speed:
            unwrapped[index:] -= direction * 2.0 * np.pi

    _, _, _, r_squared = _phase_line_fit(times_s, unwrapped)
    return unwrapped, r_squared


def unwrap_phase(times_s: np.ndarray, phase_rad: np.ndarray) -> tuple[np.ndarray, float]:
    """Preserve SpinDOE's direction-first phase-unwrapping policy.

    Try the opposite direction only when the first fit has R² below 0.95.
    Ranking both directions by R² can favor a higher-frequency alias after
    pose dropouts: at 180 Hz, +60 and -120 r/s give equivalent sampled poses.
    Upstream retries from the first unwrapped sequence, not the raw phases.
    """
    primary, primary_score = _legacy_phase_unwrap(times_s, phase_rad, False)
    if primary_score < 0.95:
        opposite, opposite_score = _legacy_phase_unwrap(times_s, primary, True)
        if opposite_score >= primary_score:
            return opposite, opposite_score
    return primary, primary_score


def _ransac_phase_line(
    times_s: np.ndarray,
    phase_rad: np.ndarray,
    config: AngularVelocityConfig,
    seed: int,
) -> np.ndarray | None:
    """Find phase-time inliers after unwrapping, independently of plane fit."""

    count = len(times_s)
    if count < config.min_inliers:
        return None
    random = np.random.default_rng(seed)
    best: tuple[int, float, np.ndarray] | None = None
    # Keep precisely the original sequence of choice() calls (a single batched
    # choice would change sampling without replacement semantics).
    pairs = np.asarray([random.choice(count, size=2, replace=False)
                        for _ in range(config.phase_ransac_iterations)])
    if not len(pairs):
        return None
    lefts, rights = pairs.T
    dt = times_s[rights] - times_s[lefts]
    usable = np.abs(dt) > 1e-12
    slopes = np.zeros(len(pairs))
    slopes[usable] = (phase_rad[rights[usable]] - phase_rad[lefts[usable]]) / dt[usable]
    residuals = np.abs(phase_rad[None, :] - (phase_rad[lefts, None] + slopes[:, None] * (times_s[None, :] - times_s[lefts, None])))
    masks = residuals <= config.phase_residual_threshold_rad
    refits = {}
    candidates = []
    tolerance = 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(phase_rad))))
    for usable_pair, initial in zip(usable, masks):
        if not usable_pair:
            continue
        inliers = initial
        if int(inliers.sum()) < config.min_inliers:
            continue
        key = inliers.tobytes()
        if key not in refits:
            relative_times = times_s - times_s[inliers][0]
            intercept, slope = _line_coefficients(relative_times[inliers], phase_rad[inliers])
            residual = np.abs(phase_rad - (intercept + slope * relative_times))
            # Near a threshold, preserve the original numerical decision.
            if np.any(np.abs(residual - config.phase_residual_threshold_rad) <= tolerance):
                design = np.column_stack((np.ones(count), relative_times))
                intercept, slope = np.linalg.lstsq(design[inliers], phase_rad[inliers], rcond=None)[0]
                residual = np.abs(phase_rad - (intercept + slope * relative_times))
            refits[key] = residual
        residual = refits[key]
        inliers = residual <= config.phase_residual_threshold_rad
        inlier_count = int(inliers.sum())
        if inlier_count < config.min_inliers:
            continue
        candidate = (inlier_count, -float(residual[inliers].sum()), inliers)
        candidates.append(candidate)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    # A numerically tied score with a different output mask is sensitive to
    # closed-form roundoff. Replay cached legacy refits in the original order,
    # without drawing any new samples or changing the strict ranking rule.
    if best is not None and any(
        item[0] == best[0] and abs(item[1] - best[1]) <= count * tolerance
        and not np.array_equal(item[2], best[2]) for item in candidates
    ):
        best = None
        legacy_refits = {}
        for usable_pair, initial in zip(usable, masks):
            if not usable_pair or int(initial.sum()) < config.min_inliers:
                continue
            key = initial.tobytes()
            if key not in legacy_refits:
                relative_times = times_s - times_s[initial][0]
                design = np.column_stack((np.ones(count), relative_times))
                intercept, slope = np.linalg.lstsq(design[initial], phase_rad[initial], rcond=None)[0]
                legacy_refits[key] = np.abs(phase_rad - (intercept + slope * relative_times))
            residual = legacy_refits[key]
            inliers = residual <= config.phase_residual_threshold_rad
            inlier_count = int(inliers.sum())
            if inlier_count < config.min_inliers:
                continue
            candidate = (inlier_count, -float(residual[inliers].sum()), inliers)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    return None if best is None else best[2]


def _ransac_rotation_plane(
    quaternions: np.ndarray,
    config: AngularVelocityConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Robustly find the dominant quaternion plane and its inlier mask."""

    count = len(quaternions)
    if count < config.ransac_sample_size:
        return None
    random = np.random.default_rng(seed)
    best: tuple[int, float, np.ndarray, np.ndarray, np.ndarray] | None = None
    plane_cache = {}
    def fit(indices):
        key = (indices.dtype.str, indices.shape, indices.tobytes())
        if key not in plane_cache:
            plane_cache[key] = _fit_rotation_plane(quaternions[indices])
        return plane_cache[key]
    def residual_only(basis):
        # Same arithmetic as _project_to_rotation_plane, without unused phase
        # extraction and normalized projected quaternions in every hypothesis.
        return np.maximum(0.0, 1.0 - np.linalg.norm(quaternions @ basis.T, axis=1))
    for _ in range(config.ransac_iterations):
        sample = random.choice(count, size=config.ransac_sample_size, replace=False)
        basis, _ = fit(sample)
        for _ in range(2):
            residual = residual_only(basis)
            inliers = residual <= config.plane_residual_threshold
            if int(inliers.sum()) < config.min_inliers:
                break
            basis, singular_values = fit(inliers)
        else:
            residual = residual_only(basis)
            inliers = residual <= config.plane_residual_threshold
            inlier_count = int(inliers.sum())
            if inlier_count < config.min_inliers:
                continue
            total_residual = float(residual[inliers].sum())
            candidate = (inlier_count, -total_residual, basis, inliers, singular_values)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        return None

    _, _, basis, inliers, _ = best
    # One final all-inlier refit makes the returned phase independent of the
    # final RANSAC sample.
    basis, singular_values = _fit_rotation_plane(quaternions[inliers])
    _, _, residual = _project_to_rotation_plane(quaternions, basis)
    inliers = residual <= config.plane_residual_threshold
    if int(inliers.sum()) < config.min_inliers:
        return None
    basis, singular_values = _fit_rotation_plane(quaternions[inliers])
    return basis, inliers, singular_values


def estimate_angular_velocity(
    records: list[ProcessedFrame],
    config: AngularVelocityConfig,
    seed: int,
) -> AngularVelocityEstimate:
    """Estimate constant angular velocity from valid template-to-camera poses.

    The implementation follows the original spindoe QuateRA path after
    single-frame pose estimation: quaternion-plane RANSAC, phase extraction,
    phase unwrapping, and linear phase regression.  The current project uses
    ``R(template -> camera)``.  The quaternion-plane basis has an unavoidable
    sign ambiguity, so the final sign is selected by directly checking which
    constant-spin prediction best reconstructs the inlier matrices.  This
    replaces the old project's fixed empirical sign flip.
    """

    valid_positions: list[int] = []
    matrices: list[np.ndarray] = []
    times: list[float] = []
    for position, record in enumerate(records):
        matrix = _parse_rotation_matrix(record.result)
        if matrix is not None:
            valid_positions.append(position)
            matrices.append(matrix)
            times.append(record.timed.elapsed_s)
    positions_array = np.asarray(valid_positions, dtype=int)
    times_array = np.asarray(times, dtype=np.float64)
    if len(matrices) < config.min_inliers:
        return AngularVelocityEstimate.unavailable(
            f"Only {len(matrices)} valid poses; need at least {config.min_inliers}",
            positions_array,
            times_array,
        )
    if np.any(np.diff(times_array) <= 0.0):
        return AngularVelocityEstimate.unavailable(
            "Valid-pose timestamps are not strictly increasing",
            positions_array,
            times_array,
        )

    rotation_matrices = np.stack(matrices)
    quaternions = _quaternions_wxyz(rotation_matrices)
    ransac = _ransac_rotation_plane(quaternions, config, seed)
    if ransac is None:
        return AngularVelocityEstimate.unavailable(
            "Quaternion-plane RANSAC did not find enough consistent poses",
            positions_array,
            times_array,
        )
    basis, plane_inlier_mask, singular_values = ransac
    _, phase_all, plane_residuals = _project_to_rotation_plane(quaternions, basis)
    plane_inlier_indices = np.flatnonzero(plane_inlier_mask)
    plane_inlier_times = times_array[plane_inlier_indices]
    plane_wrapped_phase = phase_all[plane_inlier_indices]
    plane_unwrapped_phase, _ = unwrap_phase(
        plane_inlier_times,
        plane_wrapped_phase,
    )
    phase_inlier_mask = _ransac_phase_line(
        plane_inlier_times,
        plane_unwrapped_phase,
        config,
        seed + 1,
    )
    if phase_inlier_mask is None:
        return AngularVelocityEstimate.unavailable(
            "Phase-time RANSAC did not find enough consistent poses",
            positions_array,
            times_array,
        )
    inlier_indices = plane_inlier_indices[phase_inlier_mask]
    # Phase RANSAC may remove poses that happen to lie near the correct
    # quaternion plane but have the wrong time.  Refit the plane from the
    # combined inliers before extracting the final axis and phase.
    basis, singular_values = _fit_rotation_plane(quaternions[inlier_indices])
    _, phase_all, plane_residuals = _project_to_rotation_plane(quaternions, basis)
    inlier_times = times_array[inlier_indices]
    wrapped_phase = phase_all[inlier_indices]
    unwrapped_phase, _ = unwrap_phase(inlier_times, wrapped_phase)
    refined_phase_mask = _ransac_phase_line(
        inlier_times,
        unwrapped_phase,
        config,
        seed + 2,
    )
    if refined_phase_mask is None:
        return AngularVelocityEstimate.unavailable(
            "Refined phase-time RANSAC did not find enough consistent poses",
            positions_array,
            times_array,
        )
    inlier_indices = inlier_indices[refined_phase_mask]
    basis, singular_values = _fit_rotation_plane(quaternions[inlier_indices])
    _, phase_all, plane_residuals = _project_to_rotation_plane(quaternions, basis)
    inlier_times = times_array[inlier_indices]
    wrapped_phase = phase_all[inlier_indices]
    unwrapped_phase, _ = unwrap_phase(inlier_times, wrapped_phase)
    fitted_phase, intercept, slope, r_squared = _phase_line_fit(
        inlier_times, unwrapped_phase
    )

    u1, u2 = basis
    axis_rotation = _rotation_from_wxyz(u2) * _rotation_from_wxyz(u1).inv()
    axis_rotvec = axis_rotation.as_rotvec()
    axis_norm = float(np.linalg.norm(axis_rotvec))
    if axis_norm <= 1e-12:
        return AngularVelocityEstimate.unavailable(
            "Quaternion-plane axis is degenerate",
            positions_array,
            times_array,
        )
    camera_axis = axis_rotvec / axis_norm
    omega_camera = camera_axis * slope
    inlier_record_positions = positions_array[inlier_indices]
    reference_cache = _reference_pose_cache(rotation_matrices[inlier_indices], inlier_times)
    plus_index, plus_score = _select_reliable_reference_pose(
        rotation_matrices[inlier_indices], inlier_times, omega_camera,
        records, inlier_record_positions, reference_cache,
    )
    minus_index, minus_score = _select_reliable_reference_pose(
        rotation_matrices[inlier_indices], inlier_times, -omega_camera,
        records, inlier_record_positions, reference_cache,
    )
    if minus_score[0] < plus_score[0]:
        omega_camera *= -1.0
        reference_index, reference_score = minus_index, minus_score
    else:
        reference_index, reference_score = plus_index, plus_score
    reference_rotation = rotation_matrices[inlier_indices[reference_index]]
    reference = Rotation.from_matrix(reference_rotation)
    omega_template = reference.inv().apply(omega_camera)
    is_valid = r_squared >= config.min_phase_r_squared
    reason = None if is_valid else (
        f"Phase regression R^2={r_squared:.3f} is below "
        f"{config.min_phase_r_squared:.3f}"
    )
    return AngularVelocityEstimate(
        is_valid,
        reason,
        positions_array,
        inlier_record_positions,
        times_array,
        inlier_times,
        plane_residuals,
        wrapped_phase,
        unwrapped_phase,
        fitted_phase,
        unwrapped_phase - fitted_phase,
        singular_values,
        slope,
        intercept,
        r_squared,
        omega_camera,
        omega_template,
        float(inlier_times[reference_index]),
        reference_rotation,
        int(inlier_record_positions[reference_index]),
        float(reference_score[1]),
        float(reference_score[2]),
    )

def validate_angular_velocity_config(config: AngularVelocityConfig) -> None:
    """Validate the sequence-level QuateRA/RANSAC configuration."""

    if config.ransac_sample_size < 3 or config.ransac_iterations <= 0:
        raise ValueError("angular_velocity RANSAC sample size must be >=3 and iterations positive")
    if not 0.0 < config.plane_residual_threshold < 1.0:
        raise ValueError("angular_velocity.plane_residual_threshold must lie in (0,1)")
    if config.min_inliers < config.ransac_sample_size:
        raise ValueError("angular_velocity.min_inliers must be >= ransac_sample_size")
    if not 0.0 <= config.min_phase_r_squared <= 1.0:
        raise ValueError("angular_velocity.min_phase_r_squared must lie in [0,1]")
    if config.phase_ransac_iterations <= 0 or config.phase_residual_threshold_rad <= 0.0:
        raise ValueError("angular_velocity phase RANSAC iterations and residual threshold must be positive")
    fixed_center = config.fixed_hikrobot_ball_center_xy
    fixed_radius = config.fixed_hikrobot_ball_radius_px
    if (fixed_center is None) != (fixed_radius is None):
        raise ValueError("fixed HIKROBOT ball center and radius must be configured together")
    if fixed_center is not None:
        if len(fixed_center) != 2 or not np.all(np.isfinite([*fixed_center, fixed_radius])) or fixed_radius <= 0.0:
            raise ValueError("fixed HIKROBOT ball geometry must be finite with a positive radius")
    if not 0.0 <= config.lock_sequence_min_roi_confidence <= 1.0:
        raise ValueError("angular_velocity.lock_sequence_min_roi_confidence must lie in [0,1]")
