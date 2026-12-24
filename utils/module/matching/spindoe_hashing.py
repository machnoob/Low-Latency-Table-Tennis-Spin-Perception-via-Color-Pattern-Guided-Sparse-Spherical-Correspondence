"""Faithful port of SpinDOE's Bayesian geometric hashing matcher.

The hash-table, likelihood voting, candidate verification, and rotation
estimation below are adapted directly from ``python/baygeohasher.py`` and the
60x60 image-to-sphere conversion from ``python/doe.py`` in the original
SpinDOE repository.  This module only adds validation, structured results,
failure handling, and ``perf_counter`` timing for the common experiment API.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from time import perf_counter

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from scipy.special import gamma as gamma_function
from scipy.special import iv as modified_bessel
from scipy.stats import norm as gaussian


@dataclass(frozen=True)
class SpinDOEHashingConfig:
    """Original ``BayGeoHasher``/``DOE`` defaults used by SpinDOE."""

    likelihood_threshold: float = -5e4
    k_neighbors: int = 20
    upper_score_percentile: float = 50.0
    projection_likelihood_scale: float = 0.03
    min_feature_distance: float = 3.0
    kappa: float = 5e2
    beta: float = 0.0
    verification_rmse_threshold: float = 0.12
    roi_size: float = 60.0

    def validate(self) -> None:
        if not math.isfinite(self.likelihood_threshold):
            raise ValueError("SpinDOE likelihood_threshold must be finite")
        if self.k_neighbors < 1:
            raise ValueError("SpinDOE k_neighbors must be positive")
        if not 0.0 <= self.upper_score_percentile <= 100.0:
            raise ValueError("SpinDOE upper_score_percentile must lie in [0,100]")
        if self.projection_likelihood_scale <= 0.0:
            raise ValueError("SpinDOE projection_likelihood_scale must be positive")
        if self.min_feature_distance <= 0.0:
            raise ValueError("SpinDOE min_feature_distance must be positive")
        if self.kappa < 0.0:
            raise ValueError("SpinDOE kappa must be non-negative")
        if self.beta != 0.0:
            raise ValueError(
                "This faithful baseline supports SpinDOE's actually used beta=0 setting only"
            )
        if self.verification_rmse_threshold <= 0.0:
            raise ValueError("SpinDOE verification_rmse_threshold must be positive")
        if self.roi_size <= 0.0:
            raise ValueError("SpinDOE roi_size must be positive")


@dataclass(frozen=True)
class SpinDOEHashingResult:
    rotation_matrix: np.ndarray
    assignment: np.ndarray
    final_nearest_assignment: np.ndarray
    transport: np.ndarray
    basis_indices: np.ndarray
    verification_rmse: float
    score_matrix: np.ndarray
    candidate_bases: np.ndarray
    observation_points: np.ndarray
    hash_entry_count: int
    success: bool
    invalid_reason: str
    matching_time_ms: float

    @property
    def matched_count(self) -> int:
        return int(np.count_nonzero(self.assignment >= 0)) if self.success else 0


def spindoe_centers_to_sphere(
    centers_xy: np.ndarray,
    roi_size: float = 60.0,
) -> np.ndarray:
    """Reproduce ``DOE.kps2pt3d`` without changing its pixel convention.

    SpinDOE uses the full 60x60 image as the sphere's bounding square:
    ``x=2*(u/60-1/2)``, ``y=-2*(v/60-1/2)``.  Points outside the unit disc get
    ``z=0`` and are not renormalized in the original implementation.
    """

    centers = np.asarray(centers_xy, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1:] != (2,):
        raise ValueError("SpinDOE centers must have shape (M,2)")
    if not np.all(np.isfinite(centers)) or roi_size <= 0.0:
        raise ValueError("SpinDOE centers and roi_size must be finite and valid")
    x = 2.0 * (centers[:, 0] / roi_size - 0.5)
    y = -2.0 * (centers[:, 1] / roi_size - 0.5)
    radius_squared = x * x + y * y
    z = np.sqrt(np.maximum(0.0, 1.0 - radius_squared))
    return np.column_stack([x, y, z])


def adapt_centers_to_spindoe_roi(
    centers_xy: np.ndarray,
    ball_center_xy: tuple[float, float],
    ball_radius_px: float,
    spindoe_roi_size: float = 60.0,
) -> np.ndarray:
    """Map a padded current ROI to SpinDOE's ball-inscribed 60x60 ROI.

    This is an interface-only coordinate adapter.  The original DOE assumed
    that the ball radius was ``size/2``.  Current ROIs retain 1.2x padding, so
    using their pixels directly would shrink all spherical x/y coordinates.
    """

    centers = np.asarray(centers_xy, dtype=np.float64)
    center = np.asarray(ball_center_xy, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1:] != (2,) or center.shape != (2,):
        raise ValueError("SpinDOE ROI adapter expects centers (M,2) and ball center (2,)")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(center)):
        raise ValueError("SpinDOE ROI adapter coordinates must be finite")
    if not math.isfinite(ball_radius_px) or ball_radius_px <= 0.0:
        raise ValueError("SpinDOE ROI adapter ball radius must be positive")
    target_center = spindoe_roi_size / 2.0
    target_radius = spindoe_roi_size / 2.0
    return (centers - center[None, :]) * (target_radius / ball_radius_px) + target_center


def _generate_basis(points: np.ndarray) -> np.ndarray:
    """Direct port of ``BayGeoHasher.gen_basis``."""

    return np.asarray([points[0], points[1], np.cross(points[0], points[1])]).T


def _cartesian_to_hash(basis: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Direct port of ``BayGeoHasher.cart2hash``."""

    return (np.linalg.inv(basis) @ np.asarray(points).T).T


def _hash_to_cartesian(basis: np.ndarray, hash_values: np.ndarray) -> np.ndarray:
    """Direct port of ``BayGeoHasher.hash2cart``."""

    return (basis @ np.asarray(hash_values).T).T


def _generate_hash_table(
    reference_points: np.ndarray,
    min_feature_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct port of ``BayGeoHasher.gen_hash_table`` loop ordering."""

    values: list[np.ndarray] = []
    bases: list[tuple[int, int]] = []
    count = len(reference_points)
    for first in range(count):
        for second in range(count):
            if first == second:
                continue
            if np.linalg.norm(reference_points[first] - reference_points[second]) > min_feature_distance:
                continue
            basis = _generate_basis(reference_points[[first, second]])
            for feature in range(count):
                if feature == first or feature == second:
                    continue
                if np.linalg.norm(reference_points[first] - reference_points[feature]) > min_feature_distance:
                    continue
                values.append(_cartesian_to_hash(basis, reference_points[feature]))
                bases.append((first, second))
    if not values:
        raise ValueError("SpinDOE reference pattern produced an empty hash table")
    return np.asarray(values, dtype=np.float64), np.asarray(bases, dtype=np.int64)


def _kent_beta_zero_pdf(
    direction: np.ndarray,
    samples: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Exact beta=0 branch used by SpinDOE's vendored Kent distribution.

    SpinDOE calls ``kent(theta, phi, 0, kappa, beta).pdf`` with ``beta=0``.
    In that branch gamma1 is the normalized ``ball_point`` and the Kent density
    reduces to this normalized von Mises-Fisher density.  The normalizer below
    is the same expression as its ``KentDistribution.normalize`` implementation.
    """

    direction = direction / np.linalg.norm(direction)
    if kappa < 1e-12:
        return np.full(len(samples), 1.0 / (4.0 * math.pi), dtype=np.float64)
    normalizer = (
        2.0
        * math.pi
        * (0.5 * kappa) ** -0.5
        * modified_bessel(0.5, kappa)
        * gamma_function(0.5)
    )
    return np.exp(kappa * (samples @ direction)) / normalizer


def _log_likelihood(
    basis: np.ndarray,
    observation_point: np.ndarray,
    hash_values: np.ndarray,
    config: SpinDOEHashingConfig,
) -> np.ndarray:
    """Direct adaptation of ``BayGeoHasher.get_log_ll``."""

    cartesian_hashes = _hash_to_cartesian(basis, hash_values)
    norms = np.linalg.norm(cartesian_hashes, axis=1)
    normalized = cartesian_hashes / norms[:, None]
    sphere_likelihood = _kent_beta_zero_pdf(
        observation_point, normalized, config.kappa,
    ) * abs(np.linalg.det(basis))
    projection_likelihood = gaussian.pdf(
        norms, loc=1.0, scale=config.projection_likelihood_scale,
    )
    likelihood = sphere_likelihood * projection_likelihood
    return np.log(np.maximum(likelihood, 1e-10))


def _verify_basis(
    first: int,
    second: int,
    observations: np.ndarray,
    reference: np.ndarray,
    point_tree: KDTree,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Direct port of ``BayGeoHasher.verification`` plus returned assignments."""

    paired_reference = [reference[first], reference[second]]
    observation_to_reference, _ = Rotation.align_vectors(
        np.asarray(paired_reference), observations[:2],
    )
    if len(observations) > 2:
        _, nearest = point_tree.query(observation_to_reference.apply(observations[2:]), 1)
        paired_reference.extend(reference[np.asarray(nearest, dtype=np.int64)])
    assignment = np.r_[first, second, np.asarray(nearest, dtype=np.int64)] if len(observations) > 2 else np.asarray([first, second])
    paired_reference_array = np.asarray(paired_reference)
    observation_to_reference, rmse = Rotation.align_vectors(
        paired_reference_array,
        observations,
        weights=np.ones(len(observations), dtype=np.float64) / len(observations),
    )
    # The original method returns rot.inv(): template -> observation.
    template_to_observation = observation_to_reference.inv()
    _, final_nearest = point_tree.query(observation_to_reference.apply(observations), 1)
    return (
        template_to_observation.as_matrix(),
        float(rmse),
        assignment.astype(np.int64),
        np.asarray(final_nearest, dtype=np.int64),
    )


def _failure(
    observation_count: int,
    template_count: int,
    observation_points: np.ndarray,
    reason: str,
    started: float,
    score_matrix: np.ndarray | None = None,
    hash_entry_count: int = 0,
) -> SpinDOEHashingResult:
    return SpinDOEHashingResult(
        np.eye(3),
        np.full(observation_count, -1, dtype=np.int64),
        np.full(observation_count, -1, dtype=np.int64),
        np.zeros((observation_count, template_count), dtype=np.float64),
        np.full(2, -1, dtype=np.int64),
        float("inf"),
        np.full((template_count, template_count), np.nan) if score_matrix is None else score_matrix,
        np.empty((0, 2), dtype=np.int64),
        observation_points,
        hash_entry_count,
        False,
        reason,
        (perf_counter() - started) * 1000.0,
    )


@lru_cache(maxsize=8)
def _prepared_template(shape, content: bytes, min_feature_distance: float):
    reference = np.frombuffer(content, dtype=np.float64).reshape(shape)
    table, bases = _generate_hash_table(reference, min_feature_distance)
    table.setflags(write=False)
    bases.setflags(write=False)
    return table, bases, KDTree(table), KDTree(reference)


def prepare_spindoe_template(reference_points, config):
    """Initialize reusable template structures; excluded from online timing.

    Content-based keys invalidate on template coordinates/order or the hash
    construction threshold changing. Other query settings do not affect them.
    """
    config.validate()
    reference = np.ascontiguousarray(reference_points, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != 3 or not np.isfinite(reference).all():
        raise ValueError("SpinDOE template must contain finite Nx3 points")
    return _prepared_template(reference.shape, reference.tobytes(), float(config.min_feature_distance))


def spindoe_geometric_hashing(
    observation_points: np.ndarray,
    reference_points: np.ndarray,
    config: SpinDOEHashingConfig,
) -> SpinDOEHashingResult:
    """Reuse template hashes; time online voting, verification and pose estimation."""

    config.validate()
    started = perf_counter()
    observations = np.asarray(observation_points, dtype=np.float64)
    reference = np.asarray(reference_points, dtype=np.float64)
    if observations.ndim != 2 or observations.shape[1:] != (3,):
        raise ValueError("SpinDOE observation_points must have shape (M,3)")
    if reference.ndim != 2 or reference.shape[1:] != (3,):
        raise ValueError("SpinDOE reference_points must have shape (N,3)")
    if not np.all(np.isfinite(observations)) or not np.all(np.isfinite(reference)):
        raise ValueError("SpinDOE inputs must be finite")
    count, reference_count = len(observations), len(reference)
    if count < 3:
        return _failure(
            count, reference_count, observations,
            f"SpinDOE geometric hashing needs at least 3 observations, got {count}",
            started,
        )

    try:
        hash_table, hash_bases, hash_tree, point_tree = prepare_spindoe_template(reference, config)
        started = perf_counter()  # Initialization is not steady-state matching.
        score = np.full((reference_count, reference_count), np.nan)
        observation_basis = _generate_basis(observations[:2])
        features = _cartesian_to_hash(observation_basis, observations[2:])
    except (ValueError, np.linalg.LinAlgError) as error:
        return _failure(
            count, reference_count, observations,
            f"SpinDOE hash construction failed: {error}", started,
        )

    neighbor_count = min(config.k_neighbors, len(hash_table))
    for feature_offset, feature in enumerate(features):
        _, neighbor_indices = hash_tree.query(feature, neighbor_count)
        neighbor_indices = np.atleast_1d(neighbor_indices).astype(np.int64)
        likelihood = _log_likelihood(
            observation_basis,
            observations[feature_offset + 2],
            hash_table[neighbor_indices],
            config,
        )
        valid = likelihood > config.likelihood_threshold
        for index, is_valid in enumerate(valid):
            if not is_valid:
                continue
            first, second = hash_bases[neighbor_indices[index]]
            if np.isnan(score[first, second]):
                score[first, second] = 0.0
            score[first, second] += likelihood[index]

    if not np.any(np.isfinite(score)):
        return _failure(
            count, reference_count, observations,
            "SpinDOE hash lookup produced no valid reference basis",
            started, score, len(hash_table),
        )
    score_limit = np.nanpercentile(score, config.upper_score_percentile)
    candidate_bases = np.argwhere(score >= score_limit).astype(np.int64)
    if not len(candidate_bases):
        return _failure(
            count, reference_count, observations,
            "SpinDOE percentile voting produced no candidate basis",
            started, score, len(hash_table),
        )

    verified: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
    for first, second in candidate_bases:
        try:
            verification = _verify_basis(
                int(first), int(second), observations, reference, point_tree,
            )
            verified.append((np.asarray([first, second], dtype=np.int64), *verification))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if not verified:
        return _failure(
            count, reference_count, observations,
            "SpinDOE geometric verification failed for every candidate basis",
            started, score, len(hash_table),
        )
    best_index = int(np.argmin([item[2] for item in verified]))
    selected_basis, rotation_matrix, rmse, assignment, final_nearest = verified[best_index]
    success = rmse <= config.verification_rmse_threshold
    reason = "" if success else (
        f"SpinDOE verification RMSE {rmse:.6f} exceeds "
        f"{config.verification_rmse_threshold:.6f}"
    )
    transport = np.zeros((count, reference_count), dtype=np.float64)
    if success:
        transport[np.arange(count), assignment] = 1.0
    return SpinDOEHashingResult(
        rotation_matrix,
        assignment,
        final_nearest,
        transport,
        selected_basis,
        rmse,
        score,
        candidate_bases,
        observations,
        len(hash_table),
        success,
        reason,
        (perf_counter() - started) * 1000.0,
    )


def spindoe_match_centers(
    centers_xy: np.ndarray,
    reference_points: np.ndarray,
    config: SpinDOEHashingConfig,
    ball_center_xy: tuple[float, float] | None = None,
    ball_radius_px: float | None = None,
) -> SpinDOEHashingResult:
    """Time the complete valid-center -> SpinDOE matcher interface."""

    prepare_spindoe_template(reference_points, config)
    started = perf_counter()
    centers = np.asarray(centers_xy, dtype=np.float64)
    if ball_center_xy is not None or ball_radius_px is not None:
        if ball_center_xy is None or ball_radius_px is None:
            raise ValueError("SpinDOE ROI adaptation requires both ball center and radius")
        centers = adapt_centers_to_spindoe_roi(
            centers,
            ball_center_xy,
            ball_radius_px,
            config.roi_size,
        )
    observations = spindoe_centers_to_sphere(centers, config.roi_size)
    result = spindoe_geometric_hashing(observations, reference_points, config)
    return replace(result, matching_time_ms=(perf_counter() - started) * 1000.0)


__all__ = [
    "SpinDOEHashingConfig",
    "SpinDOEHashingResult",
    "adapt_centers_to_spindoe_roi",
    "spindoe_centers_to_sphere",
    "spindoe_geometric_hashing",
    "spindoe_match_centers",
]
