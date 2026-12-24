"""Gold--Rangarajan graduated-assignment graph matching baseline.

This restores the archived GA mathematics: attributed unary affinity,
dense pairwise compatibility, explicit two-sided dummy assignments,
deterministic annealing, repeated Softassign/Sinkhorn normalization, and one
final Hungarian discretization.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class GraduatedAssignmentConfig:
    lambda_edge: float = 1.0
    sigma_distance: float = 0.15
    beta_init: float = 0.5
    beta_max: float = 20.0
    beta_factor: float = 2.0
    softassign_iters: int = 5
    sinkhorn_iters: int = 50
    sinkhorn_tolerance: float = 1e-6
    damping: float = 0.5
    outlier_score: float = 0.40

    def validate(self) -> None:
        if self.lambda_edge < 0 or self.sigma_distance <= 0:
            raise ValueError("lambda_edge must be non-negative and sigma_distance positive")
        if self.beta_init <= 0 or self.beta_max < self.beta_init or self.beta_factor <= 1:
            raise ValueError("Require 0 < beta_init <= beta_max and beta_factor > 1")
        if self.softassign_iters < 1 or self.sinkhorn_iters < 1 or self.sinkhorn_tolerance <= 0:
            raise ValueError("softassign/sinkhorn iterations and tolerance must be positive")
        if not 0 <= self.damping < 1:
            raise ValueError("damping must lie in [0,1)")
        if not np.isfinite(self.outlier_score):
            raise ValueError("outlier_score must be finite")


@dataclass(frozen=True)
class GraduatedAssignmentResult:
    assignment: np.ndarray
    transport: np.ndarray
    augmented_transport: np.ndarray
    node_affinity: np.ndarray
    matched_probabilities: np.ndarray
    objective: float
    matching_time_ms: float
    beta_schedule: tuple[float, ...]

    @property
    def matched_count(self) -> int:
        return int(np.count_nonzero(self.assignment >= 0))


def _sinkhorn(
    logits: np.ndarray,
    allowed: np.ndarray,
    iterations: int,
    tolerance: float,
) -> np.ndarray:
    """Exponentiate supported logits and enforce two-way constraints."""
    finite_logits = logits[allowed]
    shifted = logits - float(np.max(finite_logits))
    matrix = np.zeros_like(logits, dtype=np.float64)
    matrix[allowed] = np.exp(np.clip(shifted[allowed], -700.0, 0.0))
    for _ in range(iterations):
        previous = matrix.copy()
        matrix /= np.maximum(matrix.sum(axis=1, keepdims=True), 1e-300)
        matrix /= np.maximum(matrix.sum(axis=0, keepdims=True), 1e-300)
        if float(np.max(np.abs(matrix - previous))) <= tolerance:
            break
    return matrix


def _augmented_support(num_observations: int, num_templates: int) -> np.ndarray:
    """Allow real matches, dedicated outliers, and dummy completion."""
    size = num_observations + num_templates
    allowed = np.zeros((size, size), dtype=bool)
    allowed[:num_observations, :num_templates] = True
    allowed[np.arange(num_observations), num_templates + np.arange(num_observations)] = True
    allowed[num_observations + np.arange(num_templates), np.arange(num_templates)] = True
    allowed[num_observations:, num_templates:] = True
    return allowed


def graduated_assignment(
    observation_distances: np.ndarray,
    template_distances: np.ndarray,
    color_probabilities: np.ndarray,
    valid_confidences: np.ndarray,
    template_color_ids: np.ndarray,
    config: GraduatedAssignmentConfig,
) -> GraduatedAssignmentResult:
    """Match a partial observed attributed graph to the full template graph."""
    config.validate()
    started = perf_counter()
    observation_distances = np.asarray(observation_distances, dtype=np.float64)
    template_distances = np.asarray(template_distances, dtype=np.float64)
    color_probabilities = np.asarray(color_probabilities, dtype=np.float64)
    valid_confidences = np.asarray(valid_confidences, dtype=np.float64)
    template_color_ids = np.asarray(template_color_ids, dtype=np.int64)
    m = observation_distances.shape[0]
    n = template_distances.shape[0]
    if m == 0 or n == 0:
        raise ValueError("Graduated assignment needs non-empty observed and template graphs")
    if observation_distances.shape != (m, m) or template_distances.shape != (n, n):
        raise ValueError("Distance matrices must be square")
    if color_probabilities.ndim != 2 or color_probabilities.shape[0] != m:
        raise ValueError("color_probabilities must have shape (M,C)")
    if valid_confidences.shape != (m,) or template_color_ids.shape != (n,):
        raise ValueError("valid confidences/template colors have incompatible shapes")
    if np.any(template_color_ids < 0) or np.any(template_color_ids >= color_probabilities.shape[1]):
        raise ValueError("Template color id is outside detector color posterior range")

    # Hard-color unary evidence; keep the dense GA optimization unchanged.
    # The legacy posterior-shaped input is reduced to argmax immediately.
    predicted_colors = np.argmax(color_probabilities, axis=1)
    node_affinity = valid_confidences[:, None] * (predicted_colors[:, None] == template_color_ids[None, :])
    distance_delta = observation_distances[:, :, None, None] - template_distances[None, None, :, :]
    edge_affinity = np.exp(-distance_delta * distance_delta / (2.0 * config.sigma_distance**2))
    edge_mask = (
        (~np.eye(m, dtype=bool))[:, :, None, None]
        & (~np.eye(n, dtype=bool))[None, None, :, :]
    )
    edge_affinity *= edge_mask

    size = m + n
    allowed = _augmented_support(m, n)
    base_scores = np.zeros((size, size), dtype=np.float64)
    base_scores[:m, :n] = node_affinity
    base_scores[np.arange(m), n + np.arange(m)] = config.outlier_score
    base_scores[m + np.arange(n), np.arange(n)] = config.outlier_score
    base_scores[~allowed] = -np.inf
    assignment_matrix = _sinkhorn(
        config.beta_init * base_scores,
        allowed,
        config.sinkhorn_iters,
        config.sinkhorn_tolerance,
    )

    beta_values: list[float] = []
    beta = config.beta_init
    edge_scale = config.lambda_edge / max(m - 1, 1)
    while True:
        beta_values.append(beta)
        for _ in range(config.softassign_iters):
            compatibility = node_affinity + edge_scale * np.einsum(
                "ikjl,kl->ij", edge_affinity, assignment_matrix[:m, :n], optimize=True,
            )
            scores = base_scores.copy()
            scores[:m, :n] = compatibility
            candidate = _sinkhorn(
                beta * scores, allowed, config.sinkhorn_iters, config.sinkhorn_tolerance,
            )
            assignment_matrix = (
                config.damping * assignment_matrix
                + (1.0 - config.damping) * candidate
            )
        if beta >= config.beta_max:
            break
        beta = min(config.beta_max, beta * config.beta_factor)

    rows, columns = linear_sum_assignment(-assignment_matrix)
    discrete = np.full(m, -1, dtype=np.int64)
    matched_probabilities = np.zeros(m, dtype=np.float64)
    for row, column in zip(rows.tolist(), columns.tolist()):
        if row < m and column < n:
            discrete[row] = column
            matched_probabilities[row] = assignment_matrix[row, column]
    transport = np.zeros((m, n), dtype=np.float64)
    matched_rows = np.flatnonzero(discrete >= 0)
    if len(matched_rows):
        transport[matched_rows, discrete[matched_rows]] = 1.0
    edge_objective = float(np.einsum(
        "ij,ikjl,kl->", transport, edge_affinity, transport, optimize=True,
    ))
    objective = float(np.sum(node_affinity * transport) + edge_scale * edge_objective)
    return GraduatedAssignmentResult(
        assignment=discrete,
        transport=transport,
        augmented_transport=assignment_matrix,
        node_affinity=node_affinity,
        matched_probabilities=matched_probabilities,
        objective=objective,
        matching_time_ms=(perf_counter() - started) * 1000.0,
        beta_schedule=tuple(beta_values),
    )


__all__ = ["GraduatedAssignmentConfig", "GraduatedAssignmentResult", "graduated_assignment"]
