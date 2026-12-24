"""ASSGA: Adaptive Sparse Graph Assignment with conditional pose verification.

The method uses hard predicted-color candidate reduction, one sparse graph
propagation step, Hungarian assignment, and ambiguity-triggered clique
proposals. Candidate rotations share the same pose-conditioned
verification, winning-inlier refit, and final SVD rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix

from utils.module.pose.wahba import estimate_rotation_hard
from utils.module.matching.clique_candidates import clique_assignments, maximal_clique_assignments


@dataclass(frozen=True)
class ASSGAConfig:
    """Sparse front-end and clique candidate controls."""

    lambda_edge: float = 1.0
    sigma_distance: float = 0.15
    distance_consistency_threshold: float = 0.30
    outlier_score: float = 0.40
    ambiguity_margin: float = 0.18
    minimum_assignment_margin: float = -0.40
    graph_consistency_threshold: float = 0.82
    verification_inlier_threshold_deg: float = 12.0
    verification_min_inliers: int = 3
    # The final matcher consumes only the detector's hard color label.  This
    # switch exists solely for the candidate-reduction ablation.
    use_color_prior: bool = True
    use_color_candidate_reduction: bool = True
    use_graph_propagation: bool = True
    refinement_policy: str = "adaptive"
    hypothesis_strategy: str = "maximal_clique"
    clique_seed_budget: int = 64
    maximal_clique_selection: str = "node_guided"

    def validate(self) -> None:
        if self.lambda_edge < 0 or self.sigma_distance <= 0 or self.distance_consistency_threshold <= 0:
            raise ValueError("Sparse graph scales must be positive")
        if not all(np.isfinite(value) for value in (
            self.outlier_score, self.ambiguity_margin, self.minimum_assignment_margin,
        )):
            raise ValueError("ASSGA scores must be finite")
        if not 0 <= self.graph_consistency_threshold <= 1:
            raise ValueError("graph_consistency_threshold must lie in [0,1]")
        if not 0 < self.verification_inlier_threshold_deg < 180 or self.verification_min_inliers < 3:
            raise ValueError("Invalid ASSGA verification controls")
        if not all(isinstance(value, (bool, np.bool_)) for value in (
            self.use_color_prior,
            self.use_color_candidate_reduction,
            self.use_graph_propagation,
        )):
            raise ValueError("ASSGA module controls must be boolean")
        if self.refinement_policy not in {"adaptive", "always", "never"}:
            raise ValueError("refinement_policy must be 'adaptive', 'always', or 'never'")
        if self.hypothesis_strategy not in {"clique", "maximal_clique"}:
            raise ValueError("hypothesis_strategy must be 'clique' or 'maximal_clique'")
        if self.maximal_clique_selection not in {"node_guided", "all"}:
            raise ValueError("maximal_clique_selection must be 'node_guided' or 'all' (pruning ablation)")
        if not isinstance(self.clique_seed_budget, (int, np.integer)) or isinstance(self.clique_seed_budget, (bool, np.bool_)) or self.clique_seed_budget < 1:
            raise ValueError("clique_seed_budget must be a positive integer")


@dataclass(frozen=True)
class ASSGAResult:
    assignment: np.ndarray
    transport: np.ndarray
    rotation_matrix: np.ndarray
    angular_residual_deg: np.ndarray
    node_affinity: np.ndarray
    matched_scores: np.ndarray
    matching_time_ms: float
    one_step_time_ms: float
    refinement_time_ms: float
    ambiguous: bool
    refinement_triggered: bool
    selected_hypothesis_type: str
    ambiguity_reasons: tuple[str, ...]
    mean_assignment_margin: float
    minimum_assignment_margin: float
    graph_consistency_score: float
    assignment_hypotheses_evaluated: int
    original_candidate_count: int
    retained_candidate_count: int
    graph_edge_count: int
    pruning_ratio: float
    hungarian_matrix_shape: tuple[int, int]
    candidate_counts_per_observation: tuple[int, ...]
    candidate_set_sha256: str
    uses_color_candidate_reduction: bool
    hypothesis_strategy: str = "maximal_clique"
    clique_seed_count: int = 0
    clique_candidate_count: int = 0
    clique_search_time_ms: float = 0.0
    maximal_clique_selection: str | None = None
    maximal_cliques_enumerated: int = 0
    node_guided_clique_count: int = 0
    clique_hypotheses_retained: int = 0

    @property
    def matched_count(self) -> int:
        return int(np.count_nonzero(self.assignment >= 0))


def _validate_inputs(od, td, observation_colors, confidence, template_colors):
    m, n = od.shape[0], td.shape[0]
    if m == 0 or n == 0 or od.shape != (m, m) or td.shape != (n, n):
        raise ValueError("ASSGA requires non-empty square distance matrices")
    if (
        observation_colors.shape != (m,)
        or confidence.shape != (m,)
        or template_colors.shape != (n,)
    ):
        raise ValueError("ASSGA observation attributes have incompatible shapes")
    if np.any(observation_colors < 0) or np.any(template_colors < 0):
        raise ValueError("ASSGA color IDs must be non-negative")
    if not set(observation_colors.tolist()).issubset(set(template_colors.tolist())):
        raise ValueError("Every observed color ID must occur in the template")
    return m, n


def _prune_candidates(
    observation_colors: np.ndarray,
    template_colors: np.ndarray,
    use_color_candidate_reduction: bool = True,
):
    observations, templates = [], []
    for row, color_id in enumerate(observation_colors):
        selected = (
            np.flatnonzero(template_colors == color_id)
            if use_color_candidate_reduction
            else np.arange(len(template_colors))
        )
        observations.extend([row] * len(selected))
        templates.extend(selected.tolist())
    return np.asarray(observations, dtype=np.int64), np.asarray(templates, dtype=np.int64)


def _sparse_compatibility(candidate_obs, candidate_tpl, od, td, config):
    rows, cols, values, edges = [], [], [], 0
    for left in range(len(candidate_obs)):
        for right in range(left + 1, len(candidate_obs)):
            oi, oj = int(candidate_obs[left]), int(candidate_obs[right])
            ti, tj = int(candidate_tpl[left]), int(candidate_tpl[right])
            if oi == oj or ti == tj:
                continue
            delta = float(od[oi, oj] - td[ti, tj])
            if abs(delta) > config.distance_consistency_threshold:
                continue
            weight = float(np.exp(-(delta * delta) / (2.0 * config.sigma_distance**2)))
            rows.extend((left, right)); cols.extend((right, left)); values.extend((weight, weight)); edges += 1
    size = len(candidate_obs)
    return coo_matrix((values, (rows, cols)), shape=(size, size), dtype=np.float64), edges


def _candidate_lookup(candidate_obs, candidate_tpl, scores, assignment, outlier):
    maps = [dict() for _ in range(len(assignment))]
    for oi, ti, score in zip(candidate_obs, candidate_tpl, scores):
        maps[int(oi)][int(ti)] = float(score)
    margins = np.empty(len(assignment), dtype=np.float64)
    for oi, selected in enumerate(assignment):
        selected_score = outlier if selected < 0 else maps[oi][int(selected)]
        alternatives = [score for ti, score in maps[oi].items() if ti != int(selected)]
        if selected >= 0: alternatives.append(outlier)
        margins[oi] = selected_score - (max(alternatives) if alternatives else outlier)
    return maps, margins


def _selected_graph_consistency(assignment, od, td, sigma):
    matched = np.flatnonzero(assignment >= 0)
    if len(matched) < 2: return 0.0
    values = []
    for left, right in combinations(matched.tolist(), 2):
        delta = od[left, right] - td[int(assignment[left]), int(assignment[right])]
        values.append(float(np.exp(-(delta * delta) / (2.0 * sigma**2))))
    return float(np.mean(values))


def _hungarian_score_matrix(score_maps, outlier):
    templates = np.asarray(sorted({ti for row in score_maps for ti in row}), dtype=np.int64)
    columns = {int(ti): index for index, ti in enumerate(templates)}
    matrix = np.full((len(score_maps), len(templates) + len(score_maps)), -1e12, dtype=np.float64)
    for oi, row in enumerate(score_maps):
        for ti, score in row.items(): matrix[oi, columns[ti]] = score
    matrix[np.arange(len(score_maps)), len(templates) + np.arange(len(score_maps))] = outlier
    return matrix, templates


def _solve_assignment(scores, templates):
    rows, columns = linear_sum_assignment(-scores)
    assignment = np.full(scores.shape[0], -1, dtype=np.int64)
    for row, column in zip(rows.tolist(), columns.tolist()):
        if column < len(templates) and scores[row, column] > -5e11: assignment[row] = int(templates[column])
    return assignment


def _estimate_rotation(assignment, observations, template, minimum):
    matched = np.flatnonzero(assignment >= 0)
    return None if len(matched) < minimum else estimate_rotation_hard(template[assignment[matched]], observations[matched])


def _verify_rotation(
    rotation, observations, template, observation_colors, confidence,
    template_colors, allowed, threshold, use_color_prior=True,
):
    rotated = template @ rotation.T
    angular = np.degrees(np.arccos(np.clip(observations @ rotated.T, -1.0, 1.0)))
    m, n = angular.shape; costs = np.full((m, n + m), 1e6)
    costs[:, :n][allowed] = angular[allowed]; costs[np.arange(m), n + np.arange(m)] = threshold
    rows, columns = linear_sum_assignment(costs); assignment = np.full(m, -1, dtype=np.int64); residual = np.full(m, np.inf)
    for row, column in zip(rows.tolist(), columns.tolist()):
        if column < n and allowed[row, column] and angular[row, column] <= threshold:
            assignment[row] = column; residual[row] = angular[row, column]
    inliers = np.flatnonzero(assignment >= 0)
    attribute_score = float(np.mean(
        confidence[inliers]
        * ((observation_colors[inliers] == template_colors[assignment[inliers]])
           if use_color_prior else np.ones(len(inliers)))
    )) if len(inliers) else 0.0
    mean_residual = float(np.mean(residual[inliers])) if len(inliers) else float("inf")
    return (len(inliers), attribute_score, -mean_residual), assignment, residual


def assga(
    observation_points: np.ndarray,
    template_points: np.ndarray,
    observation_distances: np.ndarray,
    template_distances: np.ndarray,
    observation_color_ids: np.ndarray,
    valid_confidences: np.ndarray,
    template_color_ids: np.ndarray,
    config: ASSGAConfig,
) -> ASSGAResult:
    """Run the sparse matcher with ambiguity-triggered assignment alternatives."""

    config.validate()
    started = perf_counter()
    observations = np.asarray(observation_points, dtype=np.float64)
    template = np.asarray(template_points, dtype=np.float64)
    observation_distances = np.asarray(observation_distances, dtype=np.float64)
    template_distances = np.asarray(template_distances, dtype=np.float64)
    observation_colors = np.asarray(observation_color_ids, dtype=np.int64)
    confidences = np.asarray(valid_confidences, dtype=np.float64)
    template_colors = np.asarray(template_color_ids, dtype=np.int64)
    m, n = _validate_inputs(
        observation_distances, template_distances, observation_colors,
        confidences, template_colors,
    )

    # Construct the sparse graph once over same-predicted-color candidates.
    one_step_started = perf_counter()
    node_affinity = (
        confidences[:, None]
        * ((observation_colors[:, None] == template_colors[None, :])
           if config.use_color_prior else np.ones((m, n), dtype=bool))
    )
    candidate_observations, candidate_templates = _prune_candidates(
        observation_colors, template_colors,
        config.use_color_candidate_reduction and config.use_color_prior,
    )
    prior = node_affinity[candidate_observations, candidate_templates]
    compatibility, graph_edge_count = _sparse_compatibility(
        candidate_observations, candidate_templates,
        observation_distances, template_distances, config,
    )
    edge_scale = config.lambda_edge / max(m - 1, 1)
    propagated = prior.copy()
    if config.use_graph_propagation:
        propagated += edge_scale * np.asarray(
            compatibility.tocsr() @ prior,
        ).reshape(-1)
    initial_score_maps: list[dict[int, float]] = [dict() for _ in range(m)]
    for observation, template_index, score in zip(
        candidate_observations, candidate_templates, propagated,
    ):
        initial_score_maps[int(observation)][int(template_index)] = float(score)
    score_matrix, retained_templates = _hungarian_score_matrix(
        initial_score_maps, config.outlier_score,
    )
    initial_assignment = _solve_assignment(score_matrix, retained_templates)
    one_step_time_ms = (perf_counter() - one_step_started) * 1000.0

    score_maps, margins = _candidate_lookup(
        candidate_observations, candidate_templates, propagated,
        initial_assignment, config.outlier_score,
    )
    mean_margin = float(np.mean(margins))
    minimum_margin = float(np.min(margins))
    graph_consistency = _selected_graph_consistency(
        initial_assignment, observation_distances, template_distances,
        config.sigma_distance,
    )
    reasons: list[str] = []
    if mean_margin < config.ambiguity_margin:
        reasons.append("mean_assignment_margin")
    if minimum_margin < config.minimum_assignment_margin:
        reasons.append("minimum_assignment_margin")
    if graph_consistency < config.graph_consistency_threshold:
        reasons.append("graph_consistency")
    ambiguous = bool(reasons)

    assignment = initial_assignment.copy()
    rotation = _estimate_rotation(
        assignment, observations, template, config.verification_min_inliers,
    )
    residual = np.full(m, np.inf, dtype=np.float64)
    hypotheses_evaluated = 0
    refinement_time_ms = 0.0
    refinement_triggered = bool(
        config.refinement_policy == "always"
        or (config.refinement_policy == "adaptive" and ambiguous)
    )
    selected_hypothesis_type = "one_step"
    clique_seed_count = clique_candidate_count = 0
    clique_search_time_ms = 0.0
    maximal_cliques_enumerated = node_guided_clique_count = clique_hypotheses_retained = 0
    if refinement_triggered:
        refinement_started = perf_counter()
        if config.hypothesis_strategy == "clique":
            search_started = perf_counter()
            assignment_hypotheses, clique_seed_count, clique_candidate_count = clique_assignments(
                initial_assignment, compatibility, candidate_observations,
                candidate_templates, prior, config.clique_seed_budget, config.verification_min_inliers,
            )
            clique_search_time_ms = (perf_counter() - search_started) * 1000.0
            clique_hypotheses_retained = len(assignment_hypotheses) - 1
        else:  # validate() permits only the two clique strategies
            search_started = perf_counter()
            assignment_hypotheses, clique_stats = maximal_clique_assignments(
                initial_assignment, compatibility, candidate_observations,
                candidate_templates, minimum=config.verification_min_inliers,
                selection=config.maximal_clique_selection,
            )
            clique_search_time_ms = (perf_counter() - search_started) * 1000.0
            maximal_cliques_enumerated = clique_stats['enumerated']
            clique_candidate_count = clique_stats['eligible']
            node_guided_clique_count = clique_stats['node_guided']
            clique_hypotheses_retained = clique_stats['retained']
        allowed = np.zeros((m, n), dtype=bool)
        allowed[candidate_observations, candidate_templates] = True
        best: tuple[
            tuple[int, float, float], np.ndarray, np.ndarray, np.ndarray, str,
        ] | None = None

        for hypothesis in assignment_hypotheses:
            candidate_rotation = _estimate_rotation(
                hypothesis, observations, template,
                config.verification_min_inliers,
            )
            if candidate_rotation is None:
                continue
            score, verified_assignment, verified_residual = _verify_rotation(
                candidate_rotation, observations, template, observation_colors,
                confidences, template_colors, allowed,
                config.verification_inlier_threshold_deg, config.use_color_prior,
            )
            hypotheses_evaluated += 1
            if best is None or score > best[0]:
                best = (
                    score, verified_assignment, verified_residual,
                    candidate_rotation, "assignment_hypothesis",
                )

        if best is not None and best[0][0] >= config.verification_min_inliers:
            _, assignment, residual, rotation, selected_hypothesis_type = best
            refined = _estimate_rotation(
                assignment, observations, template,
                config.verification_min_inliers,
            )
            if refined is not None:
                rotation = refined
                _, assignment, residual = _verify_rotation(
                    rotation, observations, template, observation_colors,
                    confidences, template_colors, allowed,
                    config.verification_inlier_threshold_deg, config.use_color_prior,
                )
        else:
            selected_hypothesis_type = "one_step_fallback"
        refinement_time_ms = (perf_counter() - refinement_started) * 1000.0

    transport = np.zeros((m, n), dtype=np.float64)
    matched = np.flatnonzero(assignment >= 0)
    if matched.size:
        transport[matched, assignment[matched]] = 1.0
    if rotation is None:
        rotation = np.eye(3)
    if not refinement_triggered:
        rotated = template @ rotation.T
        angular = np.degrees(np.arccos(np.clip(observations @ rotated.T, -1.0, 1.0)))
        residual[matched] = angular[matched, assignment[matched]]
    matched_scores = np.zeros(m, dtype=np.float64)
    for observation in matched:
        matched_scores[observation] = score_maps[observation].get(
            int(assignment[observation]), 0.0,
        )
    original_candidate_count = m * n
    retained_candidate_count = len(candidate_observations)
    candidate_counts = np.bincount(candidate_observations, minlength=m)
    candidate_pairs = np.column_stack((candidate_observations, candidate_templates))
    digest = hashlib.sha256()
    digest.update(np.asarray((m, n), dtype="<i8").tobytes())
    digest.update(np.asarray(candidate_pairs, dtype="<i8").tobytes())
    return ASSGAResult(
        assignment=assignment,
        transport=transport,
        rotation_matrix=rotation,
        angular_residual_deg=residual,
        node_affinity=node_affinity,
        matched_scores=matched_scores,
        matching_time_ms=(perf_counter() - started) * 1000.0,
        one_step_time_ms=one_step_time_ms,
        refinement_time_ms=refinement_time_ms,
        ambiguous=ambiguous,
        refinement_triggered=refinement_triggered,
        selected_hypothesis_type=selected_hypothesis_type,
        ambiguity_reasons=tuple(reasons),
        mean_assignment_margin=mean_margin,
        minimum_assignment_margin=minimum_margin,
        graph_consistency_score=graph_consistency,
        assignment_hypotheses_evaluated=hypotheses_evaluated,
        original_candidate_count=original_candidate_count,
        retained_candidate_count=retained_candidate_count,
        graph_edge_count=graph_edge_count,
        pruning_ratio=1.0 - retained_candidate_count / original_candidate_count,
        hungarian_matrix_shape=score_matrix.shape,
        candidate_counts_per_observation=tuple(int(value) for value in candidate_counts),
        candidate_set_sha256=digest.hexdigest(),
        uses_color_candidate_reduction=config.use_color_candidate_reduction and config.use_color_prior,
        hypothesis_strategy=config.hypothesis_strategy,
        clique_seed_count=clique_seed_count,
        clique_candidate_count=clique_candidate_count,
        clique_search_time_ms=clique_search_time_ms,
        maximal_clique_selection=config.maximal_clique_selection if config.hypothesis_strategy == "maximal_clique" else None,
        maximal_cliques_enumerated=maximal_cliques_enumerated,
        node_guided_clique_count=node_guided_clique_count,
        clique_hypotheses_retained=clique_hypotheses_retained,
    )


__all__ = [
    "ASSGAConfig",
    "ASSGAResult",
    "assga",
]
