"""Configuration shared by the Color-State Dot Detector video-inference CLIs.

This module intentionally contains no training, annotation, template-authoring,
or camera-calibration settings.  Those programs own their defaults through
their respective command-line interfaces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any

from utils.pattern_contract import (
    PATTERN_COLOR_COUNT,
    PATTERN_POINT_COUNT,
    PATTERN_TEMPLATE_PATH,
)
@dataclass
class VideoRunConfig:
    """Offline-group input/output and runtime settings for ``infer_video.py``."""

    group_dir: str = "data/datasets/1.5ms/group"
    # Keep real-rally qualitative outputs separate from fixed-motor benchmark
    # outputs while retaining one top-level Matching experiment namespace.
    output_dir: str = "outputs/Matching/Real Rally"
    device: str = "cuda:0"
    frame_diagnostics: bool = False
    write_pose_video: bool = True


@dataclass
class InferencePathConfig:
    """Inference assets; paths are relative to the project root by default."""

    pattern_dot_center_checkpoint: str = "models/segmentation/checkpoints/best.pt"
    camera: str = "data/calibration/zed2i/camera_hd720.yaml"
    template: str = PATTERN_TEMPLATE_PATH


@dataclass
class CameraConfig:
    """Full-image preprocessing behaviour used by a video source."""

    use_undistortion: bool = True


@dataclass
class StandardizedROIConfig:
    """Geometry of the normalized ball ROI consumed by the center detector."""

    standardized_roi_size: int = 60
    standardized_roi_padding: float = 1.20


@dataclass
class CenterDetectorConfig:
    """Color-State Dot Detector decoding and batching parameters."""

    score_threshold: float = 0.50
    num_colors: int = PATTERN_COLOR_COUNT
    max_instances: int = 12
    batch_size: int = 64


@dataclass
class MatcherSelectionConfig:
    """Matcher selected by both fixed-motor and real-rally inference."""

    method: str = "assga"

    def validate(self) -> None:
        if self.method not in {
            "assga", "ga", "spindoe", "wahba_ransac", "color_ransac",
        }:
            raise ValueError(
                "matcher.method must be 'assga', 'ga', 'spindoe', 'wahba_ransac', or 'color_ransac'"
            )


@dataclass
class TemplateConfig:
    num_points: int = PATTERN_POINT_COUNT
    num_colors: int = PATTERN_COLOR_COUNT
    k_observation: int = 2
    k_template: int = 4


@dataclass
class ASSGARuntimeConfig:
    """ASSGA sparse matching and clique candidate controls."""

    lambda_edge: float = 1.0
    sigma_distance: float = 0.15
    distance_consistency_threshold: float = 0.30
    outlier_score: float = 0.40
    ambiguity_margin: float = 0.18
    minimum_assignment_margin: float = -0.40
    graph_consistency_threshold: float = 0.82
    verification_inlier_threshold_deg: float = 12.0
    verification_min_inliers: int = 3
    use_color_prior: bool = True
    use_color_candidate_reduction: bool = True
    use_graph_propagation: bool = True
    refinement_policy: str = "adaptive"
    hypothesis_strategy: str = "maximal_clique"
    clique_seed_budget: int = 64
    maximal_clique_selection: str = "node_guided"

    def validate(self) -> None:
        if self.lambda_edge < 0 or self.sigma_distance <= 0 or self.distance_consistency_threshold <= 0:
            raise ValueError("ASSGA sparse-graph scales are invalid")
        if not 0 <= self.graph_consistency_threshold <= 1:
            raise ValueError("ASSGA ambiguity controls are invalid")
        if self.verification_min_inliers < 3:
            raise ValueError("ASSGA verification controls are invalid")
        if not 0 < self.verification_inlier_threshold_deg < 180:
            raise ValueError("ASSGA verification threshold is invalid")
        if not all(isinstance(value, bool) for value in (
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
        if not isinstance(self.clique_seed_budget, int) or isinstance(self.clique_seed_budget, bool) or self.clique_seed_budget < 1:
            raise ValueError("clique_seed_budget must be a positive integer")


@dataclass
class GraduatedAssignmentRuntimeConfig:
    """Archived GA Softassign/Sinkhorn controls."""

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
        if not math.isfinite(self.outlier_score):
            raise ValueError("outlier_score must be finite")


@dataclass
class WahbaRansacRuntimeConfig:
    """Shared geometric parameters for RANSAC and Color-RANSAC."""

    iterations: int = 2000
    threshold_deg: float = 12.0
    min_inliers: int = 3  # Legacy config field; final acceptance uses PoseConfig.
    confidence: float = 0.99
    random_seed: int = 42

    def validate(self) -> None:
        if self.iterations < 1:
            raise ValueError("RANSAC iterations must be positive")
        if not math.isfinite(self.threshold_deg) or not 0.0 < self.threshold_deg < 180.0:
            raise ValueError("RANSAC threshold must lie in (0,180) degrees")
        if self.min_inliers < 3:
            raise ValueError("RANSAC min_inliers must be at least 3")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("RANSAC confidence must lie in (0,1)")


@dataclass
class SpinDOEHashingRuntimeConfig:
    """Defaults copied from SpinDOE ``BayGeoHasher`` and ``DOE``."""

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
        if self.projection_likelihood_scale <= 0.0 or self.min_feature_distance <= 0.0:
            raise ValueError("SpinDOE likelihood scale and feature distance must be positive")
        if self.kappa < 0.0 or self.beta != 0.0:
            raise ValueError("SpinDOE requires kappa>=0 and the original beta=0 setting")
        if self.verification_rmse_threshold <= 0.0 or self.roi_size <= 0.0:
            raise ValueError("SpinDOE RMSE threshold and ROI size must be positive")


@dataclass
@dataclass
class PoseConfig:
    min_observations: int = 3
    min_transport_mass: float = 0.02
    min_effective_matches: float = 3.0
    effective_match_tolerance: float = 1e-3
    # Legacy field for archived configuration compatibility; no longer gates poses.
    min_information_eigenvalue: float = 1e-4
    max_weighted_residual: float = 0.7
    hard_min_row_mass: float = 1e-4
    hard_max_entropy: float = 3.0
    hard_min_ratio: float = 1.0


@dataclass
class AngularVelocityConfig:
    ransac_sample_size: int = 4
    ransac_iterations: int = 50
    plane_residual_threshold: float = 0.05
    min_inliers: int = 4
    min_phase_r_squared: float = 0.85
    phase_ransac_iterations: int = 50
    phase_residual_threshold_rad: float = 0.35
    fixed_hikrobot_ball_center_xy: tuple[float, float] | None = (699.00, 619.80)
    fixed_hikrobot_ball_radius_px: float | None = 76.28
    lock_sequence_ball_geometry: bool = True
    lock_sequence_min_roi_confidence: float = 0.8


@dataclass
class AppConfig:
    """The common runtime contract of the two Color Center inference CLIs."""

    run: VideoRunConfig = field(default_factory=VideoRunConfig)
    paths: InferencePathConfig = field(default_factory=InferencePathConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    ball_roi: StandardizedROIConfig = field(default_factory=StandardizedROIConfig)
    center_detector: CenterDetectorConfig = field(default_factory=CenterDetectorConfig)
    matcher: MatcherSelectionConfig = field(default_factory=MatcherSelectionConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    assga: ASSGARuntimeConfig = field(
        default_factory=ASSGARuntimeConfig
    )
    ga: GraduatedAssignmentRuntimeConfig = field(default_factory=GraduatedAssignmentRuntimeConfig)
    wahba_ransac: WahbaRansacRuntimeConfig = field(default_factory=WahbaRansacRuntimeConfig)
    spindoe_hashing: SpinDOEHashingRuntimeConfig = field(default_factory=SpinDOEHashingRuntimeConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    angular_velocity: AngularVelocityConfig = field(default_factory=AngularVelocityConfig)
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_app_config(path: str | Path | None = None) -> AppConfig:
    """Load a strict partial YAML overlay on top of video-inference defaults."""
    config = AppConfig()
    if path is None:
        return config

    import yaml

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top-level YAML configuration must be a mapping")
    for section_name, values in raw.items():
        if not hasattr(config, section_name):
            raise ValueError(f"Unknown configuration section: {section_name}")
        section = getattr(config, section_name)
        if isinstance(section, (str, int, float, bool)):
            if isinstance(values, dict):
                raise ValueError(f"Configuration value {section_name} must not be a mapping")
            setattr(config, section_name, values)
            continue
        if not isinstance(values, dict):
            raise ValueError(f"Configuration section {section_name} must be a mapping")
        for key, value in values.items():
            if not hasattr(section, key):
                raise ValueError(f"Unknown configuration key: {section_name}.{key}")
            current = getattr(section, key)
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(section, key, value)
    return config
