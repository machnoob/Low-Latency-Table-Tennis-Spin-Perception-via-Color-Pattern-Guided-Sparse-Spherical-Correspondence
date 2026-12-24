"""Matching algorithms exposed by the unified inference interface."""

from .assga import ASSGAConfig, ASSGAResult, assga
from .graduated_assignment import GraduatedAssignmentConfig, GraduatedAssignmentResult, graduated_assignment
from .spindoe_hashing import (
    SpinDOEHashingConfig, SpinDOEHashingResult, adapt_centers_to_spindoe_roi,
    spindoe_centers_to_sphere, spindoe_geometric_hashing, spindoe_match_centers,
)
from .wahba_ransac import WahbaRansacConfig, WahbaRansacResult, wahba_ransac

__all__ = [
    "ASSGAConfig", "ASSGAResult", "assga",
    "GraduatedAssignmentConfig", "GraduatedAssignmentResult", "graduated_assignment",
    "SpinDOEHashingConfig", "SpinDOEHashingResult", "adapt_centers_to_spindoe_roi",
    "spindoe_centers_to_sphere", "spindoe_geometric_hashing", "spindoe_match_centers",
    "WahbaRansacConfig", "WahbaRansacResult", "wahba_ransac",
]
