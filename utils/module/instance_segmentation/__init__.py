"""Color-State Dot Detector (CSDD) implementation and checkpoint loader."""

from .center_detector import (
    PatternDotInferenceOutput,
    QueryCenterOutput,
    QueryPatternDotCenterDetector,
    load_query_pattern_dot_checkpoint,
)

__all__ = [
    "PatternDotInferenceOutput",
    "QueryCenterOutput",
    "QueryPatternDotCenterDetector",
    "load_query_pattern_dot_checkpoint",
]
