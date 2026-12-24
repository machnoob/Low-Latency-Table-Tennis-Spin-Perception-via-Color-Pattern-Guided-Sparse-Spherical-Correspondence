"""Canonical, shared contract for the fixed 20-point SpinDOE pattern."""

from __future__ import annotations


# Template and network class IDs are zero based.  Manual annotation labels are
# the corresponding one-based values (1..4).
PATTERN_POINT_COUNT = 20
PATTERN_COLOR_NAMES = ("black", "pink", "yellow", "green")
PATTERN_COLOR_COUNT = len(PATTERN_COLOR_NAMES)
PATTERN_TEMPLATE_PATH = "data/templates/spindoe_20_color.npz"

