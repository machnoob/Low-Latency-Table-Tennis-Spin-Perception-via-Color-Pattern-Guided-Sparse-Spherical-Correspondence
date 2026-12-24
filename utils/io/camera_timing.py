"""Shared contract for acquisition times supplied by the camera hardware."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from typing import Any, Iterable, Mapping


CAMERA_TIME_SOURCE = "camera_device_timestamp"


def require_camera_time(metadata: Mapping[str, Any], context: object) -> None:
    if metadata.get("time_source") != CAMERA_TIME_SOURCE:
        raise ValueError(
            f"{context}: missing camera hardware timestamps (time_source must be "
            f"{CAMERA_TIME_SOURCE!r}). Legacy host times/frame numbers cannot recover "
            "acquisition times; recapture or import the original camera timestamps."
        )


def camera_seconds(ticks: int, frequency_hz: int) -> str:
    """Convert hardware ticks to decimal seconds without a float round trip."""
    if ticks < 0 or frequency_hz <= 0:
        raise ValueError("Camera ticks must be non-negative and frequency must be positive")
    with localcontext() as context:
        context.prec = 40
        return format(Decimal(ticks) / Decimal(frequency_hz), ".9f")


def camera_elapsed_seconds(values: Iterable[Any], context: object) -> tuple[float, ...]:
    """Subtract the device-clock origin before converting intervals to float."""
    try:
        times = tuple(Decimal(str(value)) for value in values)
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"{context}: invalid camera timestamps") from error
    if not times or any(not value.is_finite() or value < 0 for value in times):
        raise ValueError(f"{context}: camera timestamps must be finite and non-negative")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{context}: camera timestamps must be strictly increasing")
    return tuple(float(value - times[0]) for value in times)
