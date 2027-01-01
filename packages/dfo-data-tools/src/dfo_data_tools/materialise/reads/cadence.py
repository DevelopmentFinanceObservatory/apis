"""Convert `sourceReleaseFrequency` ISO 8601 durations to display labels."""

from __future__ import annotations

_LABELS: dict[str, str] = {
    "P1D": "Daily",
    "P1W": "Weekly",
    "P1M": "Monthly",
    "P3M": "Quarterly",
    "P6M": "Semiannual",
    "P1Y": "Annual",
    "P2Y": "Biennial",
    "P5Y": "Quinquennial",
}


def known_cadence_label(token: str | None) -> str | None:
    if token is None:
        return None
    return _LABELS.get(token)


def cadence_label(token: str | None) -> str | None:
    """An unknown token passes through unchanged."""
    return known_cadence_label(token) or token
