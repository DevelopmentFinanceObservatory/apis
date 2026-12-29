"""Refusal codes the exports door owns, and its refusals.

`provenance_unavailable` and `licence_not_redistributable` belong to the door. Its other refusals
reuse codes defined by other doors: `over_ceiling` (`codes_materialise`), and the platform's
`not_found` and `allowance_exhausted`.
"""

from __future__ import annotations

EXPORTS_DOOR_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "provenance_unavailable": (
        "Provenance Unavailable",
        "The sources of this derived frame and their licences cannot be named, so it cannot be "
        "exported.",
    ),
    "licence_not_redistributable": (
        "Licence Not Redistributable",
        "A source of this frame is listed as one whose licence does not allow redistribution, "
        "so the frame cannot be exported and its export link is withdrawn.",
    ),
}
