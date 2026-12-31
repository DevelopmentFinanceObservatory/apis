"""Refusal codes owned by the frame refresh door. It reuses `codes_core`'s `spec_not_found`
and `codes_snapshot`'s `snapshot_not_found`."""

from __future__ import annotations

REFRESH_DOOR_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "frame_not_refreshable": (
        "Frame Not Refreshable",
        "The named frame is a derived frame. Only a dataset frame has a current rendering "
        "to refresh to.",
    ),
    "rendering_not_recorded": (
        "Rendering Not Recorded",
        "The stored records do not say which rendering the named frame is. It is a groupby "
        "collapse and no file linked under its version records the groupby, or its version "
        "links both a groupby sum and a plain file and the two renderings of the current "
        "data differ. It is also refused when its version is recorded under several "
        "renderings, raw or derived, and the current data renders them as different frames, "
        "and when a rebuilt dataset cannot render one of them or renders them as one frame "
        "other than the one it served.",
    ),
}
