"""Refusal codes of a read of a stored recipe."""

from __future__ import annotations

PUBLISH_DOOR_CODE_CATALOGUE: dict[str, tuple[str, str]] = {
    "recipe_not_found": (
        "Recipe Not Found",
        "The named frame holds no recipe, or no frame is stored under the named replay key.",
    ),
}
