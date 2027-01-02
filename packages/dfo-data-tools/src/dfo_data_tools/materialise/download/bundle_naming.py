"""Names, slugs and headings for download bundles. Slugs are ASCII, lowercase and hyphenated."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from datetime import date

SLUG_MAX_LENGTH = 40
RESERVED_MEMBER_SLUGS = frozenset({"codes"})
"""The codes table takes these names, so no data file may."""

EN_DASH = "\u2013"
_FALLBACK_SLUG = "dataset"
_CARD_FALLBACK_SLUG = "card"
_PARENTHETICAL = re.compile(r"\s*\([^()]*\)")
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
_VERSION_PREFIX = "cv_"
_VERSION_TAG_LENGTH = 6


def slugify(text: str, *, max_length: int = SLUG_MAX_LENGTH) -> str:
    """Returns an empty string when `text` has no ASCII letter or digit."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _NON_ALPHANUMERIC.sub("-", ascii_text.lower()).strip("-")
    if len(slug) <= max_length:
        return slug
    cut = slug[: max_length + 1]
    boundary = cut.rfind("-")
    return (cut[:boundary] if boundary > 0 else slug[:max_length]).strip("-")


def sources_slug(source_names: Sequence[str]) -> str:
    """The slug naming a bundle by its sources, parentheticals dropped.

    Returns `dataset` when no name yields a slug.
    """
    names = [slug for name in dict.fromkeys(source_names) if (slug := _name_slug(name))]
    if not names:
        return _FALLBACK_SLUG
    first = names[0]
    if len(names) == 1:
        return slugify(first)
    if len(names) > 2:
        suffix = f"-and-{len(names) - 1}-more"
        return slugify(first, max_length=SLUG_MAX_LENGTH - len(suffix)) + suffix
    second = names[1]
    budget = SLUG_MAX_LENGTH - len("-and-")
    cut_first = slugify(first, max_length=max(budget - len(second), budget // 2))
    second = slugify(second, max_length=budget - len(cut_first))
    first = slugify(first, max_length=budget - len(second))
    return f"{first}-and-{second}"


def card_slug(title: str) -> str:
    return slugify(title) or _CARD_FALLBACK_SLUG


def _name_slug(name: str) -> str:
    return slugify(_PARENTHETICAL.sub("", name), max_length=len(name))


def heading(*, source_names: Sequence[str], start_year: int | None, end_year: int | None) -> str:
    """Years appear only when both ends are given. Source names keep their parentheticals."""
    names = list(dict.fromkeys(source_names))
    if not names:
        raise ValueError("a bundle heading needs at least one source name")
    if len(names) == 1:
        title = names[0]
    elif len(names) == 2:
        title = f"{names[0]} and {names[1]}"
    else:
        title = f"{names[0]} and {len(names) - 1} more sources"
    if start_year is None or end_year is None:
        return title
    return f"{title}, {years_text(start_year, end_year)}"


def years_text(start: int, end: int) -> str:
    """A year window as text: `2020` for one year, `1973\u20132024` for several."""
    return str(start) if start == end else f"{start}{EN_DASH}{end}"


def version_tag(content_version: str) -> str:
    return content_version.removeprefix(_VERSION_PREFIX)[:_VERSION_TAG_LENGTH]


def revision_tag(revision: int) -> str:
    return f"r{revision}"


def zip_file_name(
    *, slug: str, prepared: date, format: str, tag: str, shape: str | None = None
) -> str:
    """A `shape` names a reshaped rendering, so two renderings of one version have two names."""
    return f"dfo_{slug}_{prepared.isoformat()}_{format}{_part(shape)}_{tag}.zip"


def bare_file_name(
    *,
    slug: str,
    prepared: date,
    tag: str,
    extension: str,
    kind: str | None = None,
    shape: str | None = None,
) -> str:
    """A `kind` names a file that is not the data itself, and a `shape` a reshaped rendering."""
    return f"dfo_{slug}_{prepared.isoformat()}{_part(kind)}{_part(shape)}_{tag}.{extension}"


def _part(token: str | None) -> str:
    return f"_{token}" if token is not None else ""
