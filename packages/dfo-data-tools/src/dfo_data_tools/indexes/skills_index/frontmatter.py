"""Reads a skill's YAML front matter from its `SKILL.md`.

The text is untrusted. Anchors, aliases and deep nesting are refused before any value is built, and
any parse failure costs only that skill. The base loader keeps every scalar a string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import yaml
from pydantic import TypeAdapter

from dfo_data_tools.indexes.skills_index.types import FrontMatterValue

# The closing line's newline belongs to the match, so `end()` is where the verbatim block stops.
_FRONT_MATTER_BLOCK = re.compile(
    r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)", re.DOTALL | re.MULTILINE
)


# Far above real front matter, and far below the depth that exhausts PyYAML's recursive composer.
MAX_NESTING_DEPTH = 32

# Repeats at build the check the list door's JSON response makes.
_WIRE_FRONT_MATTER: TypeAdapter[dict[str, FrontMatterValue]] = TypeAdapter(
    dict[str, FrontMatterValue]
)


class FrontMatterInvalid(ValueError):
    """The text has no usable front matter."""


@dataclass(frozen=True, slots=True)
class ParsedFrontMatter:
    """`text[:end]` is the front matter block verbatim."""

    name: str
    description: str
    mapping: dict[str, FrontMatterValue]
    end: int


def _refuse_unbounded_events(source: str) -> None:
    """Reads parser events, which build no values."""
    depth = 0
    for event in yaml.parse(source, Loader=yaml.BaseLoader):
        # An alias event names its target in `anchor`.
        if isinstance(event, yaml.NodeEvent) and event.anchor is not None:
            raise FrontMatterInvalid("front matter uses a YAML anchor or alias")
        if isinstance(event, yaml.CollectionStartEvent):
            depth += 1
            if depth > MAX_NESTING_DEPTH:
                raise FrontMatterInvalid(
                    f"front matter nests deeper than {MAX_NESTING_DEPTH} collections"
                )
        elif isinstance(event, yaml.CollectionEndEvent):
            depth -= 1


def read_front_matter(text: str, *, skill_id: str) -> ParsedFrontMatter:
    """The front matter at the head of `text`.

    Raises:
        FrontMatterInvalid: the block is missing, unsafe, malformed or disagrees with `skill_id`.
    """
    if (block := _FRONT_MATTER_BLOCK.match(text)) is None:
        raise FrontMatterInvalid("does not open with a '---' delimited front matter block")
    source = block.group(1)
    try:
        _refuse_unbounded_events(source)
        parsed = yaml.load(source, Loader=yaml.BaseLoader)
    except FrontMatterInvalid:
        raise
    except Exception as exc:
        # Untrusted author text: any parser failure, `RecursionError` included, is this skill's
        # fault alone.
        raise FrontMatterInvalid(f"front matter does not parse as YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise FrontMatterInvalid("front matter is not a mapping")
    name, description = parsed.get("name"), parsed.get("description")
    if not isinstance(name, str):
        raise FrontMatterInvalid("front matter carries no string 'name'")
    if not isinstance(description, str):
        raise FrontMatterInvalid("front matter carries no string 'description'")
    if name != skill_id:
        raise FrontMatterInvalid(
            f"front matter name {name[:80]!r} differs from the skill id {skill_id!r}"
        )
    try:
        _WIRE_FRONT_MATTER.dump_json(_WIRE_FRONT_MATTER.validate_python(parsed))
    except ValueError as exc:
        raise FrontMatterInvalid(
            f"front matter does not serialise as the Skills API wire model: {exc}"
        ) from exc
    return ParsedFrontMatter(name=name, description=description, mapping=parsed, end=block.end())
