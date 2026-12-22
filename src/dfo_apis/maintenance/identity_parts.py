"""The part file of an identity snapshot: the version 1 references one service's stores hold.

`scripts/identity_pilot.py` rehearses the move to identity version 2 on one snapshot of every
stored reference. The references live in three services' stores, so each service writes one part
file beside its own database, and `scripts/identity_assemble.py` joins the parts offline. This
module is the format's one definition. The `ai` and website collectors write the same lines
without importing it.

A part is UTF-8 JSON Lines. `EXAMPLE` is a whole part of the website's store.

The first line is the header (`Header`):

- `store`: the service, a key of `SOURCES`.
- `release`: the graph release the rehearsal names, which is the `release` of the cutover
  taxonomy packaged with apis (`stores/specs/taxonomy/cutover.json.gz`). The operator passes it
  to a collector that does not have that file.

Each reference is one line (`ReferenceLine`), with absent members left out:

- `key`: 32 random hex digits (`secrets.token_hex(16)`), so nothing joins it to a row. A key
  derived from a row, an account, a conversation or a share is not allowed.
- `source`: one of the service's names in `SOURCES`.
- `spec_id`: a `spec_` or `ops_` id in the grammar of `VERSION_ID_PATTERN`.
- `content_version`: the version named beside it, in the grammar of `CONTENT_VERSION_PATTERN`.
  The assembler looks the pair up among the `rendering_name` references for its options and
  then drops it.
- `definition`: the identity document, when the row holds one.
- `options`: the rendering options, when the row holds them, with only the members of
  `OPTION_NAMES`.

A line `{"identity_v2":"spec_..."}` (`IdentityV2Line`) names an id registered at identity
version 2. The apis part alone has them. The assembler leaves out every reference to one.

The last line is the trailer (`Trailer`), so a part cut short has none and is refused:

- `counts`: the references of every source of the store, each counted by a query of its own that
  does not share the extraction's query. A source with no row has 0.
- `other_ids`: how many of those rows name something that is neither a `spec_` nor an `ops_` id,
  such as a quarantined collection. The collector writes no line and no value for them.
- `absent`: each source whose table is gone, with the evidence. Its count is 0.
- `identity_v2`: the number of `identity_v2` lines.
- `text_ids`: for each JSON column, how many distinct ids its text holds (`found`) and those no
  line of the part names (`unextracted`), such as an id under a key the extraction does not read.
- `read_at`: when the reads of each store began and ended. A database is read in one read-only
  repeatable-read transaction. No transaction covers a bucket, so its objects are read after the
  databases and its interval says how far from them.

A part has no conversation text, title, account id, email, address, session, token or key hash.
Every model forbids members it does not name, so a part that has one is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from dfo_data_tools.description.records.stored import CONTENT_VERSION_PATTERN, VERSION_ID_PATTERN

PART_VERSION = 1

SOURCES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "apis": (
            "spec_registry",
            "spec_definition",
            "definition_row",
            "version_records",
            "rendering_name",
            "spec_alias",
            "frame_recipe",
            "collection_member",
            "collection_registry",
            "identity_quarantine",
            "frame_spec_id",
            "component_revision",
            "presentation_share.payload",
            "mint_records",
            "anchors",
        ),
        "ai": (
            "conversation_card_lineage",
            "turn_specs",
            "turn_frame_lineage",
            "turn_cursors.state",
        ),
        "website": ("share_ref", "conversation.data", "share.data"),
    }
)
"""Every place a version 1 reference is stored, by the service whose collector reads it. A
snapshot needs a count of each (`REQUIRED_SOURCES`)."""

REQUIRED_SOURCES = frozenset(source for sources in SOURCES.values() for source in sources)

OPTION_NAMES = ("columns", "groupby", "party_totals", "without_party_totals")
"""The rendering options a reference keeps: those that change what a frame's rows or columns are.
A file's format and layout do not, so a reference made with them alone has no options."""

EXAMPLE = """\
{"part_version":1,"store":"website","release":"rel-1","started_at":"2026-01-05T09:00:00Z"}
{"key":"5f0c5f0c5f0c5f0c5f0c5f0c5f0c5f0c","source":"share_ref",\
"spec_id":"spec_11111111111111111111111111111111",\
"content_version":"cv_22222222222222222222222222222222",\
"definition":{"identity_version":"spec1"}}
{"key":"91ab91ab91ab91ab91ab91ab91ab91ab","source":"conversation.data",\
"spec_id":"spec_33333333333333333333333333333333"}
{"key":"c27ec27ec27ec27ec27ec27ec27ec27e","source":"share.data",\
"spec_id":"ops_4444444444","content_version":"ocv_5555555555",\
"options":{"groupby":{"by":["time_period"]}}}
{"counts":{"share_ref":1,"conversation.data":2,"share.data":1},\
"other_ids":{"conversation.data":1},"absent":{},"identity_v2":0,\
"text_ids":{"conversation.data":{"found":2,\
"unextracted":["spec_66666666666666666666666666666666"]},\
"share.data":{"found":1,"unextracted":[]}},\
"read_at":{"website":["2026-01-05T09:00:00Z","2026-01-05T09:00:04Z"]}}
"""
"""A part of the website's store: three references, one row of `conversation.data` whose id is
no `spec_` or `ops_` id, and one id its text holds under a key the extraction does not read. The
collectors of `ai` and the website write this form."""

type SpecId = Annotated[str, Field(pattern=VERSION_ID_PATTERN)]


class _Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Header(_Line):
    """The first line of a part."""

    part_version: Literal[1] = PART_VERSION
    store: Literal["apis", "ai", "website"]
    release: str = Field(min_length=1, pattern=r"\S")
    started_at: AwareDatetime


class ReferenceLine(_Line):
    """One stored reference."""

    key: str = Field(pattern=r"^[0-9a-f]{32}$")
    source: str
    spec_id: SpecId
    content_version: str | None = Field(default=None, pattern=CONTENT_VERSION_PATTERN)
    definition: dict[str, Any] | None = None
    options: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _known_options(self) -> Self:
        if unknown := (self.options or {}).keys() - set(OPTION_NAMES):
            raise ValueError(f"options outside {OPTION_NAMES}: {len(unknown)}")
        return self


class IdentityV2Line(_Line):
    """An id registered at identity version 2."""

    identity_v2: SpecId


class TextIds(_Line):
    """The ids found in one JSON column's text, and those no line names."""

    found: int = Field(ge=0)
    unextracted: tuple[SpecId, ...] = ()


class Trailer(_Line):
    """The last line of a part."""

    counts: dict[str, Annotated[int, Field(ge=0)]]
    other_ids: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    absent: dict[str, Annotated[str, Field(min_length=1)]] = Field(default_factory=dict)
    identity_v2: int = Field(default=0, ge=0)
    text_ids: dict[str, TextIds] = Field(default_factory=dict)
    read_at: dict[str, tuple[AwareDatetime, AwareDatetime]]


@dataclass(frozen=True)
class Part:
    """A part file, read."""

    header: Header
    references: tuple[ReferenceLine, ...]
    identity_v2: frozenset[str]
    trailer: Trailer


class PartRefused(Exception):
    """A part, or the parts together, cannot make a snapshot."""


def options_of(rendering: Mapping[str, object] | None) -> dict[str, Any] | None:
    """The members of `rendering` a reference keeps (`OPTION_NAMES`), or `None` when it sets
    none. An unset member is null, and `without_party_totals` is also unset when false."""
    kept = {
        name: value
        for name in OPTION_NAMES
        if (value := (rendering or {}).get(name)) is not None
        and not (name == "without_party_totals" and value is False)
    }
    return kept or None


def encode(line: BaseModel) -> str:
    """`line` as the JSON line a part holds, unset members left out."""
    return line.model_dump_json(exclude_none=True) + "\n"


def read_part(lines: Iterable[str], *, name: str) -> Part:
    """The part `lines` hold, checked against its own trailer. `name` names it in a refusal.

    Raises:
        PartRefused: A line does not fit the format, the trailer is missing, the counts are not
            of exactly the store's sources, or a count differs from the lines written.
    """
    header: Header | None = None
    trailer: Trailer | None = None
    references: list[ReferenceLine] = []
    identity_v2: list[str] = []
    for number, text in enumerate(lines, start=1):
        try:
            value = json.loads(text)
            if trailer is not None:
                raise ValueError("a line follows the trailer")
            if header is None:
                header = Header.model_validate(value)
            elif "counts" in value:
                trailer = Trailer.model_validate(value)
            elif "identity_v2" in value:
                identity_v2.append(IdentityV2Line.model_validate(value).identity_v2)
            else:
                references.append(ReferenceLine.model_validate(value))
        except (ValidationError, ValueError, TypeError) as exc:
            # A validation error quotes its input, which a refused part must not print.
            detail = (
                "; ".join(
                    f"{'.'.join(map(str, error['loc']))}: {error['type']}"
                    for error in exc.errors(include_input=False)
                )
                if isinstance(exc, ValidationError)
                else type(exc).__name__
            )
            raise PartRefused(f"{name} line {number}: {detail}") from None
    if header is None or trailer is None:
        raise PartRefused(f"{name} has no trailer, so it was cut short")
    part = Part(header, tuple(references), frozenset(identity_v2), trailer)
    _check_counts(part, name=name)
    return part


def _check_counts(part: Part, *, name: str) -> None:
    trailer = part.trailer
    sources = set(SOURCES[part.header.store])
    if missing := sources - trailer.counts.keys():
        raise PartRefused(f"{name} has no count of {sorted(missing)}")
    if foreign := (trailer.counts.keys() | trailer.other_ids.keys()) - sources:
        raise PartRefused(f"{name} counts sources of another store: {sorted(foreign)}")
    if nonzero := [source for source in trailer.absent if trailer.counts.get(source) != 0]:
        raise PartRefused(f"{name} counts rows of sources it states are gone: {sorted(nonzero)}")
    written = dict.fromkeys(sources, 0)
    for reference in part.references:
        if reference.source not in written:
            raise PartRefused(f"{name} has a reference of a source its store does not own")
        written[reference.source] += 1
    differing = {
        source: {"lines": lines, "other_ids": other, "counted": trailer.counts[source]}
        for source, lines in sorted(written.items())
        if lines + (other := trailer.other_ids.get(source, 0)) != trailer.counts[source]
    }
    if differing:
        raise PartRefused(f"{name} differs from its counts: {differing}")
    if len(part.identity_v2) != trailer.identity_v2:
        raise PartRefused(
            f"{name} lists {len(part.identity_v2)} identity version 2 ids and counts "
            f"{trailer.identity_v2}"
        )


__all__ = [
    "EXAMPLE",
    "OPTION_NAMES",
    "PART_VERSION",
    "REQUIRED_SOURCES",
    "SOURCES",
    "Header",
    "IdentityV2Line",
    "Part",
    "PartRefused",
    "ReferenceLine",
    "TextIds",
    "Trailer",
    "encode",
    "options_of",
    "read_part",
]
