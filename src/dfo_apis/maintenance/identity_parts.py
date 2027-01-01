"""The format of the part file of an identity snapshot, defined here only: the `ai` and website
collectors write it without importing it. A part cut short lacks its trailer and is refused.

A part has no conversation text, title, account id, email, address, session, token or key hash, and
a line's `key` is random so that nothing joins it to a row. The members inside `definition` are not
checked, so a collector takes one only from an identity document.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from dfo_data_tools.description.records.stored import CONTENT_VERSION_PATTERN, VERSION_ID_PATTERN

PART_VERSION = 1

SOURCES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "apis": (
            "spec_registry",
            "spec_definition",
            "definition_row",
            "version_records",
            "v2_version",
            "rendering_name",
            "spec_alias",
            "frame_recipe",
            "collection_member",
            "collection_registry",
            "identity_quarantine",
            "frame_spec_id",
            "component_revision",
            "presentation_share.payload",
            "v2_component",
            "mint_records",
            "anchors",
        ),
        "ai": (
            "conversation_card_lineage",
            "conversation_components.entry",
            "conversation_turns.record",
            "conversations.turn_state",
            "runs.record",
            "runs.submission",
            "runs.retrievals",
            "run_plans.plan",
            "agent_records.body",
            "turn_specs",
            "turn_frame_lineage",
            "turn_cursors.node_input",
            "turn_cursors.pause_payload",
            "turn_cursors.inputs",
            "turn_cursors.state",
            "turn_cursors.error",
            "plan_rewrite_backup.row",
        ),
        "website": ("share_ref", "conversation.data", "share.data"),
    }
)
CREATED_BY: Mapping[str, str] = MappingProxyType(
    {
        "datasets.analysis_answer": "0041_analysis_answer.sql",
        "datasets.artifact_inventory": "0003_artifact_inventory.sql",
        "datasets.artifact_location": "0003_artifact_inventory.sql",
        "datasets.artifact_reference": "0007_artifact_references.sql",
        "datasets.caller_allowance": "0039_caller_allowance.sql",
        "datasets.collection_member": "0002_spec_registry.sql",
        "datasets.collection_registry": "0002_spec_registry.sql",
        "datasets.component_hold": "1020_v2_component_settlement.sql",
        "datasets.capped_place_list": "1031_capped_place_list.sql",
        "datasets.component_live_subscription": "1021_v2_live_components.sql",
        "datasets.component_settlement": "1020_v2_component_settlement.sql",
        "datasets.copy_claim": "0045_copy_claim.sql",
        "datasets.daily_count": "1018_daily_count.sql",
        "datasets.dataset_block": "1029_v2_dataset_block.sql",
        "datasets.description_record": "0034_description_record.sql",
        "datasets.export": "0044_export.sql",
        "datasets.file_read": "0064_file_read.sql",
        "datasets.frame_recipe": "0023_frame_recipe.sql",
        "datasets.frame_recipe_preimage": "0053_frame_recipe_preimage.sql",
        "datasets.frame_run_warning": "0052_frame_run_warning.sql",
        "datasets.head_source": "1006_v2_head_source.sql",
        "datasets.held_id": "1019_held_id.sql",
        "datasets.hold": "1002_v2_versions.sql",
        "datasets.id_map": "1002_v2_versions.sql",
        "datasets.identity_quarantine": "0002_spec_registry.sql",
        "datasets.materialisation": "0027_materialisation_record.sql",
        "datasets.memo": "1000_memo.sql",
        "datasets.move_facts": "0059_move_facts.sql",
        "datasets.operation": "0011_operation.sql",
        "datasets.ops_proof": "1014_v2_ops_proof.sql",
        "datasets.permanent_bytes": "1020_v2_component_settlement.sql",
        "datasets.pinned_version_map": "1011_v2_pinned_version_map.sql",
        "datasets.rendering_name": "0061_rendering_name.sql",
        "datasets.spec_alias": "0028_spec_alias.sql",
        "datasets.spec_definition": "0002_spec_registry.sql",
        "datasets.spec_registry": "0002_spec_registry.sql",
        "datasets.subject_head": "0009_subject_head.sql",
        "datasets.v2_dataset": "1002_v2_versions.sql",
        "datasets.v2_version": "1002_v2_versions.sql",
        "datasets.version_artifact": "0004_version_records.sql",
        "datasets.version_artifact_head": "0047_version_artifact_head.sql",
        "datasets.version_member": "0004_version_records.sql",
        "datasets.version_record": "0004_version_records.sql",
        "datasets.version_revocation": "0006_version_revocation.sql",
        "datasets.version_source": "1002_v2_versions.sql",
        "datasets.version_stat_vars": "0057_version_root_reads.sql",
        "datasets.version_sum_refusal": "0057_version_root_reads.sql",
        "datasets.version_write": "1017_v2_version_write.sql",
        "datasets.takedown_cause": "1032_v2_takedown_cause.sql",
        "datasets.takedown_search": "1044_v2_takedown_search.sql",
        "datasets.withdrawal": "1002_v2_versions.sql",
        "datasets.withdrawal_ended": "1032_v2_takedown_cause.sql",
        "datasets.withdrawal_purge": "1012_v2_withdrawal_purge.sql",
        "datasets.withheld_rows": "1040_v2_withheld_rows.sql",
        "presentation.component": "0003_component.sql",
        "presentation.component_mapping_cursor": "1004_component_mapping_cursor.sql",
        "presentation.component_revision": "0003_component.sql",
        "presentation.component_subject": "1001_component_write.sql",
        "presentation.component_withdrawal": "1003_component_withdrawal.sql",
        "presentation.component_write": "1001_component_write.sql",
        "presentation.composition": "0002_composition.sql",
        "presentation.composition_revision": "0002_composition.sql",
        "presentation.draft_lease": "0004_draft_lease.sql",
        "presentation.served_frame": "0012_share.sql",
        "presentation.share": "0012_share.sql",
        "presentation.share_revision": "0012_share.sql",
        "presentation.share_slot": "0012_share.sql",
        "presentation.share_slot_check": "0013_share_slot_check.sql",
        "presentation.v2_component": "1000_v2_component.sql",
        "presentation.v2_component_map": "1002_v2_component_map.sql",
        "presentation.v2_component_revision": "1000_v2_component.sql",
        "presentation.v2_component_version": "1000_v2_component.sql",
        "presentation.v2_page_item": "1000_v2_component.sql",
    }
)
DROPPED_BY: Mapping[str, str] = MappingProxyType(
    {
        "datasets.collection_member": "0021_drop_collections.sql",
        "datasets.collection_registry": "0021_drop_collections.sql",
        "datasets.version_member": "0021_drop_collections.sql",
        "presentation.draft_lease": "0009_drop_draft_lease.sql",
    }
)
EXPECTED_TABLES = frozenset(CREATED_BY.keys() - DROPPED_BY.keys())


def uncreated_reason(table: str) -> str:
    return f"{CREATED_BY[table]} creates {table}, and the store has no record of applying it"


CAN_BE_ABSENT: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "definition_row": ("memo", uncreated_reason("datasets.memo")),
        "v2_version": ("v2_version", uncreated_reason("datasets.v2_version")),
        "v2_component": ("v2_component", uncreated_reason("presentation.v2_component")),
        "collection_member": (
            "collection_member",
            "0021_drop_collections.sql drops datasets.collection_member",
        ),
        "collection_registry": (
            "collection_registry",
            "0021_drop_collections.sql drops datasets.collection_registry",
        ),
        "plan_rewrite_backup.row": (
            "plan_rewrite_backup",
            "ai's plan rewrite creates the table and plan_rewrite --drop-backup drops it",
        ),
    }
)
"""A part that states any other source absent is refused."""

REQUIRED_SOURCES = frozenset(source for sources in SOURCES.values() for source in sources)

OPTION_NAMES = ("columns", "groupby", "party_totals", "without_party_totals")
"""The rendering options that change a frame's rows or columns."""

_ID = "spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64}"
_VERSION = "cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64}"
_END = "(?![0-9a-f])"

ID_IN_TEXT = f"({_ID}){_END}"
"""Shared syntax of Python and Postgres. It has no condition on what comes before, so
`source_spec_<hex>` matches.
"""

_BETWEEN = (
    "/versions/|[/@:,|]|%2[Ff]|(?:[?&]|&amp;)(?:v|version|content_version)="
    r'|\\*", ?\\*"content_version\\*": ?\\*"'
)

IN_TEXT = f"(?:{_ID}){_END}(?:(?:{_BETWEEN})(?:{_VERSION}){_END})?|(?:{_VERSION}){_END}"
"""It has no capturing group, since Postgres takes five times as long to fill three."""

_ID_OR_VERSION = re.compile(f"{_ID}|{_VERSION}")


def split_match(match: str) -> tuple[str | None, str | None]:
    found = _ID_OR_VERSION.findall(match)
    if not found[0].startswith(("spec_", "ops_")):
        return None, found[0]
    return found[0], found[1] if len(found) > 1 else None


_IDLESS_TYPES = frozenset(
    {
        "bigint",
        "boolean",
        "date",
        "double precision",
        "integer",
        "interval",
        "numeric",
        "real",
        "smallint",
        "time without time zone",
        "timestamp with time zone",
        "timestamp without time zone",
        "uuid",
    }
)


def cannot_hold_id(type_name: str) -> bool:
    """A type not known here counts as one that can hold an id."""
    return type_name.removesuffix("[]") in _IDLESS_TYPES


UNGRANTED: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "apis": frozenset(
            {
                "datasets.dataset_store_schema_migrations.version",
                "datasets.dataset_store_schema_migrations.content_sha256",
                "presentation.presentation_store_schema_migrations.version",
                "presentation.presentation_store_schema_migrations.content_sha256",
            }
        ),
        "website": frozenset({"public.__drizzle_migrations.hash"}),
    }
)
"""Columns of migration names and checksums that a collector's role can lack a grant on."""

CACHED_COLUMNS = ("datasets.memo.payload", "datasets.memo.datasets")
"""Memo rows expire, so no stored reference depends on them."""

FRAME_OBJECTS = "ai_bucket.frames/"
NOT_READ: Mapping[str, str] = MappingProxyType(
    {
        "ai-definition-store": "ai's bucket of the definitions its searches wrote, one object per "
        "dataset id. A lifecycle rule deletes each after 30 days. An id that only this bucket "
        "holds gets no mapping",
    }
)
COLLECTION_ID_PATTERN = r"^col_[0-9a-zA-Z_]{1,64}$"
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
"collections":{"conversation.data":1},"other_ids":{},"absent":{},"identity_v2":0,"rendered":0,\
"columns":{\
"public.share_ref.spec_id":{"treatment":"read","sources":["share_ref"]},\
"public.conversation.data":{"treatment":"read","sources":["conversation.data"]},\
"public.conversation.title":{"treatment":"unread","reason":"a title typed by a person"},\
"public.conversation.created_at":{"treatment":"type","reason":"timestamp with time zone"},\
"public.share.data":{"treatment":"read","sources":["share.data"]},\
"public.share.write_token_sha256":{"treatment":"unread","reason":"a token's digest"}},\
"text_ids":{\
"public.share_ref.spec_id":{"found":1,"occurrences":1},\
"public.conversation.data":{"found":2,"occurrences":5,\
"unextracted":["spec_66666666666666666666666666666666"]},\
"public.conversation.title":{"found":0,"occurrences":0},\
"public.share.data":{"found":1,"occurrences":1},\
"public.share.write_token_sha256":{"found":0,"occurrences":0}},\
"unextracted_versions":["spec_33333333333333333333333333333333@\
cv_77777777777777777777777777777777"],"definitions_withheld":[],\
"schemas":["public"],"objects":{},"read_at":{"website":["2026-01-05T09:00:00Z","2026-01-05T09:00:04Z"]}}
"""
"""A whole part of the website's store. The collectors of `ai` and the website write this form."""

type SpecId = Annotated[str, Field(pattern=VERSION_ID_PATTERN)]
type VersionInText = Annotated[str, Field(pattern=f"^(({_ID})@)?[a-z]+_[0-9a-f]{{6,64}}$")]
"""The form of the version is open, since a store can write one this module does not know."""


def _known_options(options: dict[str, Any]) -> dict[str, Any]:
    if unknown := options.keys() - set(OPTION_NAMES):
        raise ValueError(f"{len(unknown)} options outside {OPTION_NAMES}")
    return options


type Options = Annotated[dict[str, Any], AfterValidator(_known_options)]


class _Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Header(_Line):
    """The first line of a part."""

    part_version: Literal[1] = PART_VERSION
    store: Literal["apis", "ai", "website"]
    release: str = Field(min_length=1, pattern=r"\S")
    started_at: AwareDatetime


class ReferenceLine(_Line):
    """One stored reference.

    `content_version` is the frame version where a row has both a frame and a dataset version.
    Empty `options` says the pair is plain. Leave `options` out where the row does not say.
    """

    key: str = Field(pattern=r"^[0-9a-f]{32}$")
    source: str
    spec_id: SpecId
    content_version: str | None = Field(default=None, pattern=CONTENT_VERSION_PATTERN)
    dataset_version: str | None = Field(default=None, pattern=CONTENT_VERSION_PATTERN)
    version_dropped: Literal[True] | None = None
    definition: dict[str, Any] | None = None
    options: Options | None = None

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.version_dropped and self.content_version is not None:
            raise ValueError("a dropped version is stated beside a version")
        if self.dataset_version is not None and self.source != "rendering_name":
            raise ValueError("a rendering_name line alone states a dataset version")
        return self


class IdentityV2Line(_Line):
    """An id recorded at identity version 2."""

    identity_v2: SpecId


class Rendered(_Line):
    """A frame pair and the options it was rendered with."""

    spec_id: SpecId
    content_version: str = Field(pattern=CONTENT_VERSION_PATTERN)
    options: Options


class RenderedLine(_Line):
    """The options of a pair no stored row names."""

    rendered: Rendered


class Column(_Line):
    """How a collector treated one column."""

    treatment: Literal["read", "unread", "ungranted", "type"]
    sources: tuple[str, ...] = ()
    reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _accounted(self) -> Self:
        if (self.treatment == "read") != bool(self.sources):
            raise ValueError("a read column names its sources, and no other column does")
        if (self.treatment == "read") == (self.reason is not None):
            raise ValueError("a column that is not read states why, and a read one does not")
        if self.treatment == "type" and not cannot_hold_id(self.reason or ""):
            raise ValueError("the type stated can hold an id")
        return self

    @property
    def searched(self) -> bool:
        return self.treatment in {"read", "unread"}


class TextIds(_Line):
    """The ids found in one column's text, and those no line names."""

    found: int = Field(ge=0)
    occurrences: int = Field(ge=0)
    unextracted: tuple[SpecId, ...] = ()


class CachedIds(_Line):
    """The ids found in one column of the rows of a cache, the ids and versions no line names, and
    when the last of the rows holding one of those expires."""

    found: int = Field(ge=0)
    occurrences: int = Field(ge=0)
    unextracted: tuple[SpecId, ...] = ()
    unextracted_versions: tuple[VersionInText, ...] = ()
    latest_expiry: AwareDatetime | None = None

    @model_validator(mode="after")
    def _dated(self) -> Self:
        unnamed = self.unextracted or self.unextracted_versions
        if bool(unnamed) != (self.latest_expiry is not None):
            raise ValueError("ids and versions no line names have an expiry, and no others do")
        return self


class UnnamedFrames(_Line):
    """The ids and versions in the names of frame objects that no line names."""

    ids: tuple[SpecId, ...]
    versions: tuple[VersionInText, ...]


class UsageLog(_Line):
    """The ids of a usage log, which nothing opens a dataset from."""

    references: int = Field(ge=0)
    ids: tuple[SpecId, ...]
    versions: tuple[VersionInText, ...] = ()


class Objects(_Line):
    """The objects under one bucket prefix."""

    listed: int = Field(ge=0)
    gone: int = Field(ge=0)
    gone_ids: tuple[SpecId, ...] = ()
    gone_versions: tuple[VersionInText, ...] = ()


class Trailer(_Line):
    """The last line of a part.

    `counts` comes from a query of its own, never the extraction's. `other_ids` counts values that
    are no `spec_`, `ops_` or `col_` id, which a part never quotes. `unextracted_versions` has
    `<id>@<version>` where the version directly follows its id in the text, else the version alone.
    """

    counts: dict[str, Annotated[int, Field(ge=0)]]
    collections: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    other_ids: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    absent: dict[str, Annotated[str, Field(min_length=1)]] = Field(default_factory=dict)
    uncreated: dict[str, Annotated[str, Field(min_length=1)]] = Field(default_factory=dict)
    unlisted: tuple[Annotated[str, Field(min_length=1)], ...] = ()
    identity_v2: int = Field(default=0, ge=0)
    rendered: int = Field(default=0, ge=0)
    schemas: tuple[Annotated[str, Field(min_length=1)], ...] = Field(min_length=1)
    columns: dict[str, Column]
    text_ids: dict[str, TextIds]
    unextracted_versions: tuple[VersionInText, ...]
    version_columns: dict[str, tuple[str, ...]] | None = None
    identity_v2_versions: tuple[VersionInText, ...] = ()
    computed_frames: dict[str, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)
    definitions_withheld: tuple[SpecId, ...]
    usage_log: dict[Literal["event.props"], UsageLog] = Field(default_factory=dict)
    unnamed_frames: UnnamedFrames | None = None
    cached_ids: dict[str, CachedIds] = Field(default_factory=dict)
    objects: dict[str, Objects] = Field(default_factory=dict)
    read_at: dict[str, tuple[AwareDatetime, AwareDatetime]]


@dataclass(frozen=True)
class Part:
    header: Header
    references: tuple[ReferenceLine, ...]
    identity_v2: frozenset[str]
    rendered: tuple[Rendered, ...]
    trailer: Trailer


class PartRefused(Exception):
    """A part, or the parts together, cannot make a snapshot."""


def options_of(rendering: Mapping[str, object]) -> dict[str, Any]:
    """An unset member is null, and an empty `columns` or a false `without_party_totals` is unset
    too.
    """
    return {
        name: value
        for name in OPTION_NAMES
        if (value := rendering.get(name)) is not None
        and not (name == "without_party_totals" and value is False)
        and not (name == "columns" and value == [])
    }


def encode(line: BaseModel) -> str:
    return line.model_dump_json(exclude_none=True) + "\n"


def read_part(lines: Iterable[str], *, name: str) -> Part:
    """Raises:
    PartRefused: A line does not fit the format, the trailer is missing, or the counts differ.
    """
    header: Header | None = None
    trailer: Trailer | None = None
    references: list[ReferenceLine] = []
    identity_v2: list[str] = []
    rendered: list[Rendered] = []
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
            elif "rendered" in value:
                rendered.append(RenderedLine.model_validate(value).rendered)
            else:
                references.append(ReferenceLine.model_validate(value))
        except (ValidationError, ValueError, TypeError) as exc:
            detail = _reasons(exc) if isinstance(exc, ValidationError) else type(exc).__name__
            raise PartRefused(f"{name} line {number}: {detail}") from None
    if header is None or trailer is None:
        raise PartRefused(f"{name} has no trailer, so it was cut short")
    part = Part(header, tuple(references), frozenset(identity_v2), tuple(rendered), trailer)
    _check_counts(part, name=name)
    _check_columns(part, name=name)
    return part


def _reasons(exc: ValidationError) -> str:
    """A validation error quotes its input, so neither that nor an unknown member's name is printed."""
    return "; ".join(
        ".".join(
            map(str, error["loc"][:-1] if error["type"] == "extra_forbidden" else error["loc"])
        )
        + f": {error['type']}"
        for error in exc.errors(include_input=False, include_url=False)
    )


def _check_counts(part: Part, *, name: str) -> None:
    trailer = part.trailer
    sources = set(SOURCES[part.header.store])
    if missing := sources - trailer.counts.keys():
        raise PartRefused(f"{name} has no count of {sorted(missing)}")
    if (
        foreign := (trailer.counts.keys() | trailer.collections.keys() | trailer.other_ids.keys())
        - sources
    ):
        raise PartRefused(f"{name} counts sources of another store: {sorted(foreign)}")
    if refused := sorted(trailer.absent.keys() - (sources & CAN_BE_ABSENT.keys())):
        raise PartRefused(
            f"{name} states sources absent that every database has: {refused}. Check that the "
            "collector read the right database, and that no migration renamed a table"
        )
    if present := sorted(
        source
        for source in trailer.absent
        if any(f".{CAN_BE_ABSENT[source][0]}." in column for column in trailer.columns)
    ):
        raise PartRefused(f"{name} states sources absent whose table it lists: {present}")
    _check_uncreated(part, name=name)
    if nonzero := [source for source in trailer.absent if trailer.counts.get(source) != 0]:
        raise PartRefused(f"{name} counts rows of sources it states are gone: {sorted(nonzero)}")
    written = dict.fromkeys(sources, 0)
    for reference in part.references:
        if reference.source not in written:
            raise PartRefused(f"{name} has a reference of a source its store does not own")
        written[reference.source] += 1
    differing = {
        source: {
            "lines": lines,
            "collections": collections,
            "other_ids": other,
            "counted": trailer.counts[source],
        }
        for source, lines in sorted(written.items())
        if lines
        + (collections := trailer.collections.get(source, 0))
        + (other := trailer.other_ids.get(source, 0))
        != trailer.counts[source]
    }
    if differing:
        raise PartRefused(f"{name} differs from its counts: {differing}")
    for kind, lines, counted in (
        ("identity version 2 ids", len(part.identity_v2), trailer.identity_v2),
        ("rendered pairs", len(part.rendered), trailer.rendered),
    ):
        if lines != counted:
            raise PartRefused(f"{name} lists {lines} {kind} and counts {counted}")
        if lines and part.header.store != "apis":
            raise PartRefused(f"{name} lists {kind}, which the apis part alone has")


def _check_uncreated(part: Part, *, name: str) -> None:
    trailer = part.trailer
    if (trailer.uncreated or trailer.unlisted) and part.header.store != "apis":
        raise PartRefused(
            f"{name} states uncreated or unlisted tables, which the apis part alone has"
        )
    if foreign := sorted(
        table
        for table, migration in trailer.uncreated.items()
        if table not in EXPECTED_TABLES or CREATED_BY[table] != migration
    ):
        raise PartRefused(
            f"{name} states tables uncreated that the migration it names does not create: {foreign}"
        )
    if listed := sorted(
        table
        for table in trailer.uncreated
        if any(column.startswith(f"{table}.") for column in trailer.columns)
    ):
        raise PartRefused(f"{name} states tables uncreated whose columns it lists: {listed}")
    if part.header.store != "apis":
        return
    created = {table.partition(".")[2] for table in EXPECTED_TABLES}
    uncreated = {table.partition(".")[2] for table in trailer.uncreated}
    if differing := sorted(
        source
        for source, (table, _) in CAN_BE_ABSENT.items()
        if table in created and (source in trailer.absent) != (table in uncreated)
    ):
        raise PartRefused(
            f"{name} must state a source absent when its table is uncreated, and only then: "
            f"{differing}"
        )
    stated = {column.rpartition(".")[0] for column in trailer.columns} | trailer.uncreated.keys()
    if unstated := sorted(EXPECTED_TABLES - stated):
        raise PartRefused(
            f"{name} has no column of these tables and does not state them uncreated: {unstated}. "
            "Collect the part again with this version of the collector"
        )


def _check_columns(part: Part, *, name: str) -> None:
    trailer = part.trailer
    # A bucket prefix is stated as a column too, by a name that ends in a slash.
    in_schemas = {
        column.partition(".")[0]
        for column in trailer.columns
        if not (part.header.store == "apis" and column.endswith("/"))
    }
    if differing := in_schemas ^ set(trailer.schemas):
        raise PartRefused(
            f"{name} must state the columns of exactly the schemas it lists: {sorted(differing)}"
        )
    if trailer.version_columns is not None and (
        trailer.version_columns.keys() != set(trailer.unextracted_versions)
        or not set().union(*trailer.version_columns.values()) <= trailer.columns.keys()
    ):
        raise PartRefused(f"{name} must state columns of exactly the versions it lists")
    if trailer.identity_v2_versions and part.header.store != "apis":
        raise PartRefused(f"{name} states versions of apis, which the apis part alone has")
    if trailer.usage_log and part.header.store != "website":
        raise PartRefused(f"{name} states a usage log, which the website's part alone has")
    if trailer.unnamed_frames is not None and part.header.store != "apis":
        raise PartRefused(f"{name} states unnamed frames, which the apis part alone has")
    if trailer.computed_frames and part.header.store != "apis":
        raise PartRefused(f"{name} states computed frames, which the apis part alone has")
    if trailer.cached_ids and part.header.store != "apis":
        raise PartRefused(f"{name} states cached ids, which the apis part alone has")
    if foreign := trailer.cached_ids.keys() - set(CACHED_COLUMNS):
        raise PartRefused(
            f"{name} states cached ids of columns that are no cache: {sorted(foreign)}"
        )
    read = {source for column in trailer.columns.values() for source in column.sources}
    sources = set(SOURCES[part.header.store])
    if missing := sources - trailer.absent.keys() - read:
        raise PartRefused(f"{name} states no column that {sorted(missing)} is read from")
    if read - sources:
        raise PartRefused(f"{name} states a column of a source its store does not own")
    searched = {column for column, stated in trailer.columns.items() if stated.searched}
    if differing := searched ^ trailer.text_ids.keys():
        raise PartRefused(
            f"{name} must state the ids in the text of exactly its searched columns: "
            f"{sorted(differing)}"
        )


__all__ = [
    "CACHED_COLUMNS",
    "CAN_BE_ABSENT",
    "COLLECTION_ID_PATTERN",
    "CREATED_BY",
    "DROPPED_BY",
    "EXAMPLE",
    "EXPECTED_TABLES",
    "FRAME_OBJECTS",
    "ID_IN_TEXT",
    "IN_TEXT",
    "NOT_READ",
    "OPTION_NAMES",
    "PART_VERSION",
    "REQUIRED_SOURCES",
    "SOURCES",
    "UNGRANTED",
    "CachedIds",
    "Column",
    "Header",
    "IdentityV2Line",
    "Objects",
    "Part",
    "PartRefused",
    "ReferenceLine",
    "Rendered",
    "RenderedLine",
    "TextIds",
    "Trailer",
    "UnnamedFrames",
    "UsageLog",
    "cannot_hold_id",
    "encode",
    "options_of",
    "read_part",
    "split_match",
    "uncreated_reason",
]
