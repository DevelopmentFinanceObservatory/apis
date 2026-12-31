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

One stored pair of an id and its version is one reference. Each reference is one line
(`ReferenceLine`), repeats included, and one row can hold several: `conversation_card_lineage`
has them in `spec_id`, `requested_spec_id` and `members`. An id under any other key, or used as
an object key, is a reference too, and a null id is none. An id recorded at identity version 2 is
written like any other, since the apis part says which to leave out. The members of a line, with
absent ones left out:

- `key`: 32 random hex digits (`secrets.token_hex(16)`), so nothing joins it to a row. A key
  derived from a row, an account, a conversation or a share is not allowed.
- `source`: one of the service's names in `SOURCES`. `v2_version` and `v2_component` are the tables
  `/v2` writes, which hold a dataset of either identity version.
- `spec_id`: a `spec_` or `ops_` id in the grammar of `VERSION_ID_PATTERN`.
- `content_version`: the version named beside it, in the grammar of `CONTENT_VERSION_PATTERN`. It
  is the frame version when the row has both a frame version and a dataset version.
- `dataset_version`: on a `rendering_name` line, the dataset version the named file is linked
  under. A grouped or cut version is also cited by that one.
- `version_dropped`: true when the row names a version outside that grammar. The line has no
  `content_version` then.
- `definition`: the identity document, when the row holds one.
- `options`: the rendering options the row states, with only the members of `OPTION_NAMES`. An
  empty object says the row shows the pair is plain, with no option. A row that does not say has
  no `options`, and the assembler looks the pair up in the apis part. It refuses the snapshot
  when apis does not know the pair either, until the operator accepts the count.

Two kinds of line are the apis part's alone, and a part of another store with one is refused:

- `{"identity_v2":"spec_..."}` (`IdentityV2Line`) names an id recorded at identity version 2. The
  assembler leaves out every reference to one.
- `{"rendered":{"spec_id","content_version","options"}}` (`RenderedLine`) states the options of a
  frame pair that no stored row names, computed from the file it was read from. It is no
  reference.

The rehearsal maps an old id to the dataset its definition imports to. That proves the dataset and
not the version beside the id, which can be a grouped or cut frame. The assembler lists the pairs
whose options no store states, and whatever rewrites stored pairs must not treat those as plain.

The last line is the trailer (`Trailer`), so a part cut short has none and is refused:

- `counts`: the references of every source of the store, each counted by a query of its own that
  does not share the extraction's query. A source with no row has 0.
- `collections`: how many of those references name a retired collection, by the form of its id
  (`COLLECTION_ID_PATTERN`). A collection has no identity version 2 dataset.
- `other_ids`: how many name anything else that is no `spec_` or `ops_` id, such as a damaged id.
  The collector writes no line and no value for either, since the value can be any text. The
  assembler refuses the snapshot until the operator accepts each source's count.
- `absent`: each source whose table is gone, with the evidence. Its count is 0. Only a source of
  `CAN_BE_ABSENT` can be, and `columns` must have no column of its table. `ai` states
  `plan_rewrite_backup.row` so, where no rewrite made that table.
- `uncreated`: each table of `EXPECTED_TABLES` the database does not have yet, with the migration
  file that creates it (`CREATED_BY`). The collector states one only when the store's own record of
  applied migrations stops before that file, and refuses any other missing table. A part with an
  expected table in neither `columns` nor `uncreated` is refused. A source of such tables alone is `absent`, and one that also reads
  other tables is counted from those. The apis part alone has it.
- `unlisted`: each table the database has that no migration of `CREATED_BY` leaves there. Its
  columns are stated and searched like any other. The apis part alone has it.
- `identity_v2` and `rendered`: the number of those lines. The part of another store leaves both
  out.
- `schemas`: every schema of the service's databases that has a table or a view, except
  `information_schema` and those that start with `pg_`. The collector lists them from
  `pg_catalog.pg_namespace`. A table or view in a schema it does not declare stops the run, which
  names the table.
- `columns`: every column of those schemas, as `schema.table.column`, and how the collector
  treated it (`Column`). The collector lists them from `pg_catalog.pg_attribute`, since
  `information_schema` leaves out those its role cannot read, and compares the list with the
  columns it declares. A column it does not declare stops the run, which names the column. The
  tables that record applied migrations are declared like any other. The apis part also states each bucket prefix here, by a name that ends in a slash. The treatments
  are:
  - `read`: the `sources` its references are listed under.
  - `unread`: no reference is taken from it, for the `reason` stated. Its text is still searched.
    A column with a token or a digest is one of these, since the search returns ids alone.
  - `ungranted`: the collector's role cannot read it, and the `reason` says what it holds. Either
    `has_column_privilege` is false for its `SELECT` or `has_schema_privilege` is false for its
    schema's `USAGE`. It is not searched. A column the role can read is never one of these. The
    assembler knows those of `UNGRANTED`, and refuses any other until the operator accepts it by
    name.
  - `type`: its type cannot hold an id (`cannot_hold_id`), and is stated as the `reason`.
- `text_ids`: for each `read` and each `unread` column, the ids `ID_IN_TEXT` finds in the text of
  the whole value: object keys, list items, nested strings and longer names such as
  `source_spec_<hex>` included. `found` counts the distinct ids, `occurrences` every match, and
  `unextracted` lists the ids no line of the part names. Bytes are searched as the text they
  hold, in an array or a domain too. `SET LOCAL bytea_output = 'escape'` makes `::text` print any
  of them so. Compressed or encoded bytes are decoded first.
- `unextracted_versions`: each version the text of a searched column holds and no line names, in
  the same search as the ids (`IN_TEXT`). It is required, and empty when there is none. A version
  that directly follows its id is listed as `<id>@<version>`, unless a line has that id with that
  version. Any other is listed alone, unless a line has that version. The forms that follow are a
  link, plain or with `%2F` or `&amp;`, a key, and a JSON object whose `content_version` is the
  member after the id. A version before its id, or with another member between the two, is alone.
  The assembler refuses each one until a line of another part names it or the operator accepts it
  by value.
- `version_columns`: the columns each of `unextracted_versions` was found in. A part can leave it
  out, and the refusal then names the store alone.
- `identity_v2_versions`: each `<id>@<version>` whose version is one of an identity version 2
  dataset other than that id. It is no version of the id, and the assembler reports it and does
  not stop. The apis part alone has it, since apis alone stores those versions.
- `computed_frames`: how many digests of computed frames the search left out, by column. A stored
  analysis states the digest of its result in the form of a dataset version, and the trace of a
  composite states one for the frame of each component. Neither names a dataset. The search leaves
  each out by its path in the document, and finds any other version of the column. The apis part
  alone has it.
- `definitions_withheld`: the ids whose definition the collector left out, each once, because the
  document could hold something other than an identity. It is required, and empty when there is
  none. The assembler lists them, and apart from them those no part defines.
- `usage_log`: the ids and versions of the website's `event.props`, which records what an answer
  showed and which nothing opens a dataset from. `references` counts the ids in its text, repeats
  included, and `ids` and `versions` list those no line names. The column's own `unextracted` is
  then empty, and its versions are not in `unextracted_versions`. The assembler reports them and
  does not stop. An id that another column holds unnamed is in that column's `unextracted` too,
  and stops it. The part of another store with this member is refused.
- `unnamed_frames`: the ids and versions in the names of the frame objects of `ai`'s bucket
  (`FRAME_OBJECTS`) that no line names. apis serves an id and a version from its registry and
  its version records alone, whose rows are lines, so it cannot serve one of these. The list is no list of
  files to delete, since a derived frame's object can hold the only copy of its op-spec. The
  column's own `unextracted` is then empty, and its versions are
  not in `unextracted_versions`. The assembler reports them and does not stop, unless another
  column holds the same one unnamed. The apis part alone has it.
- `cached_ids`: the same for the rows of a cache that expires (`CachedIds`), which `text_ids` and
  `unextracted_versions` then leave out. The apis part alone has it, for `CACHED_COLUMNS`, and a part of another store with
  it is refused. An id found there and nowhere else
  does not stop the assembler, which counts it.
- `objects`: for each bucket prefix, the objects `listed` and those `gone` before their read, with
  the ids and versions in the names of the gone ones. Those are in the prefix's `text_ids` and
  `unextracted_versions` too, so one that no line names stops the assembler.
- `read_at`: when the reads of each store began and ended. A database is read in one read-only
  repeatable-read transaction, after `SET LOCAL row_security = off`, so that a row policy makes a
  read fail and hides no row. No transaction covers a bucket, so its objects are read after the
  databases and its interval says how far from them.

The text search finds an id, not a reference. A pair stored under a key the extraction does not
read shows by its id when no line names that, and by its version when no line has that. It does
not show when the version stands apart from its id and another line has the same version.

A part has no conversation text, title, account id, email, address, session, token or key hash.
A line with a member its model does not name is refused. The members inside `definition` are not
checked, so a collector takes a definition only from an identity document. A refusal and a log
line name an id, a column and a count, and quote no other stored value.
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
"""Every place a version 1 reference is stored, by the service whose collector reads it. A
snapshot needs a count of each (`REQUIRED_SOURCES`)."""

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
"""Every table a migration of the Datasets or the Presentation store creates, each with that
migration. Those numbered from 1000 are the ones a database serving version 1 alone lacks. The two
tables that record applied migrations are in no file (`identity_snapshot`)."""

DROPPED_BY: Mapping[str, str] = MappingProxyType(
    {
        "datasets.collection_member": "0021_drop_collections.sql",
        "datasets.collection_registry": "0021_drop_collections.sql",
        "datasets.version_member": "0021_drop_collections.sql",
        "presentation.draft_lease": "0009_drop_draft_lease.sql",
    }
)
"""The tables of `CREATED_BY` that a later migration drops, each with that one."""

EXPECTED_TABLES = frozenset(CREATED_BY.keys() - DROPPED_BY.keys())
"""The tables a fully migrated pair of databases has, the two migration tables aside."""


def uncreated_reason(table: str) -> str:
    """Why the database lacks `table`, one of `CREATED_BY`."""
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
"""The sources whose table a database can lack, each with its table and the known reason. A part
that states any other source absent is refused, and so is one whose columns include the table."""

REQUIRED_SOURCES = frozenset(source for sources in SOURCES.values() for source in sources)

OPTION_NAMES = ("columns", "groupby", "party_totals", "without_party_totals")
"""The rendering options a reference keeps: those that change what a frame's rows or columns are.
A file's format and layout do not, so a reference made with them alone has no options."""

_ID = "spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64}"
_VERSION = "cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64}"
_END = "(?![0-9a-f])"

ID_IN_TEXT = f"({_ID}){_END}"
"""An id anywhere in a text, in the syntax Python and Postgres share. It has no condition on what
comes before, so `source_spec_<hex>` and an id after an escaped newline match. A word that ends
in `ops_` and six hex digits matches too, and an operator accepts it by name."""

_BETWEEN = (
    "/versions/|[/@:,|]|%2[Ff]|(?:[?&]|&amp;)(?:v|version|content_version)="
    # A member of a JSON object, its quotes escaped where the object is in a string.
    r'|\\*", ?\\*"content_version\\*": ?\\*"'
)

IN_TEXT = f"(?:{_ID}){_END}(?:(?:{_BETWEEN})(?:{_VERSION}){_END})?|(?:{_VERSION}){_END}"
"""An id, an id and the version that follows it, or a version alone, in the same syntax
(`split_match`). It finds every id `ID_IN_TEXT` finds. It has no capturing group, since Postgres
takes five times as long to fill three."""

_ID_OR_VERSION = re.compile(f"{_ID}|{_VERSION}")


def split_match(match: str) -> tuple[str | None, str | None]:
    """The id and the version of a match of `IN_TEXT`."""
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
    """Whether no value of the Postgres type `type_name`, as `format_type(type, NULL)` names it,
    can hold an id. An array is as its element, and a type not known here can hold one."""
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
"""The columns, by store, that a collector's role can lack a grant on. They hold the names and
checksums of migration files."""

CACHED_COLUMNS = ("datasets.memo.payload", "datasets.memo.datasets")
"""The columns that hold a cached answer and the ids it names. A row expires 168 hours after it is
written and is then deleted, so no stored reference depends on it."""

FRAME_OBJECTS = "ai_bucket.frames/"
"""The column that stands for the names of the frame objects in `ai`'s bucket."""

NOT_READ: Mapping[str, str] = MappingProxyType(
    {
        "ai-definition-store": "ai's bucket of the definitions its searches wrote, one object per "
        "dataset id. A lifecycle rule deletes each after 30 days. An id that only this bucket "
        "holds gets no mapping",
    }
)
"""The stores that hold ids and that no collector reads, by the end of the bucket's name after the
project, with what each holds."""

COLLECTION_ID_PATTERN = r"^col_[0-9a-zA-Z_]{1,64}$"
"""The id of a retired collection."""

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
"""A part of the website's store, with a few of its columns: three references, one row of
`conversation.data` that names a retired collection, one id its text holds under a key the
extraction does not read, and one version in a link of its text. The collectors of `ai` and the website write this form."""

type SpecId = Annotated[str, Field(pattern=VERSION_ID_PATTERN)]
type VersionInText = Annotated[str, Field(pattern=f"^(({_ID})@)?[a-z]+_[0-9a-f]{{6,64}}$")]
"""A version found in a text, after its id and an `@` where the text gives it. The form of the
version is open, since a store can write one this module does not know."""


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
    """One stored reference."""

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
    """The last line of a part."""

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
    """A part file, read."""

    header: Header
    references: tuple[ReferenceLine, ...]
    identity_v2: frozenset[str]
    rendered: tuple[Rendered, ...]
    trailer: Trailer


class PartRefused(Exception):
    """A part, or the parts together, cannot make a snapshot."""


def options_of(rendering: Mapping[str, object]) -> dict[str, Any]:
    """The members of `rendering` a reference keeps (`OPTION_NAMES`), empty when it sets none. An
    unset member is null, `columns` is also unset when empty, and `without_party_totals` when
    false."""
    return {
        name: value
        for name in OPTION_NAMES
        if (value := rendering.get(name)) is not None
        and not (name == "without_party_totals" and value is False)
        and not (name == "columns" and value == [])
    }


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
    """Why a line failed. A validation error quotes its input, and names a member the model does
    not have, so neither is printed."""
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
    """Check that each table stated as not created yet is one of `EXPECTED_TABLES`, with its
    migration and no column, that a source of those tables is absent exactly when its table is
    stated, and that the part accounts for every other one by a column."""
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
    """Check that each source is read from a stated column, each schema has its columns stated,
    and each column that can hold an id was searched."""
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
