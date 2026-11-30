"""The analysis runner's roots, read from this service's own stores (`LiveRootSource`).

A root is read as data-mcp's `get_data` reads a frame, so a recipe the runner stores names its
roots as the analysis tools name theirs. A mint record's `options` are the bare frame-layout
Parquet `{"format": "parquet", "bundle": false, "layout": "frame"}`, with `columns` when the
root asks for enrichment, `without_party_totals: true` when it leaves party totals out, and
`groupby` when it reads the frame summed.

- A root read with any of those three is rendered as a definition read renders that mint from
  the version's stored frame (`current.head_rendering`). A `groupby` sum or a party-totals cut
  that changes the frame is a version of its own (`render.DerivedVersion`), and that version is
  the root's dataset, as it is the `dataset` of data-mcp's mint record.
  Once a read has recorded that version, a later read of the same dataset version with the
  same minting options under the same code index and render format reads it with no render
  (`LiveRootSource._recorded_rendering`). Each such read, rendered or recorded, records when
  the rendering was last read from that dataset version (`render_ahead.mark_root_read`), which
  chooses what a new head renders before a reader asks (`render_ahead.render_ahead`). A read of
  a recorded version whose stored frame or read file ends working-tier retention within the
  renewal margin queues its renewal for the worker (`operations.renewal`).
- With no `columns` the frame is the dataset version's stored frame, its canonical frame (or
  frame1 document).
- With `columns` the frame is the dataset version's frame-layout file of those columns, decoded
  as data-mcp decodes it: every column outside the grammar's reserved set is a role key, an
  empty enrichment cell reads `untyped`, and a text `unit` cell holds a unit ref or the JCS text
  of a converted unit.

The frame is named by the pair `frame_ref_for` derives from the columns, the groupby and the
party-totals cut, and for a frame-layout file from the render format its cells were written
under (`versions.RENDER_FORMAT`), so two renderings of one version are two frames.

A root that leaves `columns` to the default is read with the version's default enrichment
(`default_enrichment`): the root asks the mint for `enrichment: "default"`, which resolves the
columns from the roles the version's frame holds, and its record keeps the resolved `columns`
(`record_options`). The verbs read them to keep group totals out of a sum or rank and to rank
places at one level.

A request root that states no `groupby`, under a step other than `filter`, and whose
version's frame holds more than one StatVar with data (`description_record.summed_refs`) is
read summed (`implied_groupby`), unless a step over it names `stat_var`: its options gain
`groupby` `{by: <"time_period" and the summable axes its steps name, sorted>, op: "sum"}`, and
`codes`, the code dcids the filters over it keep on each axis `by` keeps, when they keep some
(`analysis.PlannedRoot`), so its record, the recipe's normal form and the format 2 ref state the
sum. When the sum refuses
`rollup_not_summable` the root is read unsummed, records the refusal
(`ResolvedRoot.sum_refused`) and logs one `datasets_analysis_root_sum_refused` line. A root whose groupby summed StatVars names them
(`ResolvedRoot.stat_vars_summed`). The first read that folds a refused sum records it on the
version's records (`VersionLister.record_sum_refused`), keyed by the root's mint options and the
code index and render format it was folded under, and the first read that counts the StatVars of
a version whose trace counts no observations from its stored frame records them
(`VersionLister.record_frame_stat_vars`). A later read takes those StatVars from the records,
reading no frame, and a root resolving with renders deferred whose sum no record names reads a
recorded refusal and the root unsummed, folding nothing. A version read before either was
recorded has it recorded by its first read on an analysis thread.

A Spec root, and a dataset root under `latest`, reads its dataset's newest version, one per
dataset in a request whatever its rendering, and is then read as a pinned root naming that
version is (`_at_version`), so the two key alike. A head confirmed inside the recheck window
whose stored frame is servable and whose year coverage is counted names that version from its
records (`current.fresh_head_version`). Any other head is settled (`settle_heads`): judged as
the definition door judges it and rebuilt when stale, inline within the sync budget, while a
rebuild past it answers `AnalysisPending` naming its operation and one that failed and will not
be retried refuses as the refresh door refuses it (`RefreshRebuildFailed`). A source given
`settled` versions settles no head: a dataset neither names nor its records serve raises
`HeadsUnsettled`, so the door settles every such head in one job and keys the request again.
Any other source settles a head on its own thread. `newest_spec_version` names the dataset
version a Spec root reads.

Under `latest: "stored"` a Spec or dataset root reads the version its dataset's stored head
names, judged by the rules of the head GET from records alone (`current.stored_head_version`), and
is then read as a pinned root naming that version is (`LiveRootSource._stored_head`), so both
key alike. Every root of one dataset reads that one version, and the head's check is submitted
once.

With `defer_renders` nothing renders and no frame is read while any root resolves. An unminted
rendering whose file is not served resolves to the version the root names, its party-kind file
named by the stamp a render now writes, and renders when the root is located (`_Deferred`), or,
for a verification, when it is read. A sum or a party-totals cut whose recorded version is not
served raises `RenderNeeded`, so the root is keyed on the version its render makes, except
under `latest: "stored"`, where the root resolves to the version its records name and renders
when it is located.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rfc8785
from dfo_frame_grammar import (
    Frame,
    build_frame_from_arrow,
    canonical_frame_schema,
    map_units,
    unit_cell_array,
)
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    UnitRequest,
    unit_cell_from_json,
)

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactNotFoundError
from code_index.query import CodeIndex
from code_index.types import CompositeDeclaration, summable_axes
from dataset_store.snapshot import (
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
)
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    STAT_VAR_PREFIX,
    STAT_VAR_WORD,
    STORED,
    AnalysisPending,
    AnalysisTooLarge,
    DatasetRoot,
    HeadsUnsettled,
    Latest,
    LocatedRoot,
    RenderNeeded,
    ResolvedRoot,
    RootExpired,
    RootNotStored,
    RootRendering,
    SpecRoot,
    StoredHead,
    recorded_dataset_root,
)
from datasets_api.current import (
    DefinitionDeps,
    UnstoredFile,
    UnstoredRendering,
    fresh_head_version,
    head_rendering,
    load_stored,
    plan_unstored,
    render_unstored,
    stored_head_version,
)
from datasets_api.default_enrichment import (
    KIND_COLUMNS,
    coverage_roles,
    with_default_enrichment,
)
from datasets_api.derived import root_rendering
from datasets_api.description_record import summed_refs
from datasets_api.doors.definition import served_spec, settle_head
from datasets_api.doors.refresh import RefreshRebuildFailed
from datasets_api.doors.snapshot import servable_snapshot_manifest
from datasets_api.groupby import adds_stat_vars, selected_contributors
from datasets_api.ledger import Charge
from datasets_api.manifest_models import ArtifactEntryModel, CoverageModel, Manifest
from datasets_api.mint_models import MintOptions
from datasets_api.operations.renewal import renew_if_expiring
from datasets_api.operations.submit import OPERATION_SUBMIT_RETRY_AFTER_MS, OperationSubmitted
from datasets_api.recipe_store import RecipeReader
from datasets_api.recorded_rendering import MintingOptions, mintings_rendered_under
from datasets_api.render import (
    check_options_supported,
    is_statistics_rendering,
    refuse_frame1_past_decode_bound,
    refuse_past_fold_ceiling,
    resolved_rendering_keys,
    servable_frame_location,
)
from datasets_api.render_ahead import mark_recorded_read, mark_root_read, read_recently
from datasets_api.store_errors import (
    read_stored_frame,
    stored_frame_distinct,
    stored_frame_row_count,
)
from datasets_api.timings import phase
from datasets_api.version_store import rendering_key_under
from datasets_api.versions import (
    RENDER_FORMAT,
    HeadVersion,
    enrichment_stamp,
    holds_frame_cells,
    rendering_stamp,
)
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.place_type import (
    UNTYPED,
    enrichment_role,
)
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from materialise.reshape import RollupNotSummableError
from spec_registry.reader import StoredDefinition

logger = logging.getLogger(__name__)

# The bare frame-layout Parquet data-mcp mints a frame with.
_BASE_OPTIONS: Mapping[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}
_RESERVED_COLUMNS = frozenset(
    {"stat_var", "time_period", "value", "unit", "measurementMethod", "provenance", "status"}
)
_OPTIONAL_COLUMNS = frozenset({UNIT_COLUMN, "measurementMethod", "provenance"})
# The recipe layout holds every member a converted cell can carry. The frame build narrows
# a column whose cells carry no conversion member to the layout without them.
_UNIT_TYPE = canonical_frame_schema((UNIT_COLUMN,), recipe=True).field(UNIT_COLUMN).type


def requests_kinds(columns: Sequence[str]) -> bool:
    """Whether `columns` asks for a flow party's kind, class or whole cells."""
    return not set(KIND_COLUMNS).isdisjoint(columns)


def frame_ref_for(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any] | None = None,
    without_party_totals: bool = False,
    enrichment_stamp: str | None,
) -> FrameRef:
    """The pair a frame of `columns`, `groupby` and the party-totals cut read from the version
    `{spec_id, content_version}` is named by: the version's own pair with none of them, else
    `cv_` and 32 hex digits of the SHA-256 of the RFC 8785 form of `{"columns": sorted,
    "content_version"}`, with `groupby` when set, its `by` sorted, `"without_party_totals":
    true` when the cut is asked for, the `enrichment_stamp` of its file when the columns ask
    for kinds, and `"render_format": versions.RENDER_FORMAT` when `columns` is not empty.
    data-mcp's `frame_materialisation.frame_ref_for` names frames from the columns, the
    content version and the groupby alone.

    The pair names what a recipe replays: a cut that leaves nothing out serves its base
    version, and the frame read with it is still named apart from the frame read without it,
    since the two replay differently once the data holds party totals. A root with `columns`
    reads its frame-layout file, whose decoded `stat_var_<code_system>` and party-kind cells
    are the render format's, so a frame rendered under another format is another frame. The
    other roots read a stored frame, which a format change gives a new `content_version`
    (`render.DerivedVersion`) or leaves as it is."""
    return frame_ref_under(
        spec_id=spec_id,
        content_version=content_version,
        columns=columns,
        groupby=groupby,
        without_party_totals=without_party_totals,
        enrichment_stamp=enrichment_stamp,
        render_format=RENDER_FORMAT,
    )


def frame_ref_under(
    *,
    spec_id: str,
    content_version: str,
    columns: Sequence[str],
    groupby: Mapping[str, Any] | None,
    without_party_totals: bool,
    enrichment_stamp: str | None,
    render_format: str | None,
) -> FrameRef:
    """The pair `frame_ref_for` names a frame by when frame-layout files are written in
    `render_format`. `None` names it as a root was named before its name carried a render
    format, with no `render_format` member, so a stored recipe's root names the format of the
    file it read (`recipe_replay.StoredRootSource`)."""
    if not columns and groupby is None and not without_party_totals:
        return FrameRef(spec_id=spec_id, content_version=content_version)
    preimage: dict[str, Any] = {"columns": sorted(columns), "content_version": content_version}
    if groupby is not None:
        preimage["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    if without_party_totals:
        preimage["without_party_totals"] = True
    if enrichment_stamp is not None and requests_kinds(columns):
        preimage["enrichment_stamp"] = enrichment_stamp
    if columns and render_format is not None:
        preimage["render_format"] = render_format
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    return FrameRef(spec_id=spec_id, content_version=f"cv_{digest}")


def mint_options(rendering: RootRendering) -> dict[str, Any]:
    """The mint `options` a root of `rendering` is read with. A rendering that leaves `columns`
    to the default asks for `enrichment: "default"` in their place, which `record_options`
    resolves against the version read, as the mint resolves it.

    `columns` are sorted and each listed once, the order `frame_ref_for` names the frame by, so
    the frame pair, the frame-layout file, the record and the recipe's normal form all see one
    order, and two roots that list the same columns in another order are one root. `groupby.by`
    is sorted for the same reason."""
    options: dict[str, Any] = dict(_BASE_OPTIONS)
    if rendering.columns is None:
        options["enrichment"] = "default"
    elif rendering.columns:
        options["columns"] = sorted(set(rendering.columns))
    if rendering.without_party_totals:
        options["without_party_totals"] = True
    if rendering.groupby is not None:
        groupby = rendering.groupby.model_dump(mode="json", exclude_none=True)
        options["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    return options


def record_options(options: Mapping[str, Any], *, coverage: CoverageModel) -> dict[str, Any]:
    """`options` as a root's record keeps them once read from a version of `coverage`: an
    `enrichment: "default"` replaced in place by the `columns` it resolves to
    (`default_enrichment.with_default_enrichment`), or dropped when it resolves to none."""
    resolved: dict[str, Any] = {}
    for key, value in options.items():
        if key != "enrichment":
            resolved[key] = value
        elif columns := with_default_enrichment(None, roles=coverage_roles(coverage)):
            resolved["columns"] = columns
    return resolved


def implied_groupby(
    stat_vars: Sequence[str],
    *,
    path_words: frozenset[str],
    code_index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any] | None:
    """The `groupby` a root read with no stated one is read with, from the StatVars with data
    in its version, `stat_vars` as bare dcids (`LiveRootSource._contributing`), and the words
    the steps over it name: none when the words name `stat_var` or there are fewer than two
    StatVars, else `{by, op: "sum"}`, `by` `time_period` and the summable axes those StatVars
    decode (`code_index` declarations) that the words name, as the axis or as its
    `stat_var_<axis>` column, sorted as `mint_options` sorts a stated `by`: the groupby a
    caller following the refusal's summed read states. The datasets door sums every other
    summable axis away, and `stat_var` with them (conformance C120).

    `codes`, the code dcids the filters over the root keep on each axis
    (`analysis.PlannedRoot`), becomes the groupby's `codes` on each axis `by` keeps, sorted and
    each once as `GroupbyOptions` holds them, so the sum reads only the StatVars whose rows
    those filters keep (conformance C120b); a groupby keeping none of their axes has none, and
    neither has one selecting none of `stat_vars` (`selected_contributors`), whose sum would be
    empty where the filter over the unselected sum lists the values its column holds
    (`unmatched_breakdown_values`)."""
    if STAT_VAR_WORD in path_words:
        return None
    if len(stat_vars) < 2:
        return None
    summable = summable_axes(code_index.declarations)
    axes: set[str] = set()
    for dcid in stat_vars:
        if (row := code_index.statvar_by_dcid(dcid)) is not None:
            axes.update(summable.intersection(row.constraint_properties))
    named = {word.removeprefix(STAT_VAR_PREFIX) for word in path_words} & axes
    groupby: dict[str, Any] = {"by": sorted({TIME_PERIOD_COLUMN, *named}), "op": "sum"}
    selected = {axis: sorted(set(kept)) for axis, kept in (codes or {}).items() if axis in named}
    if selected and selected_contributors(stat_vars, index=code_index, codes=selected):
        groupby["codes"] = dict(sorted(selected.items()))
    return groupby


def _sum_refused(refused: RollupNotSummableError) -> dict[str, str]:
    return {"axis": refused.axis, "precondition": refused.precondition}


_SUM_REFUSED_EVENT = "datasets_analysis_root_sum_refused"
"""The `event` of the line logged when the datasets door refuses a sum the planner implied for
an analysis root, which is then read unsummed."""


def _log_sum_refused(
    *,
    spec_id: str,
    content_version: str,
    by: Mapping[str, Any],
    refused: Mapping[str, str],
) -> None:
    logger.info(
        "analysis root read unsummed spec_id=%s content_version=%s axis=%s precondition=%s",
        spec_id,
        content_version,
        refused["axis"],
        refused["precondition"],
        extra={
            JSON_FIELDS_ATTR: {
                "event": _SUM_REFUSED_EVENT,
                "spec_id": spec_id,
                "content_version": content_version,
                "by": list(by["by"]),
                "axis": refused["axis"],
                "precondition": refused["precondition"],
            }
        },
    )


def summed_count(
    version: StoredVersion | None, *, rendered: int | None, contributors: int, adds: bool = True
) -> int:
    """How many StatVars a groupby rendering summed into its version, whose record is
    `version`: the count a stored `stat_vars_summed` warning states (`rendered`), else
    `contributors`, the StatVars with rows in the dataset version it renders that its
    `groupby.codes` selection keeps, the ones the renderer sums
    (`GroupbyCollapseRendering.contributing_member_count`); 0 under two. 0 too
    when the record says the frame summed nothing, as for a version with no base version or a
    derived one whose `frame_summed` is false, and when the groupby `adds` nothing, a re-key
    keeping each StatVar in a tuple of its own (`groupby.adds_stat_vars`). A missing record or
    an unrecorded `frame_summed` is unknown and reads as summed."""
    if not adds or (
        version is not None
        and (version.base_content_version is None or version.frame_summed is False)
    ):
        return 0
    count = rendered if rendered is not None else contributors
    return count if count > 1 else 0


def _trace_composite(index: CodeIndex, trace: Mapping[str, Any]) -> CompositeDeclaration | None:
    """The declared composite a version's `trace` names as its one provenance selection
    (`materialise.composite`), else `None`."""
    refs = {
        facet.get("ref")
        for facet in trace.get("facets") or ()
        if isinstance(facet, Mapping) and facet.get("axis") == "provenance"
    }
    ref = refs.pop() if len(refs) == 1 else None
    return index.composite(ref) if isinstance(ref, str) else None


def _listed_base(options: Mapping[str, Any], base: str) -> str | None:
    """The dataset version a root read with `options` names as its rendering's base: `base`,
    the version a groupby sums, for a sum of every StatVar, which keeps the dataset's periods
    and entities. A party-totals cut, and a sum whose groupby selects `codes`, can each leave a
    period or an entity out, so a rendering that cuts or selects names no base and is matched
    to no dataset version (conformance C121f)."""
    groupby = options.get("groupby")
    if groupby is None or options.get("without_party_totals") is True or groupby.get("codes"):
        return None
    return base


def _with_summed(root: ResolvedRoot, count: int, named: Sequence[str]) -> ResolvedRoot:
    """`root` with the `count` StatVars its groupby summed, `named` as far as its trace names
    them."""
    if not count:
        return root
    return replace(root, summed_count=count, stat_vars_summed=tuple(named))


def _rendered_count(manifest: Manifest) -> int | None:
    """The count of StatVars with rows the renderer summed into a groupby rendering, as the
    `stat_vars_summed` warning a version stored while collapses raised one carries, `None`
    when it carries none."""
    return next(
        (
            warning.contributing_member_count
            for warning in manifest.warnings
            if warning.code == _SUMMED_WARNING
        ),
        None,
    )


_SUMMED_WARNING = "stat_vars_summed"
_DCID = "dcid:"


def _counts_recorded(trace: Mapping[str, Any]) -> bool:
    """Whether every StatVar `trace` resolved records its observation count."""
    entries = trace.get("resolved_stat_vars") or ()
    return all(isinstance(entry.get("observation_count"), int) for entry in entries)


@dataclass(frozen=True)
class _FrameLayoutFile:
    """A root read from its frame-layout file `artifact`."""

    artifact: ArtifactEntryModel


@dataclass(frozen=True)
class _LocatedFrame:
    """A root read from its version's stored frame at `location`, as `locate` found it."""

    location: StoredArtifactLocation


@dataclass(frozen=True)
class _UnstoredFrameLayout:
    """A root read from the frame-layout bytes `data` a verification rendered in memory."""

    data: bytes


@dataclass(frozen=True)
class _UnstoredFrame:
    """A root read from the canonical frame `file` a verification rendered in memory."""

    file: UnstoredFile


@dataclass(frozen=True)
class _Deferred:
    """A root resolved from records whose rendering of the dataset version `root` names is not
    served: `locate` renders it (`LiveRootSource._stored`) with the
    record `options`, under `revoked_under`."""

    root: DatasetRoot
    options: Mapping[str, Any]
    revoked_under: tuple[str, ...]


@dataclass(frozen=True)
class _Unserved:
    """A version a minting rendering recorded as made from the dataset version a root names,
    whose stored frame or file of the rendering is not served (`_recorded_rendering`)."""

    content_version: str


_Handle = _FrameLayoutFile | _LocatedFrame | _UnstoredFrameLayout | _UnstoredFrame
"""What `read` reads. `resolve` gives a root read from its stored frame no handle, so a root
`locate` has not located holds none `read` accepts."""


def _holds_earlier_format(
    locations: Sequence[StoredArtifactLocation], *, enrichment_digest: str | None
) -> bool:
    """Whether a frame-layout file among `locations` is linked under a key the serving build
    computes for its rendering under neither no enrichment digest nor `enrichment_digest`, as
    a file an earlier render format (`versions.RENDER_FORMAT`) wrote is. A version holding one
    was rendered in that format."""
    for location in locations:
        if not holds_frame_cells(location.rendering):
            continue
        current = {
            rendering_key_under(location.rendering, digest, render_format=RENDER_FORMAT)
            for digest in (None, enrichment_digest)
        }
        if location.rendering_key not in current:
            return True
    return False


def _data_artifact(manifest: Manifest) -> ArtifactEntryModel | None:
    return next((a for a in manifest.artifacts if not is_statistics_rendering(a.rendering)), None)


def _with_untyped_enrichment(table: pa.Table) -> pa.Table:
    """`table` with each empty or null enrichment cell written `untyped`."""
    roles = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    for name in roles:
        if enrichment_role(name, roles=roles) is None:
            continue
        index = table.schema.get_field_index(name)
        column = table.column(index).combine_chunks()
        if pa.types.is_null(column.type):
            filled: pa.Array = pa.array([UNTYPED] * len(column), pa.string())
        else:
            empty = pc.or_kleene(
                pc.is_null(column), pc.equal(column, pa.scalar("", type=column.type))
            )
            filled = pc.if_else(empty, UNTYPED, column)
        table = table.set_column(index, name, filled)
    return table


def _unit_struct(text: object) -> object:
    """A text `unit` cell as the frame's tagged unit struct value."""
    if text is None:
        return None
    cell = cast(str, text)
    unit = (
        unit_cell_from_json(json.loads(cell)) if cell.startswith("{") else unit_cell_from_json(cell)
    )
    if cell.startswith("{") and not isinstance(unit, UnitRequest):
        raise ValueError(f"unit text {cell[:80]!r} is not a converted-unit object")
    return unit_cell_array(unit, 1)[0].as_py()


def frame_from_frame_layout(data: bytes) -> Frame:
    """The frame a frame-layout Parquet file of this service's holds. See the module docstring."""
    table = _with_untyped_enrichment(pq.read_table(pa.BufferReader(data)))
    for index, schema_field in enumerate(table.schema):
        column = table.column(index)
        if (
            schema_field.name in _OPTIONAL_COLUMNS
            and len(column) > 0
            and column.null_count == len(column)
            and not (schema_field.name == UNIT_COLUMN and pa.types.is_struct(schema_field.type))
        ):
            table = table.set_column(index, schema_field.name, pa.nulls(len(column), pa.string()))
    if UNIT_COLUMN in table.schema.names:
        index = table.schema.get_field_index(UNIT_COLUMN)
        if pa.types.is_string(table.schema.field(index).type):
            decoded = map_units(table.column(index), _unit_struct, result_type=_UNIT_TYPE)
            table = table.set_column(index, UNIT_COLUMN, decoded)
    if STATUS_COLUMN in table.schema.names:
        table = table.drop_columns(STATUS_COLUMN)
    role_keys = [name for name in table.schema.names if name not in _RESERVED_COLUMNS]
    return build_frame_from_arrow(table, role_keys=role_keys)


def _root(
    *,
    spec_id: str,
    content_version: str,
    options: Mapping[str, Any],
    artifact: ArtifactEntryModel | None,
    rows: int,
    source: object,
    base_content_version: str | None = None,
    stamp: str | None = None,
) -> ResolvedRoot:
    """The root read at `{spec_id, content_version}` with `options`, its frame named by
    `frame_ref_for` and `artifact`'s enrichment stamp, else `stamp` for a file not yet read
    (`LiveRootSource._deferred`), read through `source`, rendered from the dataset version
    `base_content_version`."""
    columns = tuple(options.get("columns") or ())
    if artifact is not None:
        stamp = artifact.enrichment_stamp
    frame = frame_ref_for(
        spec_id=spec_id,
        content_version=content_version,
        columns=columns,
        groupby=options.get("groupby"),
        without_party_totals=options.get("without_party_totals") is True,
        enrichment_stamp=stamp,
    )
    dataset = FrameRef(spec_id=spec_id, content_version=content_version)
    record: dict[str, Any] = {
        "schema_version": 1,
        "frame": frame.model_dump(),
        "dataset": dataset.model_dump(),
        "options": dict(options),
        "scope": {},
    }
    if stamp is not None and requests_kinds(columns):
        record["enrichment_stamp"] = stamp
    return ResolvedRoot(
        frame=frame,
        dataset=dataset,
        record=record,
        rendering=root_rendering(options),
        rows=rows,
        source=source,
        base_content_version=base_content_version,
    )


def _distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of the stored frame at `location`, or `None` when its
    bytes are gone. A canonical frame of more rows than `fold_max_rows` refuses on its Parquet
    row count before any cell is decoded. The bytes live only in this call, so a caller holding
    a ledger reservation around it gives the bytes back with the frame freed.

    Raises:
        OverCeilingError: `rows`, for a canonical frame past `fold_max_rows`.
    """
    try:
        data = artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None
    rows = stored_frame_row_count(
        data, media_type=location.media_type, digest=location.artifact_digest
    )
    if rows is not None:
        refuse_past_fold_ceiling(rows, cap=fold_max_rows)
    return stored_frame_distinct(
        data,
        media_type=location.media_type,
        digest=location.artifact_digest,
        column=STAT_VAR_COLUMN,
    )


class LiveRootSource:
    """`analysis.RootSource` over the Datasets surface's stores, for one request.

    `deps` is the request's retrieval view (`doors.definition.request_definition_deps`).
    `render` false reads a dataset root's rendering where its file is stored, and renders one
    whose file has aged out in memory from the version's stored frame (`current.render_unstored`),
    storing nothing, so a verification (`analysis.verify_analysis`) writes nothing and still
    reads a version whose stored frame is held. `max_root_rows` is then the most rows the roots
    this source has located hold together: a rendering that would take them past it is refused
    `AnalysisTooLarge` (`analysis_root_rows`) before it is rendered, counted at its version's
    stored frame's rows, which bound the rendering's. A root that resolves and then fails
    `locate` counts nothing, since nothing of it is read. A source that defers renders leaves
    that bound to its caller (`analysis._staged_roots`).

    `defer_renders` resolves every root from records alone, reading no frame: a rendering the
    version links or a version a minting records serves, and an unminted rendering whose file
    is not served resolves to the version the root names and renders at `locate`
    (`_Deferred`), or at `read` for a verification, so a key and a stored answer read no frame
    and make no rendering. A root whose version only a frame read or render names raises
    `RenderNeeded`, after the refusals its records decide, carrying how to resolve it reading
    that frame: a minting rendering no record names or whose recorded version is not served,
    since its render may make another version than the records name, and a version whose
    trace counts no observations and whose StatVars no read recorded (`_contributing`). A sum
    the door refused once is read unsummed from the records (`_at_version`). Under `latest:
    "stored"` a recorded version that is not served is read as the records name it and renders
    at `locate`, unless an earlier render format linked a file of it, served or aged out.
    Without `defer_renders` a root renders on `resolve`.

    `settled` names the dataset version each newest dataset reads, by its served id
    (`settle_heads`). A source given it settles no head: a newest root of a dataset it does not
    name reads the version its head's records serve (`current.fresh_head_version`), else
    raises `HeadsUnsettled`. A source given none settles each newest dataset's head on its own
    thread (`settle_head`). Either way a request reads one version of a dataset, recorded in
    `versions`.

    `reserved` says the caller holds the ledger reservation every frame this source reads is
    charged to (`analysis.verify_analysis`): an in-memory rendering (`current.render_unstored`)
    and the read of a stored frame for its StatVars then take none of their own."""

    def __init__(
        self,
        *,
        deps: DefinitionDeps,
        recipes: RecipeReader,
        render: bool = True,
        max_root_rows: int | None = None,
        defer_renders: bool = False,
        reserved: bool = False,
        settled: Mapping[str, str] | None = None,
    ) -> None:
        self._deps = deps
        self._reserved = reserved
        self._recipes = recipes
        self._render = render
        self._max_root_rows = max_root_rows
        self._defer_renders = defer_renders
        # Set while a root resolves with renders deferred, so nothing reads a frame
        # (`_contributing`).
        self._deferring = False
        self._located_rows = 0
        # The stored head each dataset's first root under `latest: "stored"` resolved to, by
        # its served id, or the refusal or pending answer it met, so every root of a dataset
        # reads one version and its check is submitted once.
        self._heads: dict[str, StoredHead | Exception] = {}
        # Whether a newest dataset's head is settled here, and the version each newest dataset
        # reads, by its served id, written once per dataset.
        self._settles = settled is None
        self._versions: dict[str, str] = dict(settled or {})
        # The StatVars with rows in each old-trace dataset version, by (spec id, version).
        self._stat_vars: dict[tuple[str, str], list[str]] = {}

    @property
    def versions(self) -> Mapping[str, str]:
        """The dataset version each newest dataset this source resolved reads, by its served
        id, with every version it was given as `settled`."""
        return dict(self._versions)

    @property
    def code_index(self) -> CodeIndex:
        """The request's code index, which breakdown filter values resolve through."""
        return self._deps.code_index

    def _refuse_rendering_past_bound(self, rows: int) -> None:
        """Refuse a rendering in memory of a stored frame of `rows` rows that would take the
        roots located past `max_root_rows`.

        Raises:
            AnalysisTooLarge: `analysis_root_rows`.
        """
        cap = self._max_root_rows
        held = self._located_rows + rows
        if cap is not None and held > cap:
            raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=held, cap=cap)

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """The version `root` is read at (`RootSource.resolve`). A stated groupby the code
        index cannot serve refuses first (`check_options_supported`), before any version,
        stored rendering or answer is looked up by it. Under `latest: "stored"` the root reads
        its dataset's stored head (`_stored_head`).

        Raises:
            QueryOptionsInvalid: As `check_options_supported` refuses `root`'s rendering.
            RenderNeeded: With `defer_renders`, as `_stored` and `_contributing` say; its
                `read` resolves the root again rendering what it needs.
            HeadsUnsettled: Given `settled`, a newest root's head the records cannot serve.
        """
        try:
            return self._resolve_root(
                root,
                latest=latest,
                trace_id=trace_id,
                path_words=path_words,
                codes=codes,
                defer=self._defer_renders,
            )
        except RenderNeeded as needed:
            needed.read = partial(
                self._resolve_root,
                root,
                latest=latest,
                trace_id=trace_id,
                path_words=path_words,
                codes=codes,
                defer=False,
            )
            raise

    def _resolve_root(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        defer: bool,
    ) -> ResolvedRoot:
        """`resolve`, rendering nothing and reading no frame with `defer`."""
        deferring, self._deferring = self._deferring, defer
        try:
            return self._resolved_root(
                root, latest=latest, trace_id=trace_id, path_words=path_words, codes=codes
            )
        finally:
            self._deferring = deferring

    def _resolved_root(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
    ) -> ResolvedRoot:
        deps = self._deps
        if root.rendering.groupby is not None:
            check_options_supported(
                MintOptions.model_validate(mint_options(root.rendering)),
                code_index=deps.code_index,
            )
        if (
            isinstance(root, DatasetRoot)
            and deps.snapshot_reader.read_version(root.spec_id, root.content_version) is None
        ):
            raise RootNotStored(
                spec_id=root.spec_id,
                content_version=root.content_version,
                reason="no such version is stored",
            )
        if latest == STORED:
            return self._stored_head(root, path_words=path_words, codes=codes, trace_id=trace_id)
        if isinstance(root, SpecRoot) or latest:
            return self._newest(root, path_words=path_words, codes=codes, trace_id=trace_id)
        return self._at_version(
            root, path_words=path_words, codes=codes, trace_id=trace_id, defer=self._deferring
        )

    def _stored_head(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        trace_id: str | None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """`root` read at the version its dataset's stored head names
        (`current.stored_head_version`), in the rendering it names, as a pinned root naming that
        version reads it (`_at_version`), so the two resolve to one record and one version. The
        first root of a dataset reads the head and submits its check, and every later root of
        it reads that version, judged for revocation under the id it posts. A head the rules cannot serve answers pending on its queued
        rebuild, and a check or rebuild that failed for good refuses as a dataset root whose
        queued rebuild failed does (`RefreshRebuildFailed`).

        Raises:
            AnalysisPending: The dataset has no servable head, and its rebuild is queued.
            RefreshRebuildFailed: The head's check or rebuild failed for good.
            SnapshotRevoked: The head's version is taken down.
        """
        served = served_spec(spec_id=root.spec_id, deps=self._deps, trace_id=trace_id)
        head = self._heads.get(served.spec_id)
        if head is None:
            head = self._head_of(served, posted=root.spec_id)
            # A revocation is judged under the id each root posts (`_at_version` judges it for
            # a head read already), so it is never shared with a root posted under another id.
            if not isinstance(head, SnapshotRevoked):
                self._heads[served.spec_id] = head
        if isinstance(head, Exception):
            raise head
        resolved = self._at_version(
            DatasetRoot(
                spec_id=served.spec_id,
                content_version=head.content_version,
                rendering=root.rendering,
            ),
            path_words=path_words,
            codes=codes,
            trace_id=trace_id,
            revoked_under=(root.spec_id,),
            defer=self._deferring,
            unserved=self._deferring,
        )
        return replace(resolved, head=head)

    def _head_of(self, served: StoredDefinition, *, posted: str) -> StoredHead | Exception:
        """The stored head of `served`, read under revocations of `posted`, or the pending
        answer or refusal it meets in its place."""
        try:
            version = stored_head_version(served, deps=self._deps, revoked_under=(posted,))
        except OperationSubmitted as submitted:
            operation = submitted.operation
            if operation.state == "failed":
                return RefreshRebuildFailed(
                    operation_id=operation.id,
                    refusal_code=operation.refusal_code,
                    refusal=operation.refusal,
                )
            return _pending(operation.id)
        except SnapshotRevoked as revoked:
            return revoked
        return StoredHead(
            spec_id=served.spec_id,
            content_version=version.content_version,
            freshness=version.freshness,
        )

    def _at_version(
        self,
        root: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        trace_id: str | None,
        revoked_under: Sequence[str] = (),
        codes: Mapping[str, Sequence[str]] | None = None,
        defer: bool = False,
        unserved: bool = False,
    ) -> ResolvedRoot:
        """The version `root` names, read in the rendering it names, summed as the planner
        implies (`_implied`) from the version's trace. A sum the door refuses reads the
        version unsummed, and the refusal is recorded on the version's records
        (`_record_refusal`); with `defer`, a sum no record names whose refusal is recorded
        reads the version unsummed from them. `revoked_under` is `load_stored`'s, and `defer`
        and `unserved` are `_stored`'s.

        A sum, implied or stated, over a version a party-totals cut minted reads the cut's
        base version with the cut and the sum in one rendering (`_cut_base`), the rendering
        that version's own frame would give, so the sum does not need the cut version's
        file."""
        spec_id, content_version = root.spec_id, root.content_version
        stored = load_stored(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            include_artifacts=False,
            revoked_under=revoked_under,
        )
        options = record_options(mint_options(root.rendering), coverage=stored.coverage)
        groupby = (
            None
            if path_words is None
            else self._implied(
                spec_id,
                content_version,
                stored.trace,
                rows=stored.coverage.rows,
                path_words=path_words,
                codes=codes,
            )
        )
        if (groupby is not None or "groupby" in options) and (
            base := self._cut_base(spec_id, content_version)
        ) is not None:
            rendering = root.rendering.model_copy(update={"without_party_totals": True})
            return self._at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering),
                path_words=path_words,
                trace_id=trace_id,
                revoked_under=revoked_under,
                codes=codes,
                defer=defer,
                unserved=unserved,
            )
        read = partial(
            self._stored,
            root,
            stored,
            trace_id=trace_id,
            revoked_under=revoked_under,
            defer=defer,
            unserved=unserved,
        )
        if groupby is None:
            return read(options=options)
        summed = {**options, "groupby": groupby}
        try:
            return read(options=summed)
        except RenderNeeded:
            # No record names the sum: one the door refused on an earlier read is read
            # unsummed from the records that read wrote, with no fold.
            sum_refused = self._recorded_refusal(spec_id, content_version, summed)
            if sum_refused is None:
                raise
        except RollupNotSummableError as refused:
            sum_refused = _sum_refused(refused)
            self._record_refusal(spec_id, content_version, summed, sum_refused)
        _log_sum_refused(
            spec_id=spec_id, content_version=content_version, by=groupby, refused=sum_refused
        )
        return replace(read(options=options), sum_refused=sum_refused)

    def _refusal_key(self, options: Mapping[str, Any]) -> tuple[str, str]:
        """The `options_key` and `rendered_under` a refused sum of `options` is recorded
        under: the options' RFC 8785 JSON, and the serving code index and render format
        (`versions.rendering_stamp`), which the summable axes follow."""
        return (
            rfc8785.dumps(dict(options)).decode(),
            rendering_stamp(self._deps.code_index.stamp.content_hash),
        )

    def _recorded_refusal(
        self, spec_id: str, content_version: str, options: Mapping[str, Any]
    ) -> dict[str, str] | None:
        """The `rollup_not_summable` an earlier read of the version `content_version` with
        `options` met under the serving stamp, as its records hold it, else `None`. It is read
        only once no record names the sum (`RenderNeeded`), so a recorded sum costs no read."""
        lister = self._deps.version_lister
        if lister is None:
            return None
        options_key, rendered_under = self._refusal_key(options)
        return lister.read_sum_refused(
            spec_id, content_version, options_key=options_key, rendered_under=rendered_under
        )

    def _record_refusal(
        self,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        refused: Mapping[str, str],
    ) -> None:
        """Record on the version's records that its read with `options` met `refused`, so a
        later root resolving with renders deferred reads it unsummed with no fold. A
        verification (`render` false) writes nothing."""
        lister = self._deps.version_lister
        if lister is None or not self._render:
            return
        options_key, rendered_under = self._refusal_key(options)
        lister.record_sum_refused(
            spec_id,
            content_version,
            options_key=options_key,
            rendered_under=rendered_under,
            refused=refused,
            recorded_at=self._deps.now(),
        )

    def _cut_base(self, spec_id: str, content_version: str) -> str | None:
        """The base version of `content_version` when a party-totals cut minted it (its record
        names a base and `frame_summed` false), else `None`."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or version.base_content_version is None:
            return None
        return version.base_content_version if version.frame_summed is False else None

    def _implied(
        self,
        spec_id: str,
        content_version: str,
        trace: Mapping[str, Any],
        *,
        rows: int,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> dict[str, Any] | None:
        """The groupby the planner implies for a root of the version `content_version`, whose
        trace is `trace` and which records `rows` rows, read under `path_words` with the
        selection `codes` (`implied_groupby`), or `None` for a root it implies none for."""
        if path_words is None:
            return None
        return implied_groupby(
            self._contributing(spec_id, content_version, trace, rows=rows),
            path_words=path_words,
            code_index=self._deps.code_index,
            codes=codes,
        )

    def _contributing(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any], *, rows: int
    ) -> list[str]:
        """The StatVars with data in the dataset version `content_version`, as bare dcids:
        those its `trace` counts observations for (`summed_refs`), or, for a trace that counts
        none, as a version minted before traces counted them records, those an earlier read
        recorded on the version's records, else the distinct `stat_var` cells of the version's
        stored frame (`_stored_stat_vars`), read once per version and recorded. A root
        resolving with renders deferred reads no frame: with none recorded it makes the
        refusal the frame's records decide (`_stat_vars_frame`) and raises `RenderNeeded`
        naming `rows`, the most rows the root reads, and is resolved where it may read one.

        Raises:
            RenderNeeded: The trace counts none and no read recorded them, while renders are
                deferred.
            OverCeilingError: As `_stat_vars_frame`.
        """
        if _counts_recorded(trace):
            return summed_refs(trace)
        key = (spec_id, content_version)
        if key in self._stat_vars:
            return self._stat_vars[key]
        lister = self._deps.version_lister
        recorded = None if lister is None else lister.read_frame_stat_vars(spec_id, content_version)
        if recorded is None and self._deferring:
            self._stat_vars_frame(spec_id, content_version)
            raise RenderNeeded(spec_id=spec_id, content_version=content_version, rows=rows)
        if recorded is None:
            recorded = self._stored_stat_vars(spec_id, content_version, trace)
        self._stat_vars[key] = recorded
        return recorded

    def _stat_vars_frame(self, spec_id: str, content_version: str) -> StoredArtifactLocation | None:
        """The servable stored frame of `content_version` its StatVars are read from, `None`
        when it has none, with a frame1 document past its decode bound refused on its recorded
        size (`refuse_frame1_past_decode_bound`), as the sum's fold would refuse it.

        Raises:
            OverCeilingError: `bytes`, for a frame1 document past its bound.
        """
        locations = self._deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
        location = servable_frame_location(locations, now=self._deps.now())
        if location is not None:
            refuse_frame1_past_decode_bound(
                location, fold_max_rows=self._deps.settings.groupby_fold_max_rows
            )
        return location

    def _stored_stat_vars(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any]
    ) -> list[str]:
        """The distinct `stat_var` cells of the stored frame of `content_version`, under the
        bounds of the sum that reads the same frame: a frame1 document past its decode bound
        refuses on its recorded size (`_stat_vars_frame`), and a canonical frame of more rows
        than `groupby_fold_max_rows` refuses on its Parquet row count
        (`refuse_past_fold_ceiling`), before any cell is decoded, as the sum's fold would. The
        frame is fetched and read inside a ledger reservation of the flat charge, the caller's
        when `reserved` (`_distinct_stat_vars`), and a canonical frame is read for its
        `stat_var` column alone. The cells read are recorded on the version's records
        (`VersionLister.record_frame_stat_vars`), except by a verification (`render` false).
        A version with no servable stored frame, or whose file is gone, names every StatVar its
        trace resolved, recording nothing: the read that needs the frame then refuses as
        `RootExpired`.

        Raises:
            OverCeilingError: `bytes`, for a frame1 document past its bound, or `rows`, for a
                canonical frame past the fold's.
            MintBackpressure, MintBackgroundDeclined: The reservation could not be taken
                (`admission.bounded_materialise_slot`).
        """
        resolved = [
            str(entry["ref"]).removeprefix(_DCID) for entry in trace.get("resolved_stat_vars") or ()
        ]
        location = self._stat_vars_frame(spec_id, content_version)
        if location is None:
            return resolved
        deps = self._deps
        fold_max_rows = deps.settings.groupby_fold_max_rows
        slot = (
            nullcontext()
            if self._reserved
            else bounded_materialise_slot(
                deps.materialise_ledger,
                charge=Charge.flat,
                wait_seconds=deps.settings.materialise_wait_seconds,
                deadline=deps.deadline,
            )
        )
        with slot:
            cells = _distinct_stat_vars(
                location, artifact_store=deps.artifact_store, fold_max_rows=fold_max_rows
            )
        if cells is None:
            return resolved
        stat_vars = sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})
        lister = deps.version_lister
        if lister is not None and self._render:
            lister.record_frame_stat_vars(
                spec_id, content_version, stat_vars=stat_vars, recorded_at=deps.now()
            )
        return stat_vars

    def _newest(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        trace_id: str | None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """`root` read at the version its dataset's newest version names (`_newest_version`),
        in the rendering it names, as a pinned root naming that version is read
        (`_at_version`), its revocations judged under the id it posts."""
        served = served_spec(spec_id=root.spec_id, deps=self._deps, trace_id=trace_id)
        version = self._newest_version(served, posted=root.spec_id, trace_id=trace_id)
        return self._at_version(
            DatasetRoot(spec_id=served.spec_id, content_version=version, rendering=root.rendering),
            path_words=path_words,
            codes=codes,
            trace_id=trace_id,
            revoked_under=(root.spec_id,),
            defer=self._deferring,
        )

    def _newest_version(
        self, served: StoredDefinition, *, posted: str, trace_id: str | None
    ) -> str:
        """The dataset version every newest root of `served` in this request reads: the one
        `settled` or an earlier root named, else the one its head's records serve
        (`current.fresh_head_version`), else the one a settle here reads (`settle_head`).

        Raises:
            HeadsUnsettled: Given `settled`, the head's records cannot serve it.
            AnalysisPending: The settle's rebuild runs past the inline budget.
            RefreshRebuildFailed: The rebuild failed and will not be retried.
        """
        version = self._versions.get(served.spec_id)
        if version is None:
            version = fresh_head_version(served, deps=self._deps)
        if version is None and not self._settles:
            raise HeadsUnsettled({served.spec_id: posted})
        if version is None:
            version = _settled(served, deps=self._deps, trace_id=trace_id)
        self._versions[served.spec_id] = version
        return version

    def _stored(
        self,
        root: DatasetRoot,
        stored: Manifest,
        *,
        options: Mapping[str, Any],
        trace_id: str | None,
        revoked_under: Sequence[str] = (),
        defer: bool = False,
        unserved: bool = False,
    ) -> ResolvedRoot:
        """The version `root` names, whose manifest is `stored`, read with `options`: its
        stored frame, or the rendering those options make of it. With `defer` nothing renders:
        a rendering the records serve answers as it does without, and an unminted rendering
        they do not serve resolves to the version `root` names and renders at `locate`
        (`_deferred`). A minting rendering (a sum or a party-totals cut) they do not serve
        raises `RenderNeeded`, so the root is keyed on the version its render makes. With
        `unserved` as well, for a root under `latest: "stored"`, a minting the records name
        whose stored frame or file is not served resolves to the version they name and renders
        at `locate` instead.

        A sum the door refuses (`rollup_not_summable`) records no version: the read that
        folds it records the refusal on the version's records, and a later root implying it
        that defers renders reads it unsummed from them with no fold (`_at_version`). A
        verification (`render` false) makes the refusals an in-memory rendering's records
        decide before it defers one (`_refuse_unstored`). A source that defers renders leaves
        the root-row bound of an in-memory rendering to its caller, which sums the rows the
        records name before any frame is read (`analysis._staged_roots`).

        Raises:
            RenderNeeded: With `defer`, a minting rendering the records do not serve.
        """
        deps = self._deps
        spec_id, content_version = root.spec_id, root.content_version
        manifest = stored
        if options.keys() - _BASE_OPTIONS.keys():
            mint = MintOptions.model_validate(options)
            coverage_snapshot = deps.coverage.snapshot()
            recorded = self._recorded_rendering(
                spec_id,
                content_version,
                mint,
                base=lambda: stored,
                revoked_under=revoked_under,
                unserved=unserved,
            )
            if isinstance(recorded, _Unserved):
                return self._deferred(
                    root,
                    stored,
                    options=options,
                    content_version=recorded.content_version,
                    revoked_under=revoked_under,
                )
            rendered = recorded
            if rendered is None:
                rendered = head_rendering(
                    subject_id=spec_id,
                    content_version=content_version,
                    deps=deps,
                    options=mint,
                    trace_id=trace_id,
                    coverage_snapshot=coverage_snapshot,
                    render=self._render and not defer,
                    revoked_under=revoked_under,
                )
                self._mark_read(spec_id, content_version, rendered)
            if rendered is None and defer:
                if not self._render:
                    self._refuse_unstored(spec_id, content_version, mint, stored)
                if mint.groupby is not None or mint.without_party_totals:
                    raise RenderNeeded(
                        spec_id=spec_id,
                        content_version=content_version,
                        rows=stored.coverage.rows,
                        options=options,
                    )
                return self._deferred(
                    root,
                    stored,
                    options=options,
                    content_version=content_version,
                    revoked_under=revoked_under,
                )
            if rendered is None and not self._render:
                if not self._defer_renders:
                    self._refuse_rendering_past_bound(stored.coverage.rows)
                unstored = render_unstored(
                    subject_id=spec_id,
                    content_version=content_version,
                    options=mint,
                    manifest=stored,
                    deps=deps,
                    coverage_snapshot=coverage_snapshot,
                    reserved=self._reserved,
                )
                if unstored is not None:
                    return self._unstored(
                        spec_id=spec_id,
                        content_version=content_version,
                        options=options,
                        unstored=unstored,
                        stored=stored,
                    )
            if rendered is None or _data_artifact(rendered) is None:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason="its stored frame has expired, so its rendering cannot be made",
                )
            manifest = rendered
        # A groupby sum or a party-totals cut that changed the frame answers its own version,
        # made from the version the root names.
        return self._resolved(
            spec_id=spec_id,
            content_version=manifest.content_version,
            options=options,
            manifest=manifest,
            base=content_version if manifest.content_version != content_version else None,
        )

    def _refuse_unstored(
        self, spec_id: str, content_version: str, options: MintOptions, stored: Manifest
    ) -> None:
        """Make the refusals the records decide for an in-memory rendering of `options` from
        the version `content_version`, whose manifest is `stored`, before it is deferred: the
        render plan's and the decode bound (`current.plan_unstored`), and an expired stored
        frame. The root-row bound is the caller's (`analysis._staged_roots`).

        Raises:
            RootExpired: The version's stored frame cannot make the rendering.
            OverCeilingError, StoredTraceMissingResolvedStatVars: As `plan_unstored`.
        """
        planned = plan_unstored(
            subject_id=spec_id,
            content_version=content_version,
            options=options,
            manifest=stored,
            deps=self._deps,
        )
        if planned is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
            )

    def _deferred(
        self,
        root: DatasetRoot,
        stored: Manifest,
        *,
        options: Mapping[str, Any],
        content_version: str,
        revoked_under: Sequence[str],
    ) -> ResolvedRoot:
        """The root `root` reads with `options`, the version `content_version` its records
        name (the version `root` names, or the version a minting recorded from it), resolved
        from that version's record with no file read and rendered at `locate`. A file of
        party-kind cells is named by the stamp a render under the serving code index writes
        (`versions.enrichment_stamp` over the version's roles), the stamp a read of the
        rendered file names."""
        spec_id = root.spec_id
        manifest = (
            stored
            if content_version == root.content_version
            else load_stored(
                subject_id=spec_id,
                content_version=content_version,
                deps=self._deps,
                include_artifacts=False,
                revoked_under=revoked_under,
            )
        )
        stamp = enrichment_stamp(
            options,
            role_columns=coverage_roles(manifest.coverage),
            enrichment_digest=self._deps.code_index.enrichment_digest,
        )
        resolved = self._resolved(
            spec_id=spec_id,
            content_version=content_version,
            options=options,
            manifest=manifest,
            base=root.content_version if content_version != root.content_version else None,
            stamp=stamp,
        )
        return replace(
            resolved,
            source=_Deferred(root=root, options=dict(options), revoked_under=tuple(revoked_under)),
        )

    def _recorded_rendering(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        *,
        base: Callable[[], Manifest],
        revoked_under: Sequence[str],
        unserved: bool = False,
    ) -> Manifest | _Unserved | None:
        """The stored version an earlier read made of the dataset version `content_version`
        with the minting options of `options`, a `groupby` sum or a party-totals cut, for an
        analysis root read in that rendering (`_stored`). It is the newest
        version a link of that minting records as rendered from `content_version` under the
        serving code index and render format (`versions.rendering_stamp`,
        `recorded_rendering.mintings_rendered_under`), listing the file of
        the rendering. `None` for a rendering that mints nothing, when no version is recorded
        so, and when the newest one cannot serve: its stored frame file is not servable, it or
        its recorded base is revoked under `revoked_under`, or it links no file of the
        rendering. The caller then renders, and an older recorded version never answers in
        place of the newest. With `unserved`, a newest version that is recorded and not revoked
        but whose stored frame or file is not served answers `_Unserved`, its version, for a
        caller that renders it later (`_deferred`), unless a file linked under it, served or
        past retention, was written in an earlier render format (`_holds_earlier_format`).

        `base` reads the dataset version `content_version` with its revocation checked under
        `revoked_under`, so a revoked dataset version answers nothing here even when the
        recorded version's record names another base. Its coverage resolves a default
        enrichment, as the render does (`current.head_rendering`). A request repeated thereby
        reads its stored answer with no render.

        Raises:
            SnapshotRevoked: `base` found the dataset version revoked.
        """
        deps = self._deps
        lister = deps.version_lister
        minting = MintingOptions(
            groupby=options.groupby, without_party_totals=options.without_party_totals
        )
        if lister is None or (minting.groupby is None and not minting.without_party_totals):
            return None
        stamp = rendering_stamp(deps.code_index.stamp.content_hash)
        recorded = next(
            (
                version
                for version in lister.list_head_versions(
                    spec_id, head_content_version=content_version
                )
                if minting
                in mintings_rendered_under(
                    version, head_content_version=content_version, code_index_stamp=stamp
                )
            ),
            None,
        )
        if recorded is None:
            return None
        keys = resolved_rendering_keys(
            options, site=deps.settings.site, enrichment_digest=deps.code_index.enrichment_digest
        )(base())
        now = deps.now()
        with phase("snapshot_state"):
            try:
                stored = read_servable_version(
                    deps.snapshot_reader,
                    subject_id=spec_id,
                    content_version=recorded.content_version,
                    now=now,
                    revoked_under=revoked_under,
                )
            except SnapshotRevoked:
                return None
        # A version an earlier render format wrote renders another version now, so only a
        # version of the serving format is read before its rendering is made again. Its files
        # past retention say so as well as the ones still served.
        unserved = unserved and not _holds_earlier_format(
            [*stored.servable, *stored.aged_out],
            enrichment_digest=deps.code_index.enrichment_digest,
        )
        frame = servable_frame_location(stored.servable, now=now)
        if frame is None:
            return self._unserved(spec_id, content_version, recorded, keys) if unserved else None
        manifest = servable_snapshot_manifest(
            stored,
            id=spec_id,
            content_version=recorded.content_version,
            now=now,
            settings=deps.settings,
            rendering_keys=lambda _: keys,
            enrichment_digest=deps.code_index.enrichment_digest,
        )
        artifact = _data_artifact(manifest)
        if artifact is None:
            # The frame is served though the rendering's file is not, so the frame a later
            # render reads is renewed as a served rendering's is.
            self._renew_expiring(spec_id, recorded.content_version, frame)
            return self._unserved(spec_id, content_version, recorded, keys) if unserved else None
        last_read = next(
            (
                link.read_at.get(content_version)
                for link in recorded.links
                if dict(link.rendering) == dict(artifact.rendering)
            ),
            None,
        )
        if not read_recently(last_read, now=now):
            self._mark_read(spec_id, content_version, manifest)
        self._renew_expiring(
            spec_id,
            recorded.content_version,
            frame,
            *(loc for loc in stored.servable if dict(loc.rendering) == dict(artifact.rendering)),
        )
        return manifest

    def _unserved(
        self,
        spec_id: str,
        content_version: str,
        recorded: HeadVersion,
        keys: Sequence[str],
    ) -> _Unserved:
        """`recorded`, whose rendering keyed by `keys` is not served, as `_Unserved`, its read
        from `content_version` recorded from the links in hand
        (`render_ahead.mark_recorded_read`), so render ahead keeps rendering what stored
        answers still read."""
        lister = self._deps.version_lister
        if lister is not None and self._render:
            mark_recorded_read(
                lister,
                subject_id=spec_id,
                recorded=recorded,
                head_content_version=content_version,
                rendering_keys=keys,
                enrichment_digest=self._deps.code_index.enrichment_digest,
                now=self._deps.now(),
            )
        return _Unserved(recorded.content_version)

    def _renew_expiring(
        self, spec_id: str, content_version: str, *locations: StoredArtifactLocation
    ) -> None:
        """Queue the renewal of each of `locations`, linked under `{spec_id, content_version}`,
        whose working-tier retention ends within the renewal margin
        (`operations.renewal.renew_if_expiring`). A verification (`render` false) queues
        nothing."""
        if not self._render:
            return
        for location in locations:
            renew_if_expiring(
                self._deps, location, subject_id=spec_id, content_version=content_version
            )

    def _mark_read(self, spec_id: str, content_version: str, manifest: Manifest | None) -> None:
        """Record a read of the rendering `manifest` lists as made from the dataset version
        `content_version`, which a render ahead reads (`render_ahead.mark_root_read`). A
        rendering that minted no version of its own, and none at all, record nothing, and a
        verification (`render` false) writes nothing."""
        lister = self._deps.version_lister
        if lister is None or manifest is None or not self._render:
            return
        mark_root_read(
            lister,
            subject_id=spec_id,
            head_content_version=content_version,
            manifest=manifest,
            enrichment_digest=self._deps.code_index.enrichment_digest,
            now=self._deps.now(),
        )

    def _resolved(
        self,
        *,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        manifest: Manifest,
        base: str | None = None,
        stamp: str | None = None,
    ) -> ResolvedRoot:
        """The root `manifest`, the version `content_version`, read with `options`. A groupby's
        version names `base`, the dataset version it was made from, else its record's base.
        `stamp` names a file `manifest` does not list (`_root`)."""
        artifact = _data_artifact(manifest) if options.get("columns") else None
        root = _root(
            spec_id=spec_id,
            content_version=content_version,
            options=options,
            artifact=artifact,
            rows=manifest.coverage.rows,
            source=None if artifact is None else _FrameLayoutFile(artifact),
            stamp=stamp,
        )
        if "groupby" not in options:
            return root
        # A groupby answers a version of its own, which names the dataset version it sums
        # (`_listed_base`).
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        base = (
            base
            or (version.base_content_version if version is not None else None)
            or content_version
        )
        root = replace(root, base_content_version=_listed_base(options, base))
        rendered = _rendered_count(manifest)
        if rendered is not None:
            # A stored warning is a collapse's from before re-keys, so it summed.
            count = summed_count(version, rendered=rendered, contributors=0)
        else:
            contributors = self._selected(
                self._contributing(spec_id, base, manifest.trace, rows=manifest.coverage.rows),
                options["groupby"],
            )
            count = summed_count(
                version,
                rendered=None,
                contributors=len(contributors),
                adds=self._adds(contributors, options["groupby"], manifest.trace),
            )
        return _with_summed(
            root, count, self._selected(summed_refs(manifest.trace), options["groupby"])
        )

    def _selected(self, contributors: Sequence[str], groupby: Mapping[str, Any]) -> list[str]:
        """`contributors` that `groupby` sums: those its `codes` selection keeps after its
        `levels` roll-up (`selected_contributors`), every one with no selection."""
        return selected_contributors(
            contributors,
            index=self._deps.code_index,
            codes=groupby.get("codes"),
            levels=groupby.get("levels"),
        )

    def _adds(
        self, contributors: Sequence[str], groupby: Mapping[str, Any], trace: Mapping[str, Any]
    ) -> bool:
        """Whether `groupby` adds `contributors`, bare dcids, together (`adds_stat_vars`), on
        the summable axes its `by` keeps, read with the composite the version's `trace` names
        as its provenance (`_trace_composite`). A stacked composite's component sum is not
        told apart here; its components share their kept codes, so they add. A spliced
        composite's components are keyed apart, so its splice adds nothing."""
        index = self._deps.code_index
        by = groupby.get("by") or ()
        kept = sorted(summable_axes(index.declarations) & frozenset(by))
        return adds_stat_vars(
            contributors,
            index=index,
            kept=kept,
            levels=dict(groupby.get("levels") or {}),
            components=False,
            composite=_trace_composite(index, trace),
        )

    def _unstored(
        self,
        *,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        unstored: UnstoredRendering,
        stored: Manifest,
    ) -> ResolvedRoot:
        """The root `unstored`, a rendering of the version `content_version` whose manifest is
        `stored`, renders: read from its frame-layout bytes when the root names `columns`, else
        from the derived version's canonical frame it made, else, when the rendering answers
        the version read, from that version's stored frame (`locate`). A groupby names the
        StatVars it summed as a stored rendering does (`stat_vars_summed`)."""
        columns = bool(options.get("columns"))
        source: _Handle | None
        if columns:
            source = _UnstoredFrameLayout(unstored.data)
        elif unstored.frame is not None:
            source = _UnstoredFrame(unstored.frame)
        else:
            source = None
        root = _root(
            spec_id=spec_id,
            content_version=unstored.content_version,
            options=options,
            artifact=unstored.artifact if columns else None,
            rows=unstored.rows,
            source=source,
            base_content_version=_listed_base(options, content_version),
        )
        if "groupby" not in options or unstored.content_version == content_version:
            return root
        contributors = self._selected(
            self._contributing(spec_id, content_version, stored.trace, rows=unstored.rows),
            options["groupby"],
        )
        count = summed_count(
            None,
            rendered=None,
            contributors=len(contributors),
            adds=self._adds(contributors, options["groupby"], stored.trace),
        )
        return _with_summed(
            root, count, self._selected(summed_refs(stored.trace), options["groupby"])
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root`, with the version's servable stored frame located when `read` reads it, and a
        frame1 document past `render.frame1_decode_max_bytes` refused on its recorded size. A
        root read from its frame-layout file returns as it is. A root resolved from records
        (`_Deferred`) renders here, or, for a verification (`render` false), returns as it is
        and renders in memory when it is read.

        Raises:
            RootExpired: The version has no servable stored frame.
            OverCeilingError: `bytes`, for a frame1 document past the bound.
        """
        located = self._located(root)
        self._located_rows += located.rows or 0
        return located

    def _rendered(self, root: ResolvedRoot, deferred: _Deferred) -> ResolvedRoot:
        """`root`, resolved from records (`_deferred`), with its rendering made now and read
        through it, as a pinned root naming the same version renders it.

        Raises:
            RootExpired: The render names another frame than `root` was keyed on.
        """
        named = deferred.root
        stored = load_stored(
            subject_id=named.spec_id,
            content_version=named.content_version,
            deps=self._deps,
            include_artifacts=False,
            revoked_under=deferred.revoked_under,
        )
        rendered = self._stored(
            named,
            stored,
            options=deferred.options,
            trace_id=None,
            revoked_under=deferred.revoked_under,
        )
        if rendered.frame != root.frame:
            raise RootExpired(
                spec_id=root.dataset.spec_id,
                content_version=root.dataset.content_version,
                reason="its rendering now makes another frame than the one it was read as",
            )
        return replace(root, source=rendered.source)

    def _located(self, root: ResolvedRoot) -> LocatedRoot:
        if isinstance(root.source, _Deferred) and not self._render:
            # A verification renders in memory when it reads the root, under its reservation;
            # resolving it made the refusals the records decide (`_refuse_unstored`).
            return LocatedRoot.of(root)
        if isinstance(root.source, _Deferred):
            root = self._rendered(root, root.source)
        if isinstance(root.source, _Handle):
            return LocatedRoot.of(root)
        spec_id, content_version = root.dataset.spec_id, root.dataset.content_version
        locations = self._deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
        location = servable_frame_location(locations, now=self._deps.now())
        if location is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired",
            )
        refuse_frame1_past_decode_bound(
            location, fold_max_rows=self._deps.settings.groupby_fold_max_rows
        )
        return LocatedRoot.of(replace(root, source=_LocatedFrame(location)))

    def read(self, root: LocatedRoot) -> Frame:
        """The frame of `root` as `locate` returned it.

        Raises:
            RootExpired: Its file or stored frame is gone.
            TypeError: `root` is not located.
        """
        handle = root.source
        if isinstance(handle, _Deferred) and not self._render:
            # The verification bounded the root's rows before its reservation.
            return self.read(self._located(self._rendered(root, handle)))
        if not isinstance(handle, _Handle):
            raise TypeError(f"a root is read only once `locate` locates it, not from {handle!r}")
        if isinstance(handle, _UnstoredFrameLayout):
            return frame_from_frame_layout(handle.data)
        if isinstance(handle, _UnstoredFrame):
            file = handle.file
            return read_stored_frame(file.data, media_type=file.media_type, digest=file.digest)
        store = self._deps.artifact_store
        spec_id, content_version = root.dataset.spec_id, root.dataset.content_version
        if isinstance(handle, _FrameLayoutFile):
            try:
                data = store.get(
                    artifact_digest=handle.artifact.artifact_digest, tier=Tier(handle.artifact.tier)
                )
            except ArtifactNotFoundError:
                raise RootExpired(
                    spec_id=spec_id, content_version=content_version, reason="its file is gone"
                ) from None
            return frame_from_frame_layout(data)
        location = handle.location
        try:
            data = store.get(artifact_digest=location.artifact_digest, tier=Tier(location.tier))
        except ArtifactNotFoundError:
            raise RootExpired(
                spec_id=spec_id, content_version=content_version, reason="its stored frame is gone"
            ) from None
        return read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        )

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        record = self._recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        return None if record is None else record.body

    def dataset_root(self, record: Mapping[str, Any]) -> DatasetRoot:
        return recorded_dataset_root(record)


def newest_spec_version(
    spec_id: str, *, deps: DefinitionDeps, recipes: RecipeReader, trace_id: str | None
) -> FrameRef:
    """The dataset version a Spec root `{spec_id}` reads, in its default rendering, named by the
    served id it is recorded under. A bare `spec_id` read by the Presentation frames door, a
    component create or an export resolves through this.

    Raises:
        AnalysisPending: The version is building.
        Exception: Any refusal of the serve, as `LiveRootSource.resolve` raises it.
    """
    root = LiveRootSource(deps=deps, recipes=recipes).resolve(
        SpecRoot(spec_id=spec_id), latest=False, trace_id=trace_id
    )
    return root.dataset


def _settled(served: StoredDefinition, *, deps: DefinitionDeps, trace_id: str | None) -> str:
    """The dataset version a newest root of `served` reads once its head is settled
    (`doors.definition.settle_head`).

    Raises:
        AnalysisPending: The rebuild runs past the inline budget, naming its operation.
        RefreshRebuildFailed: The rebuild failed and will not be retried.
    """
    try:
        return settle_head(stored=served, deps=deps, trace_id=trace_id)
    except OperationSubmitted as submitted:
        operation = submitted.operation
        if operation.state == "failed":
            raise RefreshRebuildFailed(
                operation_id=operation.id,
                refusal_code=operation.refusal_code,
                refusal=operation.refusal,
            ) from None
        raise _pending(operation.id) from None


def settle_heads(
    heads: Mapping[str, str], *, deps: DefinitionDeps, trace_id: str | None
) -> dict[str, str]:
    """The dataset version each newest dataset `heads` names reads, each head settled in turn
    (`_settled`), for a request keyed by a source given `settled` (`HeadsUnsettled`). `heads`
    maps each served id to an id a root posted it under. The posted id is resolved again here,
    and each version is filed under the served id that resolution names, the definition it
    settled, so a registry change since keying files no version under a definition it was
    not read from. Every head is settled before a pending one answers, so one pending answer
    names every rebuild the request waits on.

    Raises:
        AnalysisPending: A rebuild runs past the inline budget, every such rebuild named.
        RefreshRebuildFailed: A rebuild failed and will not be retried.
        As `served_spec` and `settle_head`.
    """
    settled: dict[str, str] = {}
    pending: list[AnalysisPending] = []
    for posted in heads.values():
        served = served_spec(spec_id=posted, deps=deps, trace_id=trace_id)
        try:
            settled[served.spec_id] = _settled(served, deps=deps, trace_id=trace_id)
        except AnalysisPending as waiting:
            pending.append(waiting)
    if pending:
        raise AnalysisPending(
            operations=list(
                dict.fromkeys(operation for waiting in pending for operation in waiting.operations)
            ),
            retry_after_s=max(waiting.retry_after_s for waiting in pending),
        )
    return settled


def _pending(operation_id: str) -> AnalysisPending:
    return AnalysisPending(
        operations=(operation_id,), retry_after_s=OPERATION_SUBMIT_RETRY_AFTER_MS / 1000
    )


__all__ = [
    "KIND_COLUMNS",
    "LiveRootSource",
    "frame_from_frame_layout",
    "frame_ref_for",
    "mint_options",
    "newest_spec_version",
    "record_options",
    "requests_kinds",
    "settle_heads",
]
