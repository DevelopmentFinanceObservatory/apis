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
under (`versions.RENDER_FORMAT`), and for a sum from the rule that added it
(`versions.SUM_RULE`), so two renderings of one version are two frames.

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
`rollup_not_summable` the root is read unsummed and records the refusal
(`ResolvedRoot.sum_refused`), and a source that renders logs one
`datasets_analysis_root_sum_refused` line when it locates the root. A root whose groupby summed
StatVars names them (`ResolvedRoot.stat_vars_summed`). The first read that folds a refused sum
records it on the version's records (`VersionLister.record_sum_refused`), keyed by the root's
mint options, the code index and render format it was folded under, the version of the fold
(`materialise.reshape.SUM_FOLD_VERSION`) and the measurement-method classification the fold
reads (`materialise.method_status.method_status_classes_digest`), and the first read that
counts the StatVars of a version whose trace counts no observations from its stored frame
records them (`VersionLister.record_frame_stat_vars`). Every later read, in every mode, takes
those StatVars from the records, reading no frame, and reads a recorded refusal before any
rendering is made or sum folded, so the root is read unsummed with no fold. A version read
before either was recorded has it recorded by its first read on an analysis thread.

A Spec root, and a dataset root under `latest`, reads its dataset's newest version, one per
dataset in a request whatever its rendering, and is then read as a dataset root naming that
version is (`_at_version`), so the two key alike. A head confirmed inside the recheck window
whose stored frame is servable and whose year coverage is counted names that version from its
records (`current.fresh_head_version`). Any other head is settled (`settle_heads`): judged as
the definition door judges it and rebuilt when stale, inline within the sync budget for the
first `analysis_settle_inline_rebuilds` stale heads of a request, while any other rebuild
answers `AnalysisPending` naming its operation and one that failed and will not be retried
refuses as the refresh door refuses it (`RefreshRebuildFailed`). A source given
`settled` versions settles no head: a dataset neither names nor its records serve raises
`HeadsUnsettled`, so the door settles every such head in one job and keys the request again.
Any other source settles a head on its own thread. `newest_spec_version` names the dataset
version a Spec root reads. A newest root whose version links a servable stored frame whose
bytes are gone cannot be read or rendered until the head rebuilds. A source that settles heads
settles that head once more itself, the frame named unusable, when a render meets the gone
bytes while the root resolves or is located, and reads the version again once the rebuild
stores its frame; a rebuild that names another version answers pending, so a retry keys the
request on it (`LiveRootSource._settle_unreadable_head`). A source given `settled`, and a read
inside a run's reservation, where a rebuild would reserve inside it, refuse
`HeadFrameUnreadable` naming the frame, for a door that settles the head again.

Under `latest: "stored"` a Spec or dataset root reads the version its dataset's stored head
names, judged by the rules of the head GET from records alone (`current.stored_head_version`), and
is then read as a dataset root naming that version is (`LiveRootSource._stored_head`), so both
key alike. Every root of one dataset reads that one version, and the head's check is submitted
once.

Every root resolves in one step from records (`LiveRootSource._resolution`), whatever the
source's mode, to the version it reads, the options it is read with and its StatVars, and to
what the records leave open: nothing, a rendering of a version they name, a sum or cut whose
version its render makes, or StatVars only the version's stored frame names. The mode decides
only where that is carried out (`LiveRootSource._carried_out`). A rendering of a version the
records name, an unminted rendering whose file is not served, its party-kind file named by the
stamp a render now writes, or under `latest: "stored"` a recorded sum or cut whose file is not
served, renders when the root is located (`_Deferred`). With `defer_renders` a sum or cut whose
version its render makes raises `RenderNeeded` and StatVars only the frame names raise
`StatVarsNeeded`, so the root is keyed where it may render or read a frame. A verification
plans every rendering it makes in memory from records, and makes it from that plan where it
resolves the `RenderNeeded`, under its reservation (`analysis._made_in_memory`).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property, partial
from typing import Any, Literal, cast

import rfc8785
from dfo_frame_grammar import (
    Frame,
)
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
)

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactNotFoundError
from code_index.query import CodeIndex
from code_index.types import CompositeDeclaration, summable_axes
from dataset_store.snapshot import (
    ManifestFacts,
    ServableVersion,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    read_servable_version,
)
from datasets_api import pricing
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    STAT_VAR_PREFIX,
    STAT_VAR_WORD,
    STORED,
    AnalysisPending,
    DatasetRoot,
    HeadFrameUnreadable,
    HeadsUnsettled,
    Latest,
    LocatedRoot,
    PinnedFileReplaced,
    PinnedRootRevoked,
    RenderNeeded,
    ResolvedRoot,
    RootExpired,
    RootNotStored,
    RootPin,
    SpecRoot,
    StatVarsNeeded,
    StoredHead,
)
from datasets_api.current import (
    DefinitionDeps,
    UnstoredFile,
    UnstoredPlan,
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
from datasets_api.doors.definition import JudgedHead, judge_head, served_spec, settle_head
from datasets_api.doors.refresh import RefreshRebuildFailed
from datasets_api.doors.snapshot import servable_snapshot_manifest
from datasets_api.frame_layout import frame_from_frame_layout
from datasets_api.groupby import (
    adds_stat_vars,
    latest_window_spans_years,
    recorded_stat_var_bound,
    refuse_stored_mixed_latest_sum,
    selected_contributors,
)
from datasets_api.manifest import provenance_refs_of, source_refs_of, stored_output_profile
from datasets_api.manifest_models import (
    ArtifactEntryModel,
    CoverageModel,
    FactsKey,
    Manifest,
    MoveFactsModel,
    WarningModel,
    facts_row_under,
    linked_move_facts,
)
from datasets_api.mint_models import MintOptions
from datasets_api.move_facts import stored_judged
from datasets_api.operations.move_facts_refill import queue_served_refills, refill_due
from datasets_api.operations.renewal import renew_if_expiring
from datasets_api.operations.submit import OPERATION_SUBMIT_RETRY_AFTER_MS, OperationSubmitted
from datasets_api.recipe_store import RecipeReader
from datasets_api.recorded_rendering import (
    MintingOptions,
    mintings_rendered_under,
    refuse_summed_version,
)
from datasets_api.render import (
    check_options_supported,
    is_statistics_rendering,
    refuse_frame1_past_decode_bound,
    refuse_past_fold_ceiling,
    resolved_rendering_keys,
    servable_frame_location,
    states_move_facts,
)
from datasets_api.render_ahead import mark_recorded_read, mark_root_read, read_recently
from datasets_api.root_options import BASE_OPTIONS, mint_options
from datasets_api.store_errors import (
    DatasetsStoreUnavailable,
    read_stored_frame,
    stored_frame_distinct,
    stored_frame_row_count,
)
from datasets_api.timings import phase
from datasets_api.version_store import rendering_key_under
from datasets_api.versions import (
    EARLIER_RENDER_FORMATS,
    NO_PARTY_ROLE,
    RENDER_FORMAT,
    SUM_RULE,
    HeadVersion,
    enrichment_stamp,
    holds_frame_cells,
    party_role_names,
    rendering_stamp,
    sums,
)
from datasets_api.warnings import REPORTERS_SUMMED
from dfo_analysis_engine.calls import CarriedFacts
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from materialise.method_status import method_status_classes_digest
from materialise.profile import OutputProfile
from materialise.reshape import SUM_FOLD_VERSION, RollupNotSummableError
from origin_catalogue import Catalogue, CatalogueNotBound, bound_catalogue, current_catalogue
from spec_registry.reader import StoredDefinition

logger = logging.getLogger(__name__)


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
    for kinds, `"render_format": versions.RENDER_FORMAT` when `columns` is not empty, and
    `"sum_rule": versions.SUM_RULE` when `groupby` is set (`versions.sums`).

    data-mcp names a frame by another pair, from the columns, the content version, the
    groupby, the cut, the enrichment stamp and the digest of the file it read, with no render
    format or sum rule (dfo-ai `common.materialisation.frame_name.frame_ref_for`). The two
    keys differ by design: data-mcp reads neither of this build's constants, and this build
    holds no file digest for a deferred root (`LiveRootSource._deferred`). A join across the
    services keys on a root's identity (`dfo_analysis_engine.recipe.root_identity`) and
    options, never on a frame pair.

    The pair names what a recipe replays: a cut that leaves nothing out serves its base
    version, and the frame read with it is still named apart from the frame read without it,
    since the two replay differently once the data holds party totals. A root with `columns`
    reads its frame-layout file, whose decoded `stat_var_<code_system>` and party-kind cells
    are the render format's, so a frame rendered under another format is another frame. The
    other roots read a stored frame, which a format change gives a new `content_version`
    (`render.DerivedVersion`) or leaves as it is. A summed frame's cells are added by the sum
    rule, as its file's link key and its version's link stamp record it
    (`version_store.rendering_key`, `versions.link_stamp`), and a frame-layout file or a cut
    version's sums are added at render, where its `content_version` does not record them, so a
    frame summed under another rule is another frame."""
    return frame_ref_under(
        spec_id=spec_id,
        content_version=content_version,
        columns=columns,
        groupby=groupby,
        without_party_totals=without_party_totals,
        enrichment_stamp=enrichment_stamp,
        render_format=RENDER_FORMAT,
        sum_rule=SUM_RULE,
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
    sum_rule: str | None,
) -> FrameRef:
    """The pair `frame_ref_for` names a frame by when frame-layout files are written in
    `render_format` and sums are added by `sum_rule`. `None` for either names it as a root was
    named before its name carried one, with no `render_format` or `sum_rule` member, so a
    stored recipe's root names the format and sum rule of the file it read
    (`recipe_replay.StoredRootSource`)."""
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
    if sum_rule is not None and sums(preimage):
        preimage["sum_rule"] = sum_rule
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    return FrameRef(spec_id=spec_id, content_version=f"cv_{digest}")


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
    by: Sequence[str],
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
                "by": list(by),
                "axis": refused["axis"],
                "precondition": refused["precondition"],
            }
        },
    )


_RENDERED_ANEW_RETRY_AFTER_S = 1.0
"""How long a request whose root rendered another frame than it was keyed on waits before its
retry, which keys on the version the render recorded."""


def _log_rendered_anew(root: ResolvedRoot, rendered: ResolvedRoot) -> None:
    """Log one `datasets_analysis_root_rendered_anew` line: a root resolved from records
    rendered another frame than the one it was keyed on."""
    logger.warning(
        "analysis root rendered another frame spec_id=%s content_version=%s",
        root.dataset.spec_id,
        root.dataset.content_version,
        extra={
            JSON_FIELDS_ATTR: {
                "event": "datasets_analysis_root_rendered_anew",
                "spec_id": root.dataset.spec_id,
                "content_version": root.dataset.content_version,
                "keyed": root.frame.content_version,
                "rendered": rendered.frame.content_version,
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


def root_reporters_summed(warnings: Sequence[WarningModel]) -> bool:
    """Whether a root version's `warnings` hold `reporters_summed`: its groupby sum added the
    rows of two or more reporting organisations of a dataset declaring
    `members_report_overlapping_accounts` (`groupby.ReporterCheck`). The code decides, so a
    warning stored under any wording of its message reads alike."""
    return any(warning.code == REPORTERS_SUMMED for warning in warnings)


_DCID = "dcid:"


def _counts_recorded(trace: Mapping[str, Any]) -> bool:
    """Whether every StatVar `trace` resolved records its observation count."""
    entries = trace.get("resolved_stat_vars") or ()
    return all(isinstance(entry.get("observation_count"), int) for entry in entries)


def recorded_contributors(trace: Mapping[str, Any]) -> list[str] | None:
    """The StatVars with data in a dataset version whose trace is `trace`, as bare dcids, when
    the trace counts the observations of every StatVar it resolved (`summed_refs`), else
    `None`: a version minted before traces counted them names its contributors only in its
    stored frame."""
    return summed_refs(trace) if _counts_recorded(trace) else None


@dataclass(frozen=True)
class _FrameLayoutFile:
    """A root read from its frame-layout file `artifact`. `pin` is the digest the file must
    have, for a root that reads the file its pin names (`_pinned_handle`), which `read`
    asserts before it fetches a byte."""

    artifact: ArtifactEntryModel
    pin: str | None = None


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
    served: `locate` renders it (`LiveRootSource._rendered`) with the record `options`, under
    `revoked_under`, counting `stat_vars` as the version's StatVars."""

    root: DatasetRoot
    options: Mapping[str, Any]
    revoked_under: tuple[str, ...]
    stat_vars: tuple[str, ...] | None


@dataclass(frozen=True)
class _RefusalKey:
    """What a refused sum is recorded under besides its version (`LiveRootSource._refusal_key`):
    a column of `datasets.version_sum_refusal` each."""

    options_sha256: str
    rendered_under: str
    fold_version: int
    method_status: str


@dataclass(frozen=True)
class _Resolution:
    """What the records say of a root (`LiveRootSource._resolution`): `named`, the dataset
    version it reads, whose manifest is `stored`, judged for revocation under
    `revoked_under`; `options`, the mint options it is read with, summed as the planner
    implies (`implied`), unsummed when that sum's refusal is recorded (`sum_refused`);
    `stat_vars`, the version's StatVars with data, known whenever the options hold a groupby
    or path words may imply one; and `head`, the stored head under `latest: "stored"`.

    `render` says what the records leave open:

    - `none`: `served`, the stored frame or a stored rendering, serves the read.
    - `same_version`: the record is known, `version` the version it names, and its rendering
      is made before it is read; `rendering_keys` are the keys of that rendering's links,
      whose stored move facts the root carries (`LiveRootSource._linked_facts`).
    - `new_version`: a sum or party-totals cut no servable record names, whose version is known
      once it is rendered.
    - `count`: the version's StatVars, and so its options, are known once its stored frame's
      `stat_var` column is read.

    `pinned` is the file the request root pins, and `checked` what this pass found when it
    checked the pin against the link of the rendering the root names
    (`LiveRootSource._check_pin`), which a read of that rendering reads
    (`LiveRootSource._read_of`), set only for a root that reads the pinned file. A sum the
    planner implies, a cut read from its base and a root that reads a stored frame carry the
    pin with no `checked`: the pin vouches for the version at resolution, and the read is
    carried out as the unpinned root's is."""

    named: DatasetRoot
    stored: Manifest
    revoked_under: tuple[str, ...]
    options: Mapping[str, Any]
    render: Literal["none", "same_version", "new_version", "count"] = "none"
    served: Manifest | None = None
    version: str | None = None
    implied: Mapping[str, Any] | None = None
    sum_refused: Mapping[str, str] | None = None
    stat_vars: tuple[str, ...] | None = None
    head: StoredHead | None = None
    rendering_keys: tuple[str, ...] = ()
    pinned: RootPin | None = None
    checked: _PinChecked | None = None


@dataclass(frozen=True)
class _Recorded:
    """The newest version a minting rendering recorded as made from a dataset version
    (`LiveRootSource._recorded_lookup`): `version`, its record; `keys`, the keys of the
    rendering's links; `stored`, its servable state at `now`; `frame`, its servable stored
    frame, else `None`; and `manifest`, its manifest narrowed to the rendering's servable
    files, whether or not `frame` is served, built by `narrowed` on its first read, so a
    version that serves nothing builds none."""

    version: HeadVersion
    keys: tuple[str, ...]
    stored: ServableVersion
    frame: StoredArtifactLocation | None
    narrowed: Callable[[], Manifest]
    now: datetime

    @cached_property
    def manifest(self) -> Manifest:
        return self.narrowed()


@dataclass(frozen=True)
class _PinChecked:
    """A pin checked by one pass (`LiveRootSource._check_pin`) for a root that reads the
    pinned file: `linked`, the rendering the version the pin names serves now for the
    rendering its root names, listing the pinned file, and `write`, the writes reading it
    makes (`_recorded_read`), run once the read goes ahead (`LiveRootSource._read_of`)."""

    linked: Manifest
    write: Callable[[], None]


type _MarkKey = tuple[str, str, str, str, tuple[str, ...]]
"""A write a read makes once per request: its kind, a rendering read marked for render ahead
(`LiveRootSource._mark_read`), a recorded version whose rendering is not served
(`LiveRootSource._mark_unserved`), or a file renewed (`LiveRootSource._renew_expiring`); the
Spec and dataset version read from; then the version and files of the rendering read, the
recorded version and its rendering keys left unserved, or the renewed file's digest with its
tier and `stored_at`."""


class CarriedReads:
    """The reads one request marked for render ahead (`LiveRootSource._mark_read`,
    `LiveRootSource._mark_unserved`) and the files it renewed
    (`LiveRootSource._renew_expiring`), shared by every source the request makes: each keying,
    the keying again after a settle, the run or anchor, and the same again once a stored frame
    is found unreadable. So the request makes each such write once, whichever source reads
    it. Sources of one request run one after another, and a lock keeps a write single where
    roots resolve on several threads.

    `stat_vars` holds the StatVars each old-trace dataset version has rows for, by (spec id,
    version), as any source of the request read them from records or its stored frame, so a
    later source, the run prepared again after its keying among them, reads none again."""

    def __init__(self) -> None:
        self._marked: set[_MarkKey] = set()
        self._lock = threading.Lock()
        self.stat_vars: dict[tuple[str, str], list[str]] = {}

    def first(self, key: _MarkKey) -> bool:
        """Whether `key` is marked here for the first time, recording it."""
        with self._lock:
            if key in self._marked:
                return False
            self._marked.add(key)
            return True


@dataclass(frozen=True)
class _Unserved:
    """A version a minting rendering recorded as made from the dataset version a root names,
    whose stored frame or file of the rendering is not served (`_recorded_rendering`), with
    the keys of that rendering's links."""

    content_version: str
    rendering_keys: tuple[str, ...] = ()


_Handle = _FrameLayoutFile | _LocatedFrame | _UnstoredFrameLayout | _UnstoredFrame
"""What `read` reads. `resolve` gives a root read from its stored frame no handle, so a root
`locate` has not located holds none `read` accepts."""


def _holds_earlier_format(
    locations: Sequence[StoredArtifactLocation], *, enrichment_digest: str | None
) -> bool:
    """Whether a frame-layout file among `locations` is linked under a key an earlier render
    format wrote (`versions.EARLIER_RENDER_FORMATS`), salted with no digest, with
    `NO_PARTY_ROLE` or with `enrichment_digest`. A version holding one was rendered in that
    format, so its rendering made now is another version. A file linked under another
    enrichment digest in the serving format is stale enrichment of a version the serving
    format made, and its render remakes the same version, so it is not an earlier format."""
    return any(
        holds_frame_cells(location.rendering)
        and location.rendering_key
        in {
            # A key of an earlier render format is one whatever sum rule it states.
            rendering_key_under(
                location.rendering,
                digest,
                render_format=render_format,
                sum_rule=sum_rule,
                party_roles=party_roles,
            )
            for render_format in EARLIER_RENDER_FORMATS
            for digest in (None, NO_PARTY_ROLE, enrichment_digest)
            for sum_rule in (None, SUM_RULE)
            for party_roles in (None, party_role_names())
        }
        for location in locations
    )


def _resolved_stat_vars(trace: Mapping[str, Any]) -> list[str]:
    """Every StatVar `trace` resolved, as bare dcids."""
    return [
        str(entry["ref"]).removeprefix(_DCID) for entry in trace.get("resolved_stat_vars") or ()
    ]


def _data_artifact(manifest: Manifest) -> ArtifactEntryModel | None:
    return next((a for a in manifest.artifacts if not is_statistics_rendering(a.rendering)), None)


def _reads_file(options: Mapping[str, Any]) -> bool:
    """Whether a root read with `options` reads its rendering's frame-layout file, which one
    naming columns does, where one naming none reads its version's stored frame
    (`LiveRootSource._resolved`)."""
    return bool(options.get("columns"))


def _pinned_revocation(revoked: SnapshotRevoked, pin: str | None) -> PinnedRootRevoked | None:
    """`revoked`, met by a root that pins the file `pin`, as the refusal that names its fix
    (`PinnedRootRevoked`), `None` for a root that pins none or a refusal that names it
    already."""
    if pin is None or isinstance(revoked, PinnedRootRevoked):
        return None
    return PinnedRootRevoked(revoked, artifact_digest=pin)


def _pinned_handle(root: ResolvedRoot, pin: RootPin | None) -> ResolvedRoot:
    """`root` with its file stamped with `pin`, where it reads the frame-layout file its pin
    names (`_Resolution.checked`), so `LiveRootSource.read` fetches no other file under the
    pin."""
    if pin is None or not isinstance(root.source, _FrameLayoutFile):
        return root
    return replace(root, source=replace(root.source, pin=pin.artifact_digest))


def _no_write() -> None:
    """A read that writes nothing (`LiveRootSource._recorded_read`)."""


def _hold(pinned: RootPin, linked: Manifest | None) -> None:
    """Refuse unless `linked`, the rendering a pinned root's version links, `None` for none
    that is servable, lists the file `pinned` names.

    Raises:
        PinnedFileReplaced: It lists another file, or none.
    """
    artifact = None if linked is None else _data_artifact(linked)
    digest = None if artifact is None else artifact.artifact_digest
    if digest != pinned.artifact_digest:
        raise PinnedFileReplaced(pin=pinned, linked=digest)


def carried_facts(facts: MoveFactsModel | None) -> CarriedFacts | None:
    """What a root's move facts `facts` state about its measure and periods, `None` when it
    has none."""
    if facts is None:
        return None
    return CarriedFacts(
        additive_across_entities=facts.additive_across_entities,
        dimensionless=facts.dimensionless,
        complete_through=facts.periods.complete_through,
    )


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
    move_facts: MoveFactsModel | None = None,
    facts_unread: bool = False,
    groups: int | None = None,
    reporters_summed: bool = False,
    trace: Mapping[str, Any] | None = None,
) -> ResolvedRoot:
    """The root read at `{spec_id, content_version}` with `options`, its frame named by
    `frame_ref_for` and `artifact`'s enrichment stamp, else `stamp` for a file not yet read
    (`LiveRootSource._deferred`), read through `source`, rendered from the dataset version
    `base_content_version`. It carries the move facts of `artifact`, else `move_facts`, the
    version's (`carried_facts`). Carrying none, its facts are unread when `artifact`'s link may
    yet be refilled (`refill_due`), else as `facts_unread` says of the links `move_facts` came
    from (`ResolvedRoot.facts_unread`). It bounds `groups` groups (`_recorded_groups`). It
    carries `reporters_summed` when its version warns that its sum added the rows of several
    reporting organisations (`root_reporters_summed`), and its rows come from the datasets the
    version's `trace` names (`trace_datasets`)."""
    carried = carried_facts(
        artifact.move_facts if artifact is not None and artifact.move_facts else move_facts
    )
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
        carried=carried,
        facts_unread=carried is None
        and (refill_due(artifact) if artifact is not None else facts_unread),
        groups=groups,
        reporters_summed=reporters_summed,
        datasets=None if trace is None else trace_datasets(trace),
    )


def _recorded_groups(manifest: Manifest, *, profile: OutputProfile | None) -> int | None:
    """The most groups `manifest`'s version records (`pricing.recorded_groups`): its coverage
    dimensions and the StatVars its frame holds as its stored output `profile` and trace bound
    them (`groupby.recorded_stat_var_bound`), the trace's count only where the profile records
    every StatVar of the frame among them."""
    resolved = manifest.trace.get("resolved_stat_vars")
    return pricing.recorded_groups(
        ((dimension.label, dimension.count) for dimension in manifest.coverage.dimensions),
        stat_vars=recorded_stat_var_bound(
            profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
        ),
    )


def _frame_key(root: ResolvedRoot) -> tuple[str, str]:
    """The pair `root`'s frame is named by, as a key."""
    return root.frame.spec_id, root.frame.content_version


def _distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of the stored frame at `location`, or `None` when its
    bytes are gone. A canonical frame of more rows than `fold_max_rows` refuses on its Parquet
    row count before any cell is decoded. The bytes live only in this call, so a caller holding
    a ledger reservation around it gives the bytes back with the frame freed.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame past `fold_max_rows`.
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


def _bare_stat_vars(cells: Sequence[object]) -> list[str]:
    """The distinct StatVars of `stat_var` cells, as sorted bare dcids, the form a version's
    StatVars are recorded in (`VersionLister.record_frame_stat_vars`)."""
    return sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})


def stat_vars_frame(
    trace: Mapping[str, Any], locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The stored frame an analysis read counts a version's StatVars from when no read has
    recorded them (`LiveRootSource._contributing`): its servable stored frame
    (`render.servable_frame_location` of its `locations`) when its `trace` counts no
    observations, else `None`, as it then counts nothing from a frame."""
    if _counts_recorded(trace):
        return None
    return servable_frame_location(locations, now=now)


def frame_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, max_rows: int
) -> list[str] | None:
    """The StatVars with rows in the stored frame at `location`, as an analysis read records
    them (`LiveRootSource._stored_stat_vars`): its distinct `stat_var` cells as sorted bare
    dcids, a canonical frame read for that column alone. `None` when its bytes are gone.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame of more rows than `max_rows`, on its
            Parquet row count before any cell is decoded.
    """
    cells = _distinct_stat_vars(location, artifact_store=artifact_store, fold_max_rows=max_rows)
    return None if cells is None else _bare_stat_vars(cells)


class _HeadSettledAgain(Exception):
    """A source that settles heads settled a newest dataset's head once more, a stored frame of
    its version named unusable, and the rebuild named the same version and stored its frame
    again (`LiveRootSource._settle_unreadable_head`), so what failed on that frame is read
    again. It never leaves the source."""


def trace_datasets(trace: Mapping[str, Any]) -> tuple[str, ...]:
    """The datasets a version with `trace` reads rows from: the provenance refs its rows carry
    (`manifest.provenance_refs_of`) and those of its components (`manifest.source_refs_of`),
    each once, in first-seen order."""
    facets = cast("Sequence[Mapping[str, object]]", trace.get("facets") or ())
    return tuple(dict.fromkeys((*provenance_refs_of(facets), *source_refs_of(trace))))


class LiveRootSource:
    """`analysis.RootSource` over the Datasets surface's stores, for one request.

    `deps` is the request's retrieval view (`doors.definition.request_definition_deps`).
    `render` false reads a dataset root's rendering where its file is stored, and renders one
    whose file has aged out in memory from the version's stored frame (`current.render_unstored`),
    storing nothing, so a verification (`analysis.verify_analysis`) writes nothing and still
    reads a version whose stored frame is held. The root-row bound is the caller's
    (`analysis._bounded`).

    Every root resolves from records first (`_resolution`), the same in every mode. A source
    that renders resolves a rendering of a version the records name from them and renders it
    at `locate` (`_Deferred`). `defer_renders` renders nothing and reads no frame on
    `resolve`, so a key and a stored answer read no frame and make no rendering: a sum or cut
    whose version only its render names raises `RenderNeeded`, and a version whose trace
    counts no observations and whose StatVars no read recorded raises `StatVarsNeeded`, each
    after the refusals its records decide, and each carrying how to resolve it reading what it
    needs. A verification's source (`render` false) raises `RenderNeeded` for every rendering
    it would make, and makes it in memory when that is resolved. Without `defer_renders` a
    sum or cut renders on `resolve`, and StatVars are read there. Under `latest: "stored"` a
    recorded version that is not served is read as the records name it and renders at
    `locate`, unless an earlier render format linked a file of it, served or aged out.

    `settled` names the dataset version each newest dataset reads, by its served id
    (`settle_heads`). A source given it settles no head: a newest root of a dataset it does not
    name reads the version its head's records serve (`current.fresh_head_version`), else
    raises `HeadsUnsettled`. A source given none settles each newest dataset's head on its own
    thread (`settle_head`), and settles it once more when a render finds the head version's
    stored frame gone (`_settle_unreadable_head`). Either way a request reads one version of a
    dataset, recorded in `versions`.

    `carried` holds the reads the request marked for render ahead, shared by every source the
    request makes, so it marks each read once.

    The read of a stored frame for its StatVars takes a reservation of its own
    (`_stored_stat_vars`). An in-memory rendering (`current.render_unstored`) takes none, so
    it is made only under the reservation of the verification that priced it
    (`analysis.verify_analysis`)."""

    def __init__(
        self,
        *,
        deps: DefinitionDeps,
        recipes: RecipeReader,
        render: bool = True,
        defer_renders: bool = False,
        settled: Mapping[str, str] | None = None,
        carried: CarriedReads | None = None,
    ) -> None:
        self._deps = deps
        self._recipes = recipes
        self._render = render
        self._defer_renders = defer_renders
        # The stored head each dataset's first root under `latest: "stored"` resolved to, by
        # its served id, or the refusal or pending answer it met, so every root of a dataset
        # reads one version and its check is submitted once.
        self._heads: dict[str, StoredHead | Exception] = {}
        # Whether a newest dataset's head is settled here, and the version each newest dataset
        # reads, by its served id, written once per dataset.
        self._settles = settled is None
        self._versions: dict[str, str] = dict(settled or {})
        # The newest datasets whose head this source settled once more, by served id, so a
        # head is settled again at most once a request.
        self._settled_again: set[str] = set()
        # Each refused sum this source met or read, by (spec id, version, and what
        # `_refusal_key` keys its record by).
        self._sum_refused: dict[tuple[str, str, _RefusalKey], dict[str, str]] = {}
        # The `by` of the refused sum each root read unsummed was implied with, by its frame.
        self._refused_by: dict[tuple[str, str], list[str]] = {}
        # The reads the request marked for render ahead, shared with its other sources.
        self._carried = CarriedReads() if carried is None else carried
        # The StatVars with rows in each old-trace dataset version, by (spec id, version),
        # shared with the request's other sources.
        self._stat_vars = self._carried.stat_vars

    @property
    def versions(self) -> Mapping[str, str]:
        """The dataset version each newest dataset this source resolved reads, by its served
        id, with every version it was given as `settled`."""
        return dict(self._versions)

    @property
    def carried(self) -> CarriedReads:
        """The reads the request marked, this source's among them, shared as `carried`."""
        return self._carried

    @property
    def code_index(self) -> CodeIndex:
        """The request's code index, which breakdown filter values resolve through."""
        return self._deps.code_index

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
        codes: Mapping[str, Sequence[str]] | None = None,
    ) -> ResolvedRoot:
        """The version `root` is read at (`RootSource.resolve`), resolved from records
        (`_resolution`) and then carried out as the source's mode says (`_carried_out`). A
        stated groupby the code index cannot serve refuses first (`check_options_supported`),
        before any version, stored rendering or answer is looked up by it. Under `latest:
        "stored"` the root reads its dataset's stored head (`_stored_head`).

        Raises:
            QueryOptionsInvalid: As `check_options_supported` refuses `root`'s rendering.
            StatVarsNeeded: With `defer_renders`, the root's options wait on its version's
                StatVars; its `read` reads them and resolves the root again, renders still
                deferred.
            RenderNeeded: With `defer_renders`, the root's rendering must be made to name its
                version, or by a verification to read it; its `read` resolves the root again
                making it.
            HeadsUnsettled: Given `settled`, a newest root's head the records cannot serve.
        """
        return self._resolve_root(
            root,
            latest=latest,
            trace_id=trace_id,
            path_words=path_words,
            codes=codes,
            defer=self._defer_renders,
        )

    def _resolve_root(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        defer: bool,
        count: bool = False,
    ) -> ResolvedRoot:
        """`resolve`, rendering nothing and reading no frame with `defer`, except a version's
        `stat_var` column with `count`. A pass that learns something the records did not hold
        (the StatVars a column read names, or a sum the fold refused) keeps it on the source
        and resolves again, so each pass holds more than the last and the loop ends. Every pass,
        the deferred reads included, checks the pin against the link again (`_check_pin`)."""
        again = partial(
            self._resolve_root,
            root,
            latest=latest,
            trace_id=trace_id,
            path_words=path_words,
            codes=codes,
        )
        try:
            while True:
                resolution = self._resolution(
                    root,
                    latest=latest,
                    trace_id=trace_id,
                    path_words=path_words,
                    codes=codes,
                )
                try:
                    resolved = self._carried_out(
                        resolution, trace_id=trace_id, defer=defer, count=count
                    )
                except _HeadSettledAgain:
                    continue
                if resolved is not None:
                    return resolved
        except StatVarsNeeded as needed:
            needed.read = partial(again, defer=defer, count=True)
            raise
        except RenderNeeded as needed:
            # A verification's in-memory rendering says how it is made from its plan.
            if needed.read is None:
                needed.read = partial(again, defer=False)
            raise
        except SnapshotRevoked as revoked:
            if (pinned := _pinned_revocation(revoked, root.artifact_digest)) is None:
                raise
            raise pinned from revoked

    def _resolution(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
    ) -> _Resolution:
        """What the records say of `root` read under `latest`, in every mode alike: the
        dataset version it reads (`_stored_head`, `_newest_version`, else the version it pins),
        then that version read as a dataset root naming it is (`_at_version`). It renders
        nothing and branches on no mode; a verification (`render` false) writes nothing
        while it reads.

        Raises:
            QueryOptionsInvalid, RootNotStored: As `resolve`.
            HeadsUnsettled, AnalysisPending, RefreshRebuildFailed: As `_newest_version` and
                `_stored_head`.
            SnapshotRevoked: The version is taken down under the id the root posts.
        """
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
                pin=None
                if root.artifact_digest is None
                else RootPin(
                    spec_id=root.spec_id,
                    content_version=root.content_version,
                    artifact_digest=root.artifact_digest,
                ),
            )
        if latest == STORED:
            head = self._stored_head(root, trace_id=trace_id)
            resolution = self._at_version(
                DatasetRoot(
                    spec_id=head.spec_id,
                    content_version=head.content_version,
                    rendering=root.rendering,
                    artifact_digest=root.artifact_digest,
                ),
                path_words=path_words,
                codes=codes,
                revoked_under=(root.spec_id,),
                unserved=True,
                posted=False,
            )
            return replace(resolution, head=head)
        if isinstance(root, SpecRoot) or latest:
            served = served_spec(spec_id=root.spec_id, deps=deps, trace_id=trace_id)
            version = self._newest_version(served, posted=root.spec_id, trace_id=trace_id)
            return self._at_version(
                DatasetRoot(
                    spec_id=served.spec_id,
                    content_version=version,
                    rendering=root.rendering,
                    artifact_digest=root.artifact_digest,
                ),
                path_words=path_words,
                codes=codes,
                revoked_under=(root.spec_id,),
                posted=False,
            )
        return self._at_version(root, path_words=path_words, codes=codes)

    def _stored_head(self, root: SpecRoot | DatasetRoot, *, trace_id: str | None) -> StoredHead:
        """The head of `root`'s dataset under `latest: "stored"`
        (`current.stored_head_version`), which `root` is then read at as a dataset root naming
        that version is (`_at_version`), so the two resolve to one record and one version. The
        first root of a dataset reads the head and submits its check, and every later root of
        it reads that version, judged for revocation under the id it posts. A head the rules
        cannot serve answers pending on its queued rebuild, and a check or rebuild that failed
        for good refuses as a dataset root whose queued rebuild failed does
        (`RefreshRebuildFailed`).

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
        return head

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
        named: DatasetRoot,
        *,
        path_words: frozenset[str] | None,
        codes: Mapping[str, Sequence[str]] | None,
        revoked_under: Sequence[str] = (),
        unserved: bool = False,
        posted: bool = True,
        pinned: RootPin | None = None,
        cut_refused: PinnedFileReplaced | None = None,
    ) -> _Resolution:
        """The version `named` names, read in the rendering it names, from records: its
        manifest (`load_stored`, revocations judged under `revoked_under`), its StatVars where
        the root's version or record depends on them (`_contributing`), the groupby the
        planner implies from them (`implied_groupby`), and the rendering looked up
        (`_read_of`). `path_words` may imply a sum, so they always need the StatVars. A stated
        groupby needs them only to count what it summed (`_resolved`), so one whose stored
        rendering states that count in its `stat_vars_summed` warning reads none. An implied
        sum no record serves is checked for a refusal an earlier read recorded
        (`_recorded_refusal`), which leaves the read unsummed, before anything renders or
        folds; a recorded sum never refused, so it costs no such read. A version whose StatVars
        only its stored frame names resolves `count`.

        A sum, implied or stated, over a version a party-totals cut minted reads the cut's
        base version with the cut and the sum in one rendering (`_cut_base`), the rendering
        that version's own frame would give, so the sum does not need the cut version's
        file. A version a StatVar sum recorded from a stored `latest` frame whose window spans
        several years refuses in any rendering (`_refuse_summed_version`).

        A root that pins a file (`DatasetRoot.artifact_digest`) checks it against the link of
        the rendering it names before anything else is read or written, on every pass
        (`_check_pin`), so a refused root reads no StatVars, decodes no frame and writes
        nothing. `posted` is whether `named` is the version the request root posts
        (`RootPin.posted`). A root that names columns reads the file the check found, and a
        sum the planner implies over it, checked the same way, reads a rendering of the same
        version summed. A root that reads no file of the version it names is vouched for by
        the pin at resolution only and read as the unpinned root's is: one that reads a stored
        frame, a stated sum or cut naming no columns or the bare frame (`_check_pin`), and a
        sum, stated or implied, with columns or without, over a party-totals cut, read from
        the cut's base. A pin on a cut version is checked first like any other, and its
        refusal held (`cut_refused`): raised once the root is known to read the cut's rows
        unsummed, at the cut version or at its base, where no sum is implied or a recorded
        refusal leaves the sum unsummed, and dropped when the root sums from the base. Where
        only the stored frame names the StatVars that decide this, the held refusal is raised
        before that frame is read. The read of the cut's base is given that pin (`pinned`), so
        the root is keyed by it.

        Raises:
            PinnedFileReplaced: The pin is not the file the named rendering links.
            RollupNotSummableError: As `_refuse_summed_version`.
        """
        spec_id, content_version = named.spec_id, named.content_version
        stored = load_stored(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            include_artifacts=False,
            revoked_under=revoked_under,
        )
        self._refuse_summed_version(spec_id, content_version, stored)
        options = record_options(mint_options(named.rendering), coverage=stored.coverage)
        resolution = _Resolution(
            named=named,
            stored=stored,
            revoked_under=tuple(revoked_under),
            options=options,
            pinned=pinned,
        )
        if pinned is None and named.artifact_digest is not None:
            resolution = replace(
                resolution,
                pinned=RootPin(
                    spec_id=spec_id,
                    content_version=content_version,
                    artifact_digest=named.artifact_digest,
                    posted=posted,
                ),
            )
            if self._cut_base(spec_id, content_version) is None:
                resolution = self._check_pin(resolution, unserved=unserved)
            else:
                # Over a party-totals cut the verdict is held until the root is known to read
                # the cut's rows unsummed, and dropped when it sums them from the base.
                try:
                    resolution = self._check_pin(resolution, unserved=unserved)
                except PinnedFileReplaced as refused:
                    cut_refused = refused
        unsummed = path_words is None and "groupby" not in options
        if unsummed and cut_refused is not None:
            raise cut_refused
        if unsummed:
            return self._read_of(resolution, unserved=unserved)
        if path_words is None:
            return self._stated(resolution, unserved=unserved)
        stat_vars = self._contributing(spec_id, content_version, stored.trace)
        if stat_vars is None and cut_refused is not None:
            # Only the stored frame names the StatVars that decide whether the root sums from
            # the base, and the frame is read for no root that may yet refuse for its pin.
            raise cut_refused
        if stat_vars is None:
            return replace(resolution, render="count")
        groupby = (
            None
            if path_words is None
            else implied_groupby(
                stat_vars, path_words=path_words, code_index=self._deps.code_index, codes=codes
            )
        )
        if (groupby is not None or "groupby" in options) and (
            base := self._cut_base(spec_id, content_version)
        ) is not None:
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self._at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering),
                path_words=path_words,
                codes=codes,
                revoked_under=revoked_under,
                unserved=unserved,
                pinned=resolution.pinned,
                cut_refused=cut_refused,
            )
        if groupby is None and "groupby" not in options and cut_refused is not None:
            raise cut_refused
        resolution = replace(resolution, stat_vars=tuple(stat_vars))
        if groupby is None:
            return self._read_of(resolution, unserved=unserved)
        resolution = replace(resolution, implied=groupby)
        summed = self._read_of(
            replace(resolution, options={**options, "groupby": groupby}, checked=None),
            unserved=unserved,
        )
        if summed.render == "none":
            return summed
        # No record serves the sum: one the door refused on an earlier read, or on an earlier
        # pass of this source, is read unsummed, before anything is rendered or folded.
        refused = self._recorded_refusal(spec_id, content_version, summed.options)
        if refused is None:
            return summed
        if cut_refused is not None:
            raise cut_refused
        return self._read_of(replace(resolution, sum_refused=refused), unserved=unserved)

    def _check_pin(self, resolution: _Resolution, *, unserved: bool) -> _Resolution:
        """`resolution`, its pin checked against what the version `resolution.named` names
        serves now for the rendering it names, with no write a read makes. Every pass checks
        again and keeps nothing for the next, so a link that moves between passes or sources
        refuses on the next pass.

        A root that reads the file (`_reads_file`) needs it served: the recorded version's
        file (`_recorded_read` holding the file), which with `unserved` refuses when the
        version serves none, else the version's own link (`current.head_rendering` rendering
        nothing). The root then reads that file (`_PinChecked`).

        A root that reads its version's stored frame and no file, a sum or cut naming no
        columns or the bare frame, is vouched for by the pin at resolution only: the version
        it names is stored and not taken down (`load_stored`, read before the check), and the
        stored frame's rows are fixed by its `content_version`, so the check looks up no file
        and the root is read as the unpinned root is, its rendering made again if it must be,
        whatever file that render lists.

        Raises:
            PinnedFileReplaced: The rendering links another file, or none.
        """
        pinned = resolution.pinned
        assert pinned is not None, "a pin is checked for a root that pins a file"
        named = resolution.named
        spec_id, content_version = named.spec_id, named.content_version
        if not _reads_file(resolution.options):
            return resolution
        mint = MintOptions.model_validate(resolution.options)
        found = self._recorded_lookup(
            spec_id,
            content_version,
            mint,
            base=lambda: resolution.stored,
            revoked_under=resolution.revoked_under,
        )
        recorded, write = self._recorded_read(
            spec_id, content_version, found, unserved=unserved, file_held=True
        )
        if isinstance(recorded, _Unserved):
            raise PinnedFileReplaced(pin=pinned, linked=None)
        if recorded is not None:
            _hold(pinned, recorded)
            return replace(resolution, checked=_PinChecked(linked=recorded, write=write))
        linked = head_rendering(
            subject_id=spec_id,
            content_version=content_version,
            deps=self._deps,
            options=mint,
            trace_id=None,
            coverage_snapshot=self._deps.coverage.snapshot(),
            render=False,
            revoked_under=resolution.revoked_under,
        )
        _hold(pinned, linked)
        assert linked is not None, "a checked pin names the file its rendering links"
        return replace(
            resolution,
            checked=_PinChecked(
                linked=linked, write=partial(self._mark_read, spec_id, content_version, linked)
            ),
        )

    def _stated(self, resolution: _Resolution, *, unserved: bool) -> _Resolution:
        """`resolution`, a root stated with a groupby and no path words, read as `_at_version`
        reads it: over the base of a party-totals cut (`_cut_base`), then the rendering looked
        up (`_read_of`), with the version's StatVars (`_contributing`) unless a stored
        rendering serves it whose `stat_vars_summed` warning counts what it summed."""
        named = resolution.named
        spec_id, content_version = named.spec_id, named.content_version
        if (base := self._cut_base(spec_id, content_version)) is not None:
            rendering = named.rendering.model_copy(update={"without_party_totals": True})
            return self._at_version(
                DatasetRoot(spec_id=spec_id, content_version=base, rendering=rendering),
                path_words=None,
                codes=None,
                revoked_under=resolution.revoked_under,
                unserved=unserved,
                pinned=resolution.pinned,
            )
        stated = self._read_of(resolution, unserved=unserved)
        if (
            stated.render == "none"
            and stated.served is not None
            and _rendered_count(stated.served) is not None
        ):
            return stated
        stat_vars = self._contributing(spec_id, content_version, resolution.stored.trace)
        if stat_vars is None:
            return replace(resolution, render="count")
        return replace(stated, stat_vars=tuple(stat_vars))

    def _read_of(self, resolution: _Resolution, *, unserved: bool) -> _Resolution:
        """`resolution` with what its records serve for its options: the stored frame for the
        bare options; else a version a minting of them records as made from the version
        (`_recorded_rendering`), which with `unserved` resolves `same_version` when its frame
        or file is not served; else the rendering the version links
        (`current.head_rendering` rendering nothing). A minting none of them serves resolves
        `new_version`, and any other rendering `same_version`, at the version named. Each
        lookup answers only a rendering that lists its file.

        A root that reads the file its pin names, checked by this pass (`_Resolution.checked`),
        reads the rendering the check found, which lists the pinned file, looks up no link
        again, and makes the writes the check's read holds. Any other root, pinned or not, is
        read from its records here.

        Raises:
            RootExpired: The rendering the version links lists no file of it.
            RollupNotSummableError: The root sums the StatVars of a stored `latest` frame
                whose window spans several years through a groupby
                (`groupby.refuse_stored_mixed_latest_sum`).
        """
        named, stored, options = resolution.named, resolution.stored, resolution.options
        spec_id, content_version = named.spec_id, named.content_version
        if not options.keys() - BASE_OPTIONS.keys():
            return replace(resolution, served=stored, version=content_version)
        mint = MintOptions.model_validate(options)
        checked = resolution.checked
        if checked is None:
            found = self._recorded_lookup(
                spec_id,
                content_version,
                mint,
                base=lambda: stored,
                revoked_under=resolution.revoked_under,
            )
        else:
            checked.write()
            linked = checked.linked
            return replace(resolution, served=linked, version=linked.content_version)
        recorded, write = self._recorded_read(spec_id, content_version, found, unserved=unserved)
        write()
        if isinstance(recorded, _Unserved):
            return replace(
                resolution,
                render="same_version",
                version=recorded.content_version,
                rendering_keys=recorded.rendering_keys,
            )
        if recorded is None:
            recorded = head_rendering(
                subject_id=spec_id,
                content_version=content_version,
                deps=self._deps,
                options=mint,
                trace_id=None,
                coverage_snapshot=self._deps.coverage.snapshot(),
                render=False,
                revoked_under=resolution.revoked_under,
            )
            self._mark_read(spec_id, content_version, recorded)
        if recorded is None:
            if mint.groupby is not None or mint.without_party_totals:
                return replace(resolution, render="new_version")
            keys = resolved_rendering_keys(
                mint,
                site=self._deps.settings.site,
                enrichment_digest=self._deps.code_index.enrichment_digest,
            )(stored)
            return replace(
                resolution,
                render="same_version",
                version=content_version,
                rendering_keys=tuple(keys),
            )
        return replace(resolution, served=recorded, version=recorded.content_version)

    def _carried_out(
        self, resolution: _Resolution, *, trace_id: str | None, defer: bool, count: bool
    ) -> ResolvedRoot | None:
        """The root `resolution` reads, carried out in the source's mode, or `None` once this
        pass learned what a fresh `_resolution` reads (StatVars, or a sum the fold refused).

        - `none`: the root the records serve, in every mode.
        - `count`: with `defer` and no `count`, raises `StatVarsNeeded`; otherwise reads the
          version's `stat_var` column (`_stored_stat_vars`) and asks for another pass.
        - A verification (`render` false) plans an in-memory rendering from records, making
          the refusals they decide (`_planned_unstored`), and, with `defer`, raises
          `RenderNeeded` whose `read` makes it from that plan, reading no record; without,
          renders in memory now (`_in_memory`).
        - `same_version`: resolves from records and renders when the root is located
          (`_deferred`), in every mode.
        - `new_version`: with `defer`, raises `RenderNeeded`; without, renders now (`_made`).

        Raises:
            StatVarsNeeded, RenderNeeded: As above.
            RootExpired: A rendering cannot be made from the version's stored frame.
        """
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        if resolution.render == "count":
            if defer and not count:
                raise StatVarsNeeded(
                    spec_id=spec_id,
                    content_version=content_version,
                    # Only a verification bounds by the rows (`analysis._bounded`).
                    rows=stored.coverage.rows if self._render else self._fewest_rows(resolution),
                    options=resolution.options,
                )
            self._stat_vars[(spec_id, content_version)] = self._stored_stat_vars(
                spec_id, content_version, stored.trace, rows=stored.coverage.rows
            )
            return None
        if resolution.render == "none":
            served = resolution.served
            assert served is not None, "a root the records serve names what serves it"
            return self._finished(
                resolution,
                self._resolved(
                    spec_id=spec_id,
                    content_version=served.content_version,
                    options=resolution.options,
                    manifest=served,
                    base=content_version if served.content_version != content_version else None,
                    stat_vars=resolution.stat_vars,
                ),
            )
        if not self._render:
            planned = self._planned_unstored(
                spec_id,
                content_version,
                MintOptions.model_validate(resolution.options),
                stored,
                pinned=resolution.pinned,
            )
            if defer:
                raise RenderNeeded(
                    spec_id=spec_id,
                    content_version=content_version,
                    rows=stored.coverage.rows,
                    options=resolution.options,
                    read=partial(self._in_memory, resolution, planned),
                    charge=planned.charge.bytes,
                )
            return self._in_memory(resolution, planned)
        if resolution.render == "same_version":
            assert resolution.version is not None, "a record names the version it renders"
            return self._finished(
                resolution,
                self._deferred(
                    named,
                    stored,
                    options=resolution.options,
                    content_version=resolution.version,
                    revoked_under=resolution.revoked_under,
                    stat_vars=resolution.stat_vars,
                    rendering_keys=resolution.rendering_keys,
                ),
            )
        if defer:
            raise RenderNeeded(
                spec_id=spec_id,
                content_version=content_version,
                rows=stored.coverage.rows,
                options=resolution.options,
            )
        try:
            made = self._made(
                named,
                stored,
                options=resolution.options,
                revoked_under=resolution.revoked_under,
                stat_vars=resolution.stat_vars,
                trace_id=trace_id,
                pinned=resolution.pinned,
            )
        except RollupNotSummableError as refused:
            if not self._folds_implied(resolution):
                raise
            self._record_refusal(
                spec_id, content_version, resolution.options, _sum_refused(refused)
            )
            return None
        return self._finished(resolution, made)

    @staticmethod
    def _folds_implied(resolution: _Resolution) -> bool:
        """Whether `resolution` reads the sum the planner implied, so a fold refusing it reads
        the root unsummed (`_record_refusal`), where a stated sum's refusal stands."""
        return resolution.implied is not None and resolution.sum_refused is None

    def _finished(self, resolution: _Resolution, root: ResolvedRoot) -> ResolvedRoot:
        """`root`, read as `resolution` says, with its recorded sum refusal, stored head and the
        file its request root pins, checked already (`_check_pin`).
        The `by` of a refused sum is kept by frame for the line `locate` logs."""
        if resolution.sum_refused is not None and resolution.implied is not None:
            self._refused_by[_frame_key(root)] = list(resolution.implied["by"])
        return _pinned_handle(
            replace(
                root,
                sum_refused=resolution.sum_refused,
                head=resolution.head,
                pinned=resolution.pinned,
            ),
            resolution.pinned if resolution.checked is not None else None,
        )

    def _in_memory(self, resolution: _Resolution, planned: UnstoredPlan) -> ResolvedRoot | None:
        """The root `resolution` reads with its rendering made in memory by the plan `planned`
        from the version's stored frame (`current.render_unstored`), storing nothing and reading
        no record, for a verification, which holds the reservation that prices it. A fold
        refusing the implied sum is kept on the source and answers `None`, so the next
        resolution reads the root unsummed.

        Raises:
            RootExpired: The version's stored frame cannot make the rendering.
            RuntimeError: The process has a ledger and the context holds no reservation of it
                (`current.render_unstored`).
        """
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        try:
            unstored = render_unstored(
                subject_id=spec_id,
                content_version=content_version,
                planned=planned,
                manifest=stored,
                deps=self._deps,
                coverage_snapshot=self._deps.coverage.snapshot(),
            )
        except RollupNotSummableError as refused:
            if not self._folds_implied(resolution):
                raise
            self._record_refusal(
                spec_id, content_version, resolution.options, _sum_refused(refused)
            )
            return None
        if unstored is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
                pin=resolution.pinned,
            )
        return self._finished(
            resolution,
            self._unstored(
                spec_id=spec_id,
                content_version=content_version,
                options=resolution.options,
                unstored=unstored,
                location=planned.location,
                stored=stored,
                stat_vars=resolution.stat_vars,
            ),
        )

    def _made(
        self,
        named: DatasetRoot,
        stored: Manifest,
        *,
        options: Mapping[str, Any],
        revoked_under: Sequence[str],
        stat_vars: Sequence[str] | None,
        trace_id: str | None,
        recheck: bool = False,
        pinned: RootPin | None = None,
    ) -> ResolvedRoot:
        """The root `named` reads with `options`, its rendering made now from the version's
        stored frame and stored (`current.head_rendering`). With `recheck`, a version a
        minting of them recorded since is read in its place (`_recorded_rendering`). A root
        that pins a file (`pinned`) refuses with it.

        Raises:
            HeadFrameUnreadable: As `_settle_unreadable_head`, when the render finds the
                servable stored frame's bytes missing or corrupt.
            _HeadSettledAgain: As `_settle_unreadable_head`.
            RootExpired: The version's stored frame cannot make the rendering.
            RollupNotSummableError: The door refuses the sum.
        """
        spec_id, content_version = named.spec_id, named.content_version
        mint = MintOptions.model_validate(options)
        unreadable: list[StoredArtifactLocation] = []
        recorded = (
            self._recorded_rendering(
                spec_id, content_version, mint, base=lambda: stored, revoked_under=revoked_under
            )
            if recheck
            else None
        )
        rendered = recorded if isinstance(recorded, Manifest) else None
        if rendered is None:
            rendered = head_rendering(
                subject_id=spec_id,
                content_version=content_version,
                deps=self._deps,
                options=mint,
                trace_id=trace_id,
                coverage_snapshot=self._deps.coverage.snapshot(),
                render=True,
                revoked_under=revoked_under,
                on_unreadable=unreadable.append,
            )
            self._mark_read(spec_id, content_version, rendered)
        if rendered is None and unreadable:
            self._settle_unreadable_head(
                spec_id,
                content_version,
                unreadable[0],
                reason="its stored frame is gone, so its rendering cannot be made",
                trace_id=trace_id,
                pinned=pinned,
            )
        if rendered is None or _data_artifact(rendered) is None:
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame has expired, so its rendering cannot be made",
                pin=pinned,
            )
        # A groupby sum or a party-totals cut that changed the frame answers its own version,
        # made from the version the root names.
        return self._resolved(
            spec_id=spec_id,
            content_version=rendered.content_version,
            options=options,
            manifest=rendered,
            base=content_version if rendered.content_version != content_version else None,
            stat_vars=stat_vars,
        )

    def _refusal_key(self, options: Mapping[str, Any]) -> _RefusalKey:
        """What a refused sum of `options` is recorded under: the SHA-256 of the options'
        RFC 8785 JSON, the serving code index and render format
        (`versions.rendering_stamp`), which the summable axes follow, the version of the
        sum's fold (`SUM_FOLD_VERSION`), which its preconditions follow, and the digest of the
        measurement-method classification the fold reads
        (`method_status.method_status_classes_digest`), which decides which methods a total
        may mix."""
        return _RefusalKey(
            options_sha256=hashlib.sha256(rfc8785.dumps(dict(options))).hexdigest(),
            rendered_under=rendering_stamp(self._deps.code_index.stamp.content_hash),
            fold_version=SUM_FOLD_VERSION,
            method_status=method_status_classes_digest(),
        )

    def _recorded_refusal(
        self, spec_id: str, content_version: str, options: Mapping[str, Any]
    ) -> dict[str, str] | None:
        """The `rollup_not_summable` an earlier read of the version `content_version` with
        `options` met under the serving stamp and fold: the one this source met, else the one
        the version's records hold, else `None`. It is read before any rendering is looked up,
        so a refused sum is never folded again under the same fold."""
        refusal = self._refusal_key(options)
        key = (spec_id, content_version, refusal)
        if key in self._sum_refused:
            return self._sum_refused[key]
        lister = self._deps.version_lister
        if lister is None:
            return None
        refused = lister.read_sum_refused(
            spec_id,
            content_version,
            options_sha256=refusal.options_sha256,
            rendered_under=refusal.rendered_under,
            fold_version=refusal.fold_version,
            method_status=refusal.method_status,
        )
        if refused is not None:
            self._sum_refused[key] = refused
        return refused

    def _record_refusal(
        self,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        refused: Mapping[str, str],
    ) -> None:
        """Keep on the source, and record on the version's records, that its read with
        `options` met `refused`, so the next pass and a later root read it unsummed with no
        fold. A verification (`render` false) and a failed write record nothing; the source
        still keeps it."""
        refusal = self._refusal_key(options)
        self._sum_refused[(spec_id, content_version, refusal)] = dict(refused)
        lister = self._deps.version_lister
        if lister is None or not self._render:
            return
        try:
            lister.record_sum_refused(
                spec_id,
                content_version,
                options_sha256=refusal.options_sha256,
                rendered_under=refusal.rendered_under,
                fold_version=refusal.fold_version,
                method_status=refusal.method_status,
                refused=refused,
                recorded_at=self._deps.now(),
            )
        except DatasetsStoreUnavailable:
            logger.warning(
                "Datasets: recording the refusal of a read of %r at %r failed; the read goes on",
                spec_id,
                content_version,
                exc_info=True,
            )

    def _fewest_rows(self, resolution: _Resolution) -> int:
        """The fewest rows the root `resolution`, waiting on its version's StatVars (`count`),
        can be read with once they are known, from records: the fewest any version records
        that a recorded minting with a groupby made from its version, under the serving code
        index and render format, leaving party totals out as the root does, or from the base
        a party-totals cut minted it from, which a sum of it reads (`_cut_base`). The rows the
        version records when no such version is recorded. A bound taken from it before the
        column is read refuses no tree the run computes, and the root, once read, is bounded
        again with what it reads (`analysis._computed_again`)."""
        named, stored = resolution.named, resolution.stored
        spec_id, content_version = named.spec_id, named.content_version
        rows = stored.coverage.rows
        lister = self._deps.version_lister
        if lister is None:
            return rows
        stamp = rendering_stamp(self._deps.code_index.stamp.content_hash)
        cut = bool(resolution.options.get("without_party_totals"))
        sources = [(content_version, cut)]
        if (base := self._cut_base(spec_id, content_version)) is not None:
            sources.append((base, True))
        for head, without_party_totals in sources:
            for version in lister.list_head_versions(spec_id, head_content_version=head):
                if not any(
                    minting.groupby is not None
                    and minting.without_party_totals == without_party_totals
                    for minting in mintings_rendered_under(
                        version, head_content_version=head, code_index_stamp=stamp
                    )
                ):
                    continue
                record = self._deps.snapshot_reader.read_version(spec_id, version.content_version)
                if record is not None and isinstance(record.facts, ManifestFacts):
                    rows = min(rows, cast(int, record.facts.coverage["rows"]))
        return rows

    def _refuse_summed_version(self, spec_id: str, content_version: str, stored: Manifest) -> None:
        """Refuse a root naming a version a StatVar sum recorded from a stored `latest` frame
        whose window spans several years, whatever rendering the root names
        (`recorded_rendering.refuse_summed_version`). A derived version's coverage is its
        base's, so only a version storing such a window reads its record and links.

        Raises:
            RollupNotSummableError: `content_version` is such a version.
        """
        window = stored.coverage.window
        if not latest_window_spans_years(window):
            return
        reader = self._deps.snapshot_reader
        refuse_summed_version(
            reader.read_version(spec_id, content_version),
            window,
            (
                location.rendering
                for location in reader.read_artifact_locations(spec_id, content_version)
            ),
        )

    def _cut_base(self, spec_id: str, content_version: str) -> str | None:
        """The base version of `content_version` when a party-totals cut minted it (its record
        names a base and `frame_summed` false), else `None`."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or version.base_content_version is None:
            return None
        return version.base_content_version if version.frame_summed is False else None

    def _contributing(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any]
    ) -> list[str] | None:
        """The StatVars with data in the dataset version `content_version`, as bare dcids,
        from records: those its `trace` counts observations for (`summed_refs`), or, for a
        trace that counts none, as a version minted before traces counted them records, those
        this source or an earlier read recorded, else, with no servable stored frame, every
        StatVar the trace resolved. `None` when only the stored frame names them, after the
        refusal the frame's records decide (`_stat_vars_frame`): the caller reads them
        (`_stored_stat_vars`) where it may read a frame.

        Raises:
            OverCeilingError: As `_stat_vars_frame`.
        """
        if (recorded := recorded_contributors(trace)) is not None:
            return recorded
        key = (spec_id, content_version)
        if key in self._stat_vars:
            return self._stat_vars[key]
        lister = self._deps.version_lister
        recorded = None if lister is None else lister.read_frame_stat_vars(spec_id, content_version)
        if recorded is None:
            if self._stat_vars_frame(spec_id, content_version) is not None:
                return None
            # No stored frame to read, so no read records any: the trace's StatVars are all
            # there is, as `_stored_stat_vars` answers.
            recorded = _resolved_stat_vars(trace)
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
                location, max_bytes=self._deps.settings.frame1_decode_max_bytes
            )
        return location

    def _stored_stat_vars(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any], *, rows: int
    ) -> list[str]:
        """The distinct `stat_var` cells of the stored frame of `content_version`, under the
        bounds of the sum that reads the same frame: a frame1 document past its decode bound
        refuses on its recorded size (`_stat_vars_frame`), and a canonical frame of more rows
        than `groupby_fold_max_rows` refuses on its Parquet row count
        (`refuse_past_fold_ceiling`), before any cell is decoded, as the sum's fold would. The
        frame is fetched and read inside a ledger reservation of its own, priced from its
        `rows` recorded rows (`pricing.stat_var_read`) and taken holding nothing, and a
        canonical frame is read for its `stat_var` column alone (`_distinct_stat_vars`). The
        cells read are recorded on the version's records (`VersionLister.record_frame_stat_vars`),
        except by a verification (`render` false).
        A version with no servable stored frame, or whose file is gone, names every StatVar its
        trace resolved, recording nothing: the read that needs the frame then refuses as
        `RootExpired`.

        Raises:
            Frame1PastDecodeBound: `bytes`, for a frame1 document past its bound.
            FoldPastCeiling: `rows`, for a canonical frame past the fold's.
            CapacityOverCeiling: `bytes`, the read's price passes the caller's class cap
                (`pricing.stat_var_read`).
            MintBackpressure, MintBackgroundDeclined: The reservation could not be taken
                (`admission.bounded_materialise_slot`).
        """
        resolved = _resolved_stat_vars(trace)
        location = self._stat_vars_frame(spec_id, content_version)
        if location is None:
            return resolved
        deps = self._deps
        fold_max_rows = deps.settings.groupby_fold_max_rows
        with bounded_materialise_slot(
            deps.materialise_ledger,
            charge=pricing.stat_var_read(location, rows=rows, ledger=deps.materialise_ledger),
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        ):
            cells = _distinct_stat_vars(
                location, artifact_store=deps.artifact_store, fold_max_rows=fold_max_rows
            )
        if cells is None:
            return resolved
        stat_vars = _bare_stat_vars(cells)
        lister = deps.version_lister
        if lister is not None and self._render:
            try:
                lister.record_frame_stat_vars(
                    spec_id, content_version, stat_vars=stat_vars, recorded_at=deps.now()
                )
            except DatasetsStoreUnavailable:
                logger.warning(
                    "Datasets: recording the StatVars of %r at %r failed; the read goes on",
                    spec_id,
                    content_version,
                    exc_info=True,
                )
        return stat_vars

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

    def _planned_unstored(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        stored: Manifest,
        *,
        pinned: RootPin | None,
    ) -> UnstoredPlan:
        """The plan of an in-memory rendering of `options` from the version
        `content_version`, whose manifest is `stored` (`current.plan_unstored`), read from
        records holding nothing, with the refusals they decide made: the render plan's, the
        decode bound, a charge past the caller's class cap and an expired stored frame. The
        plan holds the stored frame the rendering reads and the ledger bytes it holds. The
        root-row bound is the caller's (`analysis._bounded`).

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
                pin=pinned,
            )
        return planned

    def _deferred(
        self,
        root: DatasetRoot,
        stored: Manifest,
        *,
        options: Mapping[str, Any],
        content_version: str,
        revoked_under: Sequence[str],
        stat_vars: Sequence[str] | None,
        rendering_keys: Sequence[str] = (),
    ) -> ResolvedRoot:
        """The root `root` reads with `options`, the version `content_version` its records
        name (the version `root` names, or the version a minting recorded from it), resolved
        from that version's record with no file read and rendered at `locate`, its sum counted
        over `stat_vars`, the StatVars of the version `root` names. A file of
        party-kind cells is named by the stamp a render under the serving code index writes
        (`versions.enrichment_stamp` over the version's roles), the stamp a read of the
        rendered file names. The root carries the facts the version's link of
        `rendering_keys` stores (`_linked_facts`), as a read of the file does, so keying checks a
        stored answer's record against the facts a run reading the file carries
        (`analysis.stored_answer`)."""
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
            stat_vars=stat_vars,
            linked=self._linked_facts(spec_id, content_version, rendering_keys, options),
        )
        return replace(
            resolved,
            source=_Deferred(
                root=root,
                options=dict(options),
                revoked_under=tuple(revoked_under),
                stat_vars=None if stat_vars is None else tuple(stat_vars),
            ),
        )

    def _offer_refills(
        self, spec_id: str, content_version: str, artifacts: Sequence[ArtifactEntryModel]
    ) -> None:
        """Hand the refill queue of `artifacts`, files of `{spec_id, content_version}` one of
        which `refill_due` names, to `deps.task_creates`, so its links read, operation row and
        task create run beside the request on the surface's pool, which no door joins. A
        create Cloud Run freezes once the response leaves, or one the full pool refuses,
        queues nothing, and the next read of the root queues it again. The queue
        runs under the request's origin catalogue, whose build id its row records."""
        deps = self._deps
        code_index = deps.code_index
        # The pool runs `queue` in an empty context, so the stamp is the request's own.
        stamp = deps.facts_stamp
        try:
            catalogue: Catalogue | None = current_catalogue()
        except CatalogueNotBound:
            catalogue = None

        def queue() -> None:
            with bound_catalogue(catalogue) if catalogue is not None else nullcontext():
                queue_served_refills(
                    deps,
                    subject_id=spec_id,
                    content_version=content_version,
                    artifacts=artifacts,
                    stamp=stamp,
                    enrichment_digest=code_index.enrichment_digest,
                )

        if deps.task_creates.offer(queue) is None:
            logger.info(
                "Datasets move facts refill of %r %r not queued: the task create pool is "
                "full; a later read queues it",
                spec_id,
                content_version,
            )

    def _linked_facts(
        self,
        spec_id: str,
        content_version: str,
        rendering_keys: Sequence[str],
        options: Mapping[str, Any],
    ) -> tuple[MoveFactsModel | None, bool]:
        """The move facts stored for the file the link of `rendering_keys` of `{spec_id,
        content_version}` links, whether or not it is still stored, under the serving key: the
        serving index's facts stamp and the version's judged digest
        (`move_facts.stored_judged`, `manifest_models.facts_row_under`), else `None`, and
        whether no row is stored under that key, which a refill may yet make a read of facts
        (`ResolvedRoot.facts_unread`). The version and its links are read in one transaction.
        A rendering of `options` that states no move facts (`render.states_move_facts`) reads
        no link."""
        if not rendering_keys or not states_move_facts(MintOptions.model_validate(options)):
            return None, False
        state = self._deps.snapshot_reader.read_version_state(spec_id, content_version)
        if state is None:
            return None, False
        location = next(
            (location for location in state.locations if location.rendering_key in rendering_keys),
            None,
        )
        judged = stored_judged(state.version)
        if location is None or judged is None:
            return None, False
        row = facts_row_under(
            location.move_facts,
            FactsKey(stamp=self._deps.facts_stamp, judged=judged),
        )
        facts = linked_move_facts(row, subject_id=spec_id, artifact_digest=location.artifact_digest)
        return facts, row is None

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
        analysis root read in that rendering (`_read_of`). It is the newest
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

        A `groupby` sum of a stored `latest` frame whose window spans several years refuses
        before any recorded version is read (`groupby.refuse_stored_mixed_latest_sum`).

        Raises:
            SnapshotRevoked: `base` found the dataset version revoked.
            RollupNotSummableError: `options` sums the StatVars of such a frame.
        """
        found = self._recorded_lookup(
            spec_id, content_version, options, base=base, revoked_under=revoked_under
        )
        recorded, write = self._recorded_read(spec_id, content_version, found, unserved=unserved)
        write()
        return recorded

    def _recorded_read(
        self,
        spec_id: str,
        content_version: str,
        found: _Recorded | None,
        *,
        unserved: bool,
        file_held: bool = False,
    ) -> tuple[Manifest | _Unserved | None, Callable[[], None]]:
        """What `found`, the recorded version `_recorded_lookup` found for `content_version`,
        serves (`_recorded_rendering`), beside the writes a read of it makes, not yet made, so
        a root that pins a file is checked before any of them (`_check_pin`): the read marked
        (`_mark_read`, `_mark_unserved`) and the files it reads renewed (`_renew_expiring`).
        A version whose stored frame is not served serves nothing, unless a pin is checked
        against the rendering's file (`file_held`) and the version still links and serves
        it."""
        if found is None:
            return None, _no_write
        deps, recorded, stored, frame = self._deps, found.version, found.stored, found.frame
        # A version an earlier render format wrote renders another version now, so only a
        # version of the serving format is read before its rendering is made again. Its files
        # past retention say so as well as the ones still served.
        unserved = unserved and not _holds_earlier_format(
            [*stored.servable, *stored.aged_out],
            enrichment_digest=deps.code_index.enrichment_digest,
        )
        marked = partial(self._mark_unserved, spec_id, content_version, recorded, found.keys)
        left = _Unserved(recorded.content_version, found.keys) if unserved else None
        # The manifest is built only for a version that serves its frame or a checked pin.
        artifact = None if frame is None and not file_held else _data_artifact(found.manifest)
        if frame is None and artifact is None:
            return left, marked if unserved else _no_write
        if artifact is None:
            assert frame is not None, "a version with no file of the rendering serves its frame"
            # The frame is served though the rendering's file is not, so the frame a later
            # render reads is renewed as a served rendering's is.
            renewed = partial(self._renew_expiring, spec_id, recorded.content_version, frame)

            def renewed_and_marked() -> None:
                renewed()
                if unserved:
                    marked()

            return left, renewed_and_marked
        rendering = dict(artifact.rendering)
        last_read = next(
            (
                link.read_at.get(content_version)
                for link in recorded.links
                if dict(link.rendering) == rendering
            ),
            None,
        )

        def served() -> None:
            if not read_recently(last_read, now=found.now):
                self._mark_read(spec_id, content_version, found.manifest)
            self._renew_expiring(
                spec_id,
                recorded.content_version,
                *(() if frame is None else (frame,)),
                *(loc for loc in stored.servable if dict(loc.rendering) == rendering),
            )

        return found.manifest, served

    def _recorded_lookup(
        self,
        spec_id: str,
        content_version: str,
        options: MintOptions,
        *,
        base: Callable[[], Manifest],
        revoked_under: Sequence[str],
    ) -> _Recorded | None:
        """The newest version a link of the minting of `options` records as rendered from
        `content_version` under the serving code index and render format, read with no write
        (`_recorded_rendering` makes the writes a read of it makes). `None` for a rendering
        that mints nothing, when no version is recorded so, and when it is revoked under
        `revoked_under`.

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
        refuse_stored_mixed_latest_sum(minting.groupby, base().coverage.window)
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
        return self._recorded_state(spec_id, recorded, tuple(keys), revoked_under=revoked_under)

    def _recorded_state(
        self,
        spec_id: str,
        recorded: HeadVersion,
        keys: tuple[str, ...],
        *,
        revoked_under: Sequence[str],
    ) -> _Recorded | None:
        """The recorded version `recorded`, whose rendering's links are keyed by `keys`, with
        its servable state read now (`_recorded_lookup`): `None` when it is revoked under
        `revoked_under`."""
        deps = self._deps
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
        frame = servable_frame_location(stored.servable, now=now)
        narrowed = partial(
            servable_snapshot_manifest,
            stored,
            id=spec_id,
            content_version=recorded.content_version,
            now=now,
            settings=deps.settings,
            rendering_keys=lambda _: keys,
            enrichment_digest=deps.code_index.enrichment_digest,
            move_facts_stamp=deps.facts_stamp,
            code_index=deps.code_index,
        )
        return _Recorded(
            version=recorded,
            keys=keys,
            stored=stored,
            frame=frame,
            narrowed=narrowed,
            now=now,
        )

    def _mark_unserved(
        self,
        spec_id: str,
        content_version: str,
        recorded: HeadVersion,
        keys: Sequence[str],
    ) -> None:
        """Record the read from `content_version` of `recorded`, whose rendering keyed by
        `keys` is not served (`_Unserved`), from the links in hand
        (`render_ahead.mark_recorded_read`), so render ahead keeps rendering what stored
        answers still read. A request marks each such read once (`CarriedReads`)."""
        lister = self._deps.version_lister
        key = ("unserved", spec_id, content_version, recorded.content_version, tuple(keys))
        if lister is not None and self._render and self._carried.first(key):
            mark_recorded_read(
                lister,
                subject_id=spec_id,
                recorded=recorded,
                head_content_version=content_version,
                rendering_keys=keys,
                enrichment_digest=self._deps.code_index.enrichment_digest,
                now=self._deps.now(),
            )

    def _renew_expiring(
        self, spec_id: str, content_version: str, *locations: StoredArtifactLocation
    ) -> None:
        """Queue the renewal of each of `locations`, linked under `{spec_id, content_version}`,
        whose working-tier retention ends within the renewal margin
        (`operations.renewal.renew_if_expiring`), once per request (`CarriedReads`). A
        verification (`render` false) queues nothing."""
        if not self._render:
            return
        for location in locations:
            # A location renewed since, with a later `stored_at`, is judged again.
            key = (
                "renew",
                spec_id,
                content_version,
                location.artifact_digest,
                (location.tier, location.stored_at.isoformat()),
            )
            if not self._carried.first(key):
                continue
            renew_if_expiring(
                self._deps, location, subject_id=spec_id, content_version=content_version
            )

    def _mark_read(self, spec_id: str, content_version: str, manifest: Manifest | None) -> None:
        """Record a read of the rendering `manifest` lists as made from the dataset version
        `content_version`, which a render ahead reads (`render_ahead.mark_root_read`). A
        rendering that minted no version of its own, and none at all, record nothing, and a
        verification (`render` false) writes nothing. A request marks each read once, however
        many passes and sources read it (`CarriedReads`)."""
        lister = self._deps.version_lister
        if lister is None or manifest is None or not self._render:
            return
        key = (
            "read",
            spec_id,
            content_version,
            manifest.content_version,
            tuple(sorted(artifact.artifact_digest for artifact in manifest.artifacts)),
        )
        if not self._carried.first(key):
            return
        mark_root_read(
            lister,
            subject_id=spec_id,
            head_content_version=content_version,
            manifest=manifest,
            enrichment_digest=self._deps.code_index.enrichment_digest,
            now=self._deps.now(),
        )

    def _stored_profile(self, spec_id: str, content_version: str) -> OutputProfile | None:
        """The stored output profile of the version `content_version`, from its record, `None`
        for a version stored without one or holding no manifest facts."""
        version = self._deps.snapshot_reader.read_version(spec_id, content_version)
        if version is None or not isinstance(version.facts, ManifestFacts):
            return None
        return stored_output_profile(version.facts)

    def _resolved(
        self,
        *,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        manifest: Manifest,
        base: str | None = None,
        stamp: str | None = None,
        stat_vars: Sequence[str] | None,
        linked: tuple[MoveFactsModel | None, bool] | None = None,
    ) -> ResolvedRoot:
        """The root `manifest`, the version `content_version`, read with `options`. A groupby's
        version names `base`, the dataset version it was made from, else its record's base,
        and counts what it summed over `stat_vars`, the StatVars with data in the dataset
        version it renders (`_Resolution.stat_vars`). `stamp` names a file `manifest` does not
        list (`_root`), whose file holds `linked`, its facts and whether they are unread
        (`_linked_facts`), else the root carries the facts `manifest` states, unread when a
        listed file may yet be refilled. A file `manifest` lists with no move facts row under
        the serving key queues their refill
        (`operations.move_facts_refill.queue_served_refills`), so a render that left them
        unread, a refill whose first queue failed, and a file read under another code index or
        judged record are queued by the next read of the root; a verification (`render` false)
        queues nothing. The queue runs off the request (`_offer_refills`)."""
        if self._render and any(refill_due(entry) for entry in manifest.artifacts):
            self._offer_refills(spec_id, content_version, manifest.artifacts)
        artifact = _data_artifact(manifest) if _reads_file(options) else None
        root = _root(
            spec_id=spec_id,
            content_version=content_version,
            options=options,
            artifact=artifact,
            rows=manifest.coverage.rows,
            source=None if artifact is None else _FrameLayoutFile(artifact),
            stamp=stamp,
            move_facts=linked[0]
            if linked is not None and linked[0] is not None
            else manifest.move_facts,
            facts_unread=linked[1]
            if linked is not None
            else any(refill_due(listed) for listed in manifest.artifacts),
            groups=_recorded_groups(
                manifest, profile=self._stored_profile(spec_id, manifest.content_version)
            ),
            reporters_summed=root_reporters_summed(manifest.warnings),
            trace=manifest.trace,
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
            assert stat_vars is not None, "a groupby is resolved with its version's StatVars"
            contributors = self._selected(stat_vars, options["groupby"])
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
        location: StoredArtifactLocation,
        stored: Manifest,
        stat_vars: Sequence[str] | None,
    ) -> ResolvedRoot:
        """The root `unstored`, a rendering of the version `content_version` whose manifest is
        `stored`, renders: read from its frame-layout bytes when the root names `columns`, else
        from the derived version's canonical frame it made, else, when the rendering answers
        the version read, from that version's stored frame at `location`, the one the
        rendering's plan located, so `locate` reads no record. A groupby names the StatVars it
        summed as a stored rendering does (`stat_vars_summed`)."""
        columns = bool(options.get("columns"))
        answers_read = "groupby" not in options or unstored.content_version == content_version
        source: _Handle
        if columns:
            source = _UnstoredFrameLayout(unstored.data)
        elif unstored.frame is not None:
            source = _UnstoredFrame(unstored.frame)
        else:
            source = _LocatedFrame(location)
        root = _root(
            spec_id=spec_id,
            content_version=unstored.content_version,
            options=options,
            artifact=unstored.artifact if columns else None,
            rows=unstored.rows,
            source=source,
            base_content_version=_listed_base(options, content_version),
            # The rendering's facts, as a stored root carries its rendering's.
            move_facts=unstored.artifact.move_facts if unstored.artifact is not None else None,
            facts_unread=unstored.artifact is not None and refill_due(unstored.artifact),
            # A root rendered in memory is priced by its plan with no groups before it renders
            # (`analysis._verification_ask`), so it bounds none. A rendering answering the
            # version read keeps the version's own `reporters_summed`, as its servable file's
            # root does (`_resolved`).
            reporters_summed=root_reporters_summed(unstored.warnings)
            or (answers_read and root_reporters_summed(stored.warnings)),
            trace=stored.trace,
        )
        if answers_read:
            return root
        assert stat_vars is not None, "a groupby is resolved with its version's StatVars"
        contributors = self._selected(stat_vars, options["groupby"])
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
        frame1 document past `DatasetsBuildSettings.frame1_decode_max_bytes` refused on its
        recorded size. A root read from its frame-layout file, or from a rendering a
        verification made in memory, returns as it is. A root resolved from records
        (`_Deferred`) renders here (`_rendered`). A source that renders logs one
        `datasets_analysis_root_sum_refused` line for a root it reads unsummed because the door
        refused its implied sum.

        Raises:
            RootExpired: The version has no servable stored frame.
            SnapshotRevoked: The version is taken down, met by the render.
            AnalysisPending: The render names another frame than the root was keyed on.
            OverCeilingError: `bytes`, for a frame1 document past the bound.
        """
        try:
            located = self._located(root)
        except SnapshotRevoked as revoked:
            pin = None if root.pinned is None else root.pinned.artifact_digest
            if (pinned := _pinned_revocation(revoked, pin)) is None:
                raise
            raise pinned from revoked
        by = self._refused_by.get(_frame_key(root))
        if self._render and root.sum_refused is not None and by is not None:
            _log_sum_refused(
                spec_id=root.dataset.spec_id,
                content_version=root.dataset.content_version,
                by=by,
                refused=root.sum_refused,
            )
        return located

    def _rendered(self, root: ResolvedRoot, deferred: _Deferred) -> ResolvedRoot:
        """`root`, resolved from records (`_deferred`), with its rendering made now and read
        through it, as a dataset root naming the same version renders it. A render that names
        another frame than `root` was keyed on has recorded the version it made, so the
        request is keyed again on a retry: it answers pending with no operation. A render that
        finds the head version's stored frame gone settles the head once more and renders again
        (`_settle_unreadable_head`).

        Raises:
            AnalysisPending: The render names another frame than `root`, with no operation
                and `_RENDERED_ANEW_RETRY_AFTER_S`, or as `_settle_unreadable_head`.
            HeadFrameUnreadable: As `_settle_unreadable_head`.
            RootExpired: The version's stored frame cannot make the rendering.
        """
        named = deferred.root
        stored = load_stored(
            subject_id=named.spec_id,
            content_version=named.content_version,
            deps=self._deps,
            include_artifacts=False,
            revoked_under=deferred.revoked_under,
        )
        made = partial(
            self._made,
            named,
            stored,
            options=deferred.options,
            revoked_under=deferred.revoked_under,
            stat_vars=deferred.stat_vars,
            trace_id=None,
            recheck=True,
            pinned=root.pinned,
        )
        try:
            rendered = made()
        except _HeadSettledAgain:
            rendered = made()
        if rendered.frame != root.frame:
            _log_rendered_anew(root, rendered)
            raise AnalysisPending(operations=(), retry_after_s=_RENDERED_ANEW_RETRY_AFTER_S)
        # A render whose file states no facts leaves those the records stated.
        carried = rendered.carried if rendered.carried is not None else root.carried
        return replace(
            root,
            source=rendered.source,
            carried=carried,
            facts_unread=carried is None and rendered.facts_unread,
        )

    def _located(self, root: ResolvedRoot) -> LocatedRoot:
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
                pin=root.pinned,
            )
        refuse_frame1_past_decode_bound(
            location, max_bytes=self._deps.settings.frame1_decode_max_bytes
        )
        return LocatedRoot.of(
            replace(root, source=_LocatedFrame(location)),
            read_bytes=pricing.root_read_bytes(location, rows=root.rows or 0),
        )

    def _settle_unreadable_head(
        self,
        spec_id: str,
        content_version: str,
        location: StoredArtifactLocation,
        *,
        reason: str,
        trace_id: str | None,
        pinned: RootPin | None,
    ) -> None:
        """Settle `spec_id`'s head once more with `location`'s frame named unusable
        (`settle_head`), so the head rebuilds and stores its frame again, when
        `content_version` is the version this source read for `spec_id`'s newest roots and
        the source settles heads, the first time this request meets it. A rebuild that names
        the same version has stored its frame again, so the caller reads it again. One that
        names another version answers pending, as a render that names another frame does
        (`_rendered`), since roots resolved before may have read the earlier version and a
        request reads one version of a dataset: a retry keys it on the new one. A source given
        `settled`, or one that settled the head again already, refuses as
        `_refuse_unreadable_head`. Any other version returns, for the caller's own refusal.

        Raises:
            _HeadSettledAgain: The head was settled again at the same version.
            AnalysisPending: The head settled again names another version, with no operation
                and `_RENDERED_ANEW_RETRY_AFTER_S`; or as `_settled`.
            HeadFrameUnreadable: As `_refuse_unreadable_head`.
            RefreshRebuildFailed: As `_settled`.
        """
        if (
            self._versions.get(spec_id) != content_version
            or not self._settles
            or spec_id in self._settled_again
        ):
            self._refuse_unreadable_head(
                spec_id, content_version, location, reason=reason, pinned=pinned
            )
            return
        self._settled_again.add(spec_id)
        served = served_spec(spec_id=spec_id, deps=self._deps, trace_id=trace_id)
        settled = _settled(
            served, deps=self._deps, trace_id=trace_id, unusable=location.artifact_digest
        )
        if settled != content_version:
            raise AnalysisPending(operations=(), retry_after_s=_RENDERED_ANEW_RETRY_AFTER_S)
        raise _HeadSettledAgain(spec_id)

    def _refuse_unreadable_head(
        self,
        spec_id: str,
        content_version: str,
        location: StoredArtifactLocation,
        *,
        reason: str,
        pinned: RootPin | None,
    ) -> None:
        """Refuse `HeadFrameUnreadable` naming `location`, and the file a pinned root pins
        (`pinned`), when `content_version` is the version
        this source read for `spec_id`'s newest roots, whose head a settle can rebuild. Any
        other version returns, for the caller's own refusal.

        Raises:
            HeadFrameUnreadable: As above.
        """
        if self._versions.get(spec_id) != content_version:
            return
        raise HeadFrameUnreadable(
            spec_id=spec_id,
            content_version=content_version,
            artifact_digest=location.artifact_digest,
            reason=reason,
            pin=pinned,
        )

    def read(self, root: LocatedRoot) -> Frame:
        """The frame of `root` as `locate` returned it.

        A read runs inside the run's reservation, where a rebuild would reserve inside it, so
        a gone frame of a head version refuses here whether or not the source settles heads.

        Raises:
            HeadFrameUnreadable: As `_refuse_unreadable_head`, for a stored frame that is gone.
            RootExpired: Its file or stored frame is gone.
            TypeError: `root` is not located.
        """
        handle = root.source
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
            assert handle.pin is None or handle.artifact.artifact_digest == handle.pin, (
                "a root reads only the file its pin names"
            )
            try:
                data = store.get(
                    artifact_digest=handle.artifact.artifact_digest, tier=Tier(handle.artifact.tier)
                )
            except ArtifactNotFoundError:
                raise RootExpired(
                    spec_id=spec_id,
                    content_version=content_version,
                    reason="its file is gone",
                    pin=root.pinned,
                ) from None
            return frame_from_frame_layout(data)
        location = handle.location
        try:
            data = store.get(artifact_digest=location.artifact_digest, tier=Tier(location.tier))
        except ArtifactNotFoundError:
            self._refuse_unreadable_head(
                spec_id,
                content_version,
                location,
                reason="its stored frame is gone",
                pinned=root.pinned,
            )
            raise RootExpired(
                spec_id=spec_id,
                content_version=content_version,
                reason="its stored frame is gone",
                pin=root.pinned,
            ) from None
        return read_stored_frame(
            data, media_type=location.media_type, digest=location.artifact_digest
        )

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        record = self._recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        return None if record is None else record.body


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


def _settled(
    served: StoredDefinition,
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
    inline: bool = True,
    judged: JudgedHead | None = None,
) -> str:
    """The dataset version a newest root of `served` reads once its head is settled
    (`doors.definition.settle_head`, given `unusable`, `inline` and `judged`).

    Raises:
        AnalysisPending: The rebuild runs past the inline budget, or is not run inline,
            naming its operation.
        RefreshRebuildFailed: The rebuild failed and will not be retried.
    """
    try:
        return settle_head(
            stored=served,
            deps=deps,
            trace_id=trace_id,
            unusable=unusable,
            inline=inline,
            judged=judged,
        )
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
    heads: Mapping[str, str],
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The dataset version each newest dataset `heads` names reads, each head settled in turn
    (`_settled`), for a request keyed by a source given `settled` (`HeadsUnsettled`). `heads`
    maps each served id to an id a root posted it under. The posted id is resolved again here,
    and each version is filed under the served id that resolution names, the definition it
    settled, so a registry change since keying files no version under a definition it was
    not read from, and two posted ids that now name one definition settle it once. `unusable`
    maps a served id to the digest of a stored frame of its head's version a read found missing
    or corrupt, so that head rebuilds (`HeadFrameUnreadable`).

    Every head is judged first, a kept head's frame renewed when aged and nothing rebuilt
    (`doors.definition.judge_head`). The first `analysis_settle_inline_rebuilds` heads that
    need a rebuild then rebuild inline, and every other one submits its rebuild as an
    operation before they start, so one request's settle does a bounded share of inline work
    while its operations run; at 0 every rebuild is submitted. Every head is settled before a
    pending one answers, so one pending answer names every rebuild the request waits on.

    Raises:
        AnalysisPending: A rebuild runs past the inline budget or past the inline rebuilds,
            every such rebuild named.
        RefreshRebuildFailed: A rebuild failed and will not be retried.
        As `served_spec` and `settle_head`.
    """
    settled: dict[str, str] = {}
    pending: list[AnalysisPending] = []
    # Two posted ids a registry change has moved to one served definition settle it once.
    distinct: dict[str, StoredDefinition] = {}
    for posted in heads.values():
        stored = served_spec(spec_id=posted, deps=deps, trace_id=trace_id)
        distinct.setdefault(stored.spec_id, stored)
    served = list(distinct.values())
    judged = [
        judge_head(
            stored=stored,
            deps=deps,
            trace_id=trace_id,
            unusable=(unusable or {}).get(stored.spec_id),
        )
        for stored in served
    ]
    kept = [index for index, head in enumerate(judged) if head.version is not None]
    cold = [index for index, head in enumerate(judged) if head.version is None]
    inline = cold[: deps.settings.analysis_settle_inline_rebuilds]
    for index in [*kept, *cold[len(inline) :], *inline]:
        stored = served[index]
        try:
            settled[stored.spec_id] = _settled(
                stored,
                deps=deps,
                trace_id=trace_id,
                unusable=(unusable or {}).get(stored.spec_id),
                inline=index in inline,
                judged=judged[index],
            )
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
    "CarriedReads",
    "LiveRootSource",
    "frame_from_frame_layout",
    "frame_ref_for",
    "frame_stat_vars",
    "newest_spec_version",
    "record_options",
    "requests_kinds",
    "settle_heads",
    "stat_vars_frame",
]
