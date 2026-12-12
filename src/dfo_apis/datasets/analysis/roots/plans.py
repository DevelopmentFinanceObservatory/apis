from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cached_property
from typing import Any, Literal, cast

import rfc8785
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN

from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_PREFIX,
    STAT_VAR_WORD,
    DatasetRoot,
    PinnedFileReplaced,
    PinnedRootRevoked,
    ResolvedRoot,
    RootPin,
    StoredHead,
    role_scope_of,
)
from dfo_apis.datasets.frames.default_enrichment import (
    KIND_COLUMNS,
    coverage_roles,
    with_default_enrichment,
)
from dfo_apis.datasets.frames.frame_name import is_statistics_rendering
from dfo_apis.datasets.frames.groupby import recorded_stat_var_bound, selected_contributors
from dfo_apis.datasets.render.renditions import (
    servable_frame_location,
)
from dfo_apis.datasets.render.reshape import refuse_past_fold_ceiling
from dfo_apis.datasets.serving.reads.frame_rendering import UnstoredFile
from dfo_apis.datasets.serving.reads.move_facts_refill import refill_due
from dfo_apis.datasets.versions.manifests.contributors import _counts_recorded
from dfo_apis.datasets.versions.manifests.manifest import provenance_refs_of, source_refs_of
from dfo_apis.datasets.versions.storage.version_store import rendering_key_under
from dfo_apis.datasets.wire.models.manifest import (
    ArtifactEntryModel,
    CoverageModel,
    Manifest,
    MoveFactsModel,
    WarningModel,
)
from dfo_apis.datasets.wire.records.versions import (
    EARLIER_RENDER_FORMATS,
    NO_PARTY_ROLE,
    RENDER_FORMAT,
    SUM_RULE,
    HeadVersion,
    holds_frame_cells,
    party_role_names,
    sums,
)
from dfo_apis.datasets.wire.refusals.store_errors import (
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.datasets.wire.warnings import REPORTERS_SUMMED
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    ServableVersion,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration, summable_axes
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

__all__ = [
    "CarriedReads",
    "RequestFacts",
    "frame_ref_for",
    "frame_stat_vars",
    "record_options",
    "requests_kinds",
    "stat_vars_frame",
]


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
    `{spec_id, content_version}` is named by: the version's pair with none of them, else
    `cv_` and 32 hex digits of the SHA-256 of the RFC 8785 form of `{"columns": sorted,
    "content_version"}`, with `groupby` when set, its `by` sorted, `"without_party_totals":
    true` when the cut is asked for, the `enrichment_stamp` of its file when the columns ask
    for kinds, `"render_format": versions.RENDER_FORMAT` when `columns` is not empty, and
    `"sum_rule": versions.SUM_RULE` when `groupby` is set (`versions.sums`).

    data-mcp names a frame by another pair, from the columns, the content version, the
    groupby, the cut, the enrichment stamp and the digest of the file it read, with no render
    format or sum rule (dfo-ai `common.materialisation.frame_name.frame_ref_for`). The two
    keys differ by design: data-mcp reads neither of this build's constants, and this build
    has no file digest for a deferred root (`LiveRootSource._deferred`). A join across the
    services keys on a root's identity (`dfo_analysis_engine.spec.recipe.root_identity`) and
    options, never on a frame pair.

    The pair names what a recipe replays: a cut that leaves nothing out serves its base
    version, and the frame read with it is still named apart from the frame read without it,
    since the two replay differently once the data has party totals. A root with `columns`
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
    named before its name included one, with no `render_format` or `sum_rule` member, so a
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
    """The `groupby` a root read with no stated one is read with, from the statistical variables with data
    in its version, `stat_vars` as bare dcids (`LiveRootSource._contributing`), and the words
    the steps over it name: none when the words name `stat_var` or there are fewer than two
    statistical variables, else `{by, op: "sum"}`, `by` `time_period` and the summable axes those statistical variables
    decode (`dfo_data_tools.indexes.code_index` declarations) that the words name, as the axis or as its
    `stat_var_<axis>` column, sorted as `mint_options` sorts a stated `by`: the groupby a
    caller following the refusal's summed read states. The datasets door sums every other
    summable axis away, and `stat_var` with them (conformance C120).

    `codes`, the code dcids the filters over the root keep on each axis
    (`analysis.PlannedRoot`), becomes the groupby's `codes` on each axis `by` keeps, sorted and
    each once as `GroupbyOptions` has them, so the sum reads only the statistical variables whose rows
    those filters keep (conformance C120b); a groupby keeping none of their axes has none, and
    neither has one selecting none of `stat_vars` (`selected_contributors`), whose sum would be
    empty where the filter over the unselected sum lists the values its column has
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
    """How many statistical variables a groupby rendering summed into its version, whose record is
    `version`: the count a stored `stat_vars_summed` warning states (`rendered`), else
    `contributors`, the statistical variables with rows in the dataset version it renders that its
    `groupby.codes` selection keeps, the ones the renderer sums
    (`GroupbyCollapseRendering.contributing_member_count`). 0 under two. 0 too
    when the record indicates the frame summed nothing, as for a version with no base version or a
    derived one whose `frame_summed` is false, and when the groupby `adds` nothing, a re-key
    keeping each `StatVar` in a separate tuple (`groupby.adds_stat_vars`). A missing record or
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
    (`dfo_data_tools.materialise.run.composite`), else `None`."""
    refs = {
        facet.get("ref")
        for facet in trace.get("facets") or ()
        if isinstance(facet, Mapping) and facet.get("axis") == "provenance"
    }
    ref = refs.pop() if len(refs) == 1 else None
    return index.composite(ref) if isinstance(ref, str) else None


def _listed_base(options: Mapping[str, Any], base: str) -> str | None:
    """The dataset version a root read with `options` names as its rendering's base: `base`,
    the version a groupby sums, for a sum of every `StatVar`, which keeps the dataset's periods
    and entities. A party-totals cut, and a sum whose groupby selects `codes`, can each leave a
    period or an entity out, so a rendering that cuts or selects names no base and is matched
    to no dataset version (conformance C121f)."""
    groupby = options.get("groupby")
    if groupby is None or options.get("without_party_totals") is True or groupby.get("codes"):
        return None
    return base


def _with_summed(root: ResolvedRoot, count: int, named: Sequence[str]) -> ResolvedRoot:
    """`root` with the `count` statistical variables its groupby summed, `named` as far as its trace names
    them."""
    if not count:
        return root
    return replace(root, summed_count=count, stat_vars_summed=tuple(named))


def _rendered_count(manifest: Manifest) -> int | None:
    """The count of statistical variables with rows the renderer summed into a groupby rendering, as the
    `stat_vars_summed` warning a version stored while collapses raised one includes, `None`
    when it includes none."""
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
    """Whether a root version's `warnings` have `reporters_summed`: its groupby sum added the
    rows of two or more reporting organisations of a dataset declaring
    `members_report_overlapping_accounts` (`groupby.ReporterCheck`). The code determines, so a
    warning stored under any wording of its message reads alike."""
    return any(warning.code == REPORTERS_SUMMED for warning in warnings)


_DCID = "dcid:"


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
    `revoked_under`, counting `stat_vars` as the version's statistical variables."""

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


@dataclass
class RequestFacts:
    """What one request's sources learned besides records, shared by every source the request
    makes (`CarriedReads.facts`), each true of a dataset version whatever the request's fate:
    `stat_vars`, the statistical variables each old-trace dataset version has rows for, by (spec id,
    version), as a source read them from records or its stored frame, so a later source, the
    run prepared again after its keying among them, reads none again; and `sum_refused`, each
    refused sum a source met or read, by (spec id, version, and what
    `LiveRootSource._refusal_key` keys its record by), so no source folds it again."""

    stat_vars: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    sum_refused: dict[tuple[str, str, _RefusalKey], dict[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class RootPlan:
    """What the records say of a root (`LiveRootSource._planned`): `named`, the dataset
    version it reads, whose manifest is `stored`, judged for revocation under
    `revoked_under`; `options`, the mint options it is read with, summed as the planner
    implies (`implied`), unsummed when that sum's refusal is recorded (`sum_refused`);
    `stat_vars`, the version's statistical variables with data, known whenever the options have a groupby
    or path words may imply one; and `head`, the stored head under `latest: "stored"`.

    `render` says what the records leave open:

    - `none`: `served`, the stored frame or a stored rendering, serves the read.
    - `same_version`: the record is known, `version` the version it names, and its rendering
      is made before it is read; `rendering_keys` are the keys of that rendering's links,
      whose stored move facts the root includes (`LiveRootSource._linked_facts`).
    - `new_version`: a sum or party-totals cut no servable record names, whose version is known
      once it is rendered.
    - `count`: the version's statistical variables, and so its options, are known once its stored frame's
      `stat_var` column is read.

    `pinned` is the file the request root pins, and its verdict, decided from the link of the
    rendering the root names (`LiveRootSource._pinned_link`), is either `pin_linked`, the
    rendering listing the pinned file that a read of that rendering reads
    (`LiveRootSource._read_of`), with `pin_effects`, the writes that read makes, or
    `pin_refused`, the refusal (`_pin_verdict`). `pin_linked` is set only for a root that
    reads the pinned file. A sum the planner implies, a cut read from its base and a root that
    reads a stored frame include the pin with neither: the pin vouches for the version at
    resolution, and the read is performed as the unpinned root's is. A plan with
    `pin_refused` reads nothing more and waits on no fact, and `LiveRootSource._final` raises
    it. For a party-totals cut, defer the refusal until the plan reads the cut's rows unsummed,
    and drop it if the plan sums them from the base. A pin-refused root does not make any read,
    mark or renewal, and may still have written the facts an earlier plan of it learned,
    which remain valid whatever the request's fate: a head settled (`settle_head`) and a sum the fold
    refused (`record_sum_refused`).

    The writes the plan's reads make (`_Effect`) are applied as its planning ends, a refusal or
    a failure included (`LiveRootSource._planned`)."""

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
    pin_linked: Manifest | None = None
    pin_effects: tuple[_Effect, ...] = ()
    pin_refused: PinnedFileReplaced | None = None


@dataclass(frozen=True)
class Needs:
    """A fact a root's plan waits on (`LiveRootSource._planned`), acquired
    (`LiveRootSource._acquire`) before the root is planned again: `head`, the settle of the
    newest dataset `served` names; `stat_vars`, the statistical variables of the version `plan` reads, from
    its stored frame's `stat_var` column; `render`, the rendering `plan` names, made and stored,
    or made in memory by a verification."""

    kind: Literal["head", "stat_vars", "render"]
    plan: RootPlan | None = None
    served: StoredDefinition | None = None


class _SettleNeeded(Exception):
    """A newest root's head that only a settle names the version of (`Needs`, `head`)."""

    def __init__(self, served: StoredDefinition) -> None:
        super().__init__(served.spec_id)
        self.served = served


# The most plans one root's resolution makes: one for each fact it may acquire, then the final
# plan. A root acquires at most five: a newest root's head settled, the statistical variables of the version
# it names, and of that version's base where a party-totals cut minted it (`_cut_base`), which
# a newest root's version passes through as any other, a sum rendered, and the root rendered
# unsummed once the sum is refused. A render that settles the head again renders once more
# within the same acquisition (`_HeadSettledAgain`).
_MOST_PLANS = 6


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


type _MarkKey = tuple[str, str, str, str, tuple[str, ...]]
"""A write a read makes once per request: its kind, a rendering read marked for render ahead
(`LiveRootSource._read_marked`), a recorded version whose rendering is not served
(`LiveRootSource._unserved_marked`), a file renewed (`LiveRootSource._renewals`), a move
facts refill offered, or the read of listed files offered (`LiveRootSource._refills`); the Spec and dataset version read from; then
the version and files of the rendering read, the recorded version and its rendering keys left
unserved, the renewed file's digest with its tier and `stored_at`, or no version and the files
whose refill or read is offered."""


@dataclass(frozen=True)
class _Effect:
    """A write a root's read makes, named by `key` and made by `run`, which a request makes
    once whichever source or plan reads the root (`CarriedReads.apply`)."""

    key: _MarkKey
    run: Callable[[], None]


class CarriedReads:
    """The reads one request marked for render ahead (`LiveRootSource._read_marked`,
    `LiveRootSource._unserved_marked`), the files it renewed (`LiveRootSource._renewals`) and
    the refills it offered (`LiveRootSource._refills`), each an `_Effect` applied here
    (`apply`), shared by every source the request makes: each keying,
    the keying again after a settle, the run or anchor, and the same again once a stored frame
    is found unreadable. So the request makes each such write once, whichever source reads
    it. Sources of one request run one after another, and a lock keeps a write single where
    roots resolve on several threads.

    `facts` has what the request's sources learned besides records (`RequestFacts`)."""

    def __init__(self) -> None:
        self._marked: set[_MarkKey] = set()
        self._lock = threading.Lock()
        self.facts = RequestFacts()

    def first(self, key: _MarkKey) -> bool:
        """Whether `key` is marked here for the first time, recording it."""
        with self._lock:
            if key in self._marked:
                return False
            self._marked.add(key)
            return True

    def apply(self, effects: Sequence[_Effect]) -> None:
        """Make each of `effects` this request has not made yet, in order."""
        for effect in effects:
            if self.first(effect.key):
                effect.run()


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
    `NO_PARTY_ROLE` or with `enrichment_digest`. A version with one was rendered in that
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
    """Every `StatVar` `trace` resolved, as bare dcids."""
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
    names (`RootPlan.pin_linked`), so `LiveRootSource.read` fetches no other file under the
    pin."""
    if pin is None or not isinstance(root.source, _FrameLayoutFile):
        return root
    return replace(root, source=replace(root.source, pin=pin.artifact_digest))


def _pin_verdict(pinned: RootPin, linked: Manifest | None) -> PinnedFileReplaced | None:
    """The refusal of a root pinned to `pinned`, whose version links `linked` for the rendering
    it names, `None` for none that is servable: `None` when `linked` lists the pinned file,
    else the refusal naming the file it lists in its place, or none."""
    artifact = None if linked is None else _data_artifact(linked)
    digest = None if artifact is None else artifact.artifact_digest
    if digest != pinned.artifact_digest:
        return PinnedFileReplaced(pin=pinned, linked=digest)
    return None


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
    identity: Mapping[str, object] | None = None,
) -> ResolvedRoot:
    """The root read at `{spec_id, content_version}` with `options`, its frame named by
    `frame_ref_for` and `artifact`'s enrichment stamp, else `stamp` for a file not yet read
    (`LiveRootSource._deferred`), read through `source`, rendered from the dataset version
    `base_content_version`. It includes the move facts of `artifact`, else `move_facts`, the
    version's (`carried_facts`). Including none, its facts are unread when `artifact`'s link may
    yet be refilled (`refill_due`), else as `facts_unread` says of the links `move_facts` came
    from (`ResolvedRoot.facts_unread`). It bounds `groups` groups (`_recorded_groups`). It
    includes `reporters_summed` when its version warns that its sum added the rows of several
    reporting organisations (`root_reporters_summed`), and its rows come from the datasets the
    version's `trace` names (`trace_datasets`), over the parties its `identity` covers
    (`role_scope_of`)."""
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
        role_scope=None if identity is None else role_scope_of(identity),
    )


def _recorded_groups(manifest: Manifest, *, profile: OutputProfile | None) -> int | None:
    """The most groups `manifest`'s version records (`pricing.recorded_groups`): its coverage
    dimensions and the statistical variables its frame has as its stored output `profile` and trace bound
    them (`groupby.recorded_stat_var_bound`), the trace's count only where the profile records
    every `StatVar` of the frame among them."""
    resolved = manifest.trace.get("resolved_stat_vars")
    return pricing.recorded_groups(
        ((dimension.label, dimension.count) for dimension in manifest.coverage.dimensions),
        stat_vars=recorded_stat_var_bound(
            profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
        ),
    )


def _distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of the stored frame at `location`, or `None` when its
    bytes are gone. A canonical frame of more rows than `fold_max_rows` refuses on its Parquet
    row count before any cell is decoded. The bytes live only in this call, so a caller with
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
    """The distinct statistical variables of `stat_var` cells, as sorted bare dcids, the form a version's
    statistical variables are recorded in (`VersionLister.record_frame_stat_vars`)."""
    return sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})


def stat_vars_frame(
    trace: Mapping[str, Any], locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The stored frame an analysis read counts a version's statistical variables from when no read has
    recorded them (`LiveRootSource._contributing`): its servable stored frame
    (`render.servable_frame_location` of its `locations`) when its `trace` counts no
    observations, else `None`, as it then counts nothing from a frame."""
    if _counts_recorded(trace):
        return None
    return servable_frame_location(locations, now=now)


def frame_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, max_rows: int
) -> list[str] | None:
    """The statistical variables with rows in the stored frame at `location`, as an analysis read records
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
    """The datasets a version with `trace` reads rows from: the provenance refs its rows include
    (`manifest.provenance_refs_of`) and those of its components (`manifest.source_refs_of`),
    each once, in first-seen order."""
    facets = cast("Sequence[Mapping[str, object]]", trace.get("facets") or ())
    return tuple(dict.fromkeys((*provenance_refs_of(facets), *source_refs_of(trace))))
