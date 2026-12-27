"""How the live root source names and reads a root: its default enrichment, its mint options,
its frame pair, a frame-layout file decoded, a root read summed by a groupby, and a stored
recipe root it cannot read, and a root under `latest` read in the rendering it records."""

from __future__ import annotations

import ast
import copy
import functools
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pydantic_settings
import pytest
import rfc8785
from dfo_frame_grammar import build_frame_from_arrow
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN, UnitRequest

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.admission import ledger, pricing
from dfo_apis.datasets.analysis.recipes.root_options import RootRendering, mint_options
from dfo_apis.datasets.analysis.roots import frame_refs, heads, plans, version_facts
from dfo_apis.datasets.analysis.roots import planning as roots_planning
from dfo_apis.datasets.analysis.roots import recorded as roots_recorded
from dfo_apis.datasets.analysis.roots import rendering as roots_rendering
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.analysis.roots.frame_refs import (
    frame_ref_for,
    frame_ref_under,
    record_options,
)
from dfo_apis.datasets.analysis.roots.planning import RootPlanner
from dfo_apis.datasets.analysis.roots.plans import (
    Needs,
)
from dfo_apis.datasets.analysis.roots.rendering import (
    summed_count,
)
from dfo_apis.datasets.analysis.roots.source import (
    LiveRootSource,
    frame_from_frame_layout,
)
from dfo_apis.datasets.analysis.runner import computing, verification
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisPending,
    DatasetRoot,
    HeadsUnsettled,
    ResolvedRoot,
    RootExpired,
    SpecRoot,
)
from dfo_apis.datasets.execution import verify
from dfo_apis.datasets.frames.default_enrichment import coverage_roles, enrichment_columns
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.models.manifest import CoverageModel, WarningModel
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.render_and_store import render_and_store
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads.head_freshness import StoredHeadVersion
from dfo_apis.datasets.serving.heads.heads import JudgedHead
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted
from dfo_apis.datasets.serving.reads import frame_rendering as current
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import (
    current_rendering_keys,
    rendering_key_under,
)
from dfo_apis.datasets.wire.records.versions import NO_PARTY_ROLE, RENDER_FORMAT, SUM_RULE
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.datasets.wire.warnings import reporters_summed_message
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.output.profile import ColumnProfile, OutputProfile
from dfo_data_tools.materialise.output.reshape import SUM_FOLD_VERSION
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import Unwired, settings_with
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.apis.datasets._operation_fixture import _operation
from tests.apis.datasets._render_inputs import ENRICHMENT, PREPARED_AT, SITE
from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, ledger_index

_SPEC = "spec_" + "a" * 32
_CV = "cv_" + "1" * 32


_FLOW_COLUMNS = (
    "financingProvider_type",
    "financingRecipient_type",
    "party_class",
    "party_kind",
    "party_whole",
)


@pytest.mark.parametrize(
    ("roles", "columns"),
    [
        pytest.param(("financingProvider", "financingRecipient"), _FLOW_COLUMNS, id="flow"),
        pytest.param(
            ("financingProvider",),
            ("financingProvider_type", "party_class", "party_kind", "party_whole"),
            id="one-party-role",
        ),
        pytest.param(
            ("financingExtender", "financingRecipient"),
            ("financingExtender_type", *_FLOW_COLUMNS[1:]),
            id="iati-extender",
        ),
        pytest.param(("observationAbout",), ("observationAbout_type",), id="place"),
        pytest.param(("recipient",), (), id="untyped-role"),
    ],
)
def test_a_root_takes_the_enrichment_its_frame_s_roles_need(roles: tuple, columns: tuple) -> None:
    assert enrichment_columns(roles) == columns


def test_a_version_s_roles_are_its_coverage_dimensions_less_the_years() -> None:
    coverage = CoverageModel(
        rows=2,
        dimensions=[
            {"label": "financingProvider", "count": 2},
            {"label": "financingRecipient", "count": 1},
            {"label": "years", "count": 1},
        ],
    )

    assert coverage_roles(coverage) == ("financingProvider", "financingRecipient")


def _coverage(*roles: str) -> CoverageModel:
    dimensions = [{"label": role, "count": 1} for role in (*roles, "years")]
    return CoverageModel(rows=1, dimensions=dimensions)


def test_mint_options_name_the_root_s_columns_cut_and_sorted_groupby() -> None:
    assert mint_options(RootRendering(columns=())) == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
    }
    assert mint_options(RootRendering(without_party_totals=True)) == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "enrichment": "default",
        "without_party_totals": True,
    }
    assert mint_options(
        RootRendering(columns=(), groupby={"by": ["time_period", "origin"], "op": "sum"})
    ) == {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "groupby": {"by": ["origin", "time_period"], "op": "sum"},
    }


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        pytest.param(
            ("financingProvider", "financingRecipient"),
            {"columns": list(_FLOW_COLUMNS), "without_party_totals": True},
            id="flow",
        ),
        pytest.param(
            ("observationAbout",),
            {"columns": ["observationAbout_type"], "without_party_totals": True},
            id="place",
        ),
        pytest.param(("recipient",), {"without_party_totals": True}, id="untyped-role"),
    ],
)
def test_a_record_keeps_the_columns_a_default_enrichment_resolved_to(
    roles: tuple, expected: dict
) -> None:
    """In the key order a root naming those columns records."""
    options = mint_options(RootRendering(without_party_totals=True))

    recorded = record_options(options, coverage=_coverage(*roles))

    assert recorded == {"format": "parquet", "bundle": False, "layout": "frame", **expected}
    assert list(recorded) == ["format", "bundle", "layout", *expected]


def _served(monkeypatch: pytest.MonkeyPatch, **served: str) -> None:
    """Serve every posted id as the served definition `served.get(posted, posted)`."""
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda *, spec_id, **_: SimpleNamespace(spec_id=served.get(spec_id, spec_id), identity={}),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda *, spec_id, **_: SimpleNamespace(spec_id=served.get(spec_id, spec_id), identity={}),
    )


def _plans_as_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan each root as a test's `RootPlanner.at_version` or `RootPlanner.read_of` returns it, the resolved root
    itself, which the final step returns as it is (`LiveRootSource._planned`,
    `LiveRootSource._final`). A head only a settle names still waits on it (`Needs`)."""

    def planned(self: LiveRootSource, root: Any, **kw: Any) -> Any:
        try:
            return self._planner.resolution(root, effects=[], **kw)
        except plans.SettleNeeded as needed:
            return Needs(kind="head", served=needed.served)

    monkeypatch.setattr(LiveRootSource, "_planned", planned)
    monkeypatch.setattr(LiveRootSource, "_final", lambda self, resolved: resolved)


def test_a_dataset_s_newest_roots_settle_its_head_once_and_read_it_as_pinned_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two newest roots of one dataset in two renderings, one posted under another id, settle
    the dataset's head once, naming no rendering, and each reads the settled version as a
    pinned root does, its revocations judged under the id it posts."""
    alias = "spec_" + "b" * 32
    _served(monkeypatch, **{alias: _SPEC})
    settles: list[str] = []

    def settle(*, stored: Any, **_: object) -> str:
        settles.append(stored.spec_id)
        return _CV

    pinned: list[tuple[DatasetRoot, tuple[str, ...]]] = []

    def at_version(self: object, root: DatasetRoot, *, revoked_under: Sequence[str], **_: object):
        pinned.append((root, tuple(revoked_under)))
        pair = FrameRef(spec_id=root.spec_id, content_version=root.content_version)
        return ResolvedRoot(frame=pair, dataset=pair, record={}, rendering={})

    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: None)
    monkeypatch.setattr(heads, "settle_head", settle)
    monkeypatch.setattr(RootPlanner, "at_version", at_version)
    _plans_as_resolved(monkeypatch)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]

    roots.resolve(SpecRoot(spec_id=_SPEC), latest=False, trace_id=None)
    roots.resolve(
        SpecRoot(spec_id=alias, rendering=RootRendering(columns=())), latest=False, trace_id=None
    )

    assert settles == [_SPEC]
    assert [(root.content_version, root.rendering.columns, posted) for root, posted in pinned] == [
        (_CV, None, (_SPEC,)),
        (_CV, (), (alias,)),
    ]
    assert roots.versions == {_SPEC: _CV}


def test_a_source_given_settled_versions_names_every_unsettled_head_and_reads_no_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source given `settled` reads the version it names for a dataset, settles no head, and
    names each dataset its head's records cannot serve, across every root of the request, so
    one settle stage settles them all."""
    other, third = "spec_" + "b" * 32, "spec_" + "c" * 32
    _served(monkeypatch)
    pair = FrameRef(spec_id=_SPEC, content_version=_CV)
    monkeypatch.setattr(
        RootPlanner,
        "at_version",
        lambda self, root, **_: ResolvedRoot(frame=pair, dataset=pair, record={}, rendering={}),
    )
    _plans_as_resolved(monkeypatch)
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: None)
    monkeypatch.setattr(heads, "settle_head", Unwired("settle_head"))
    roots = LiveRootSource(
        deps=Unwired("deps"),  # ty: ignore[invalid-argument-type]
        recipes=Unwired("recipes"),  # ty: ignore[invalid-argument-type]
        settled={_SPEC: _CV},
    )
    planned = [PlannedRoot(root=SpecRoot(spec_id=spec_id)) for spec_id in (_SPEC, other, third)]

    with pytest.raises(HeadsUnsettled) as unsettled:
        computing.resolve_roots(planned, source=roots, latest=False, trace_id=None)

    assert unsettled.value.heads == {other: other, third: third}


def test_a_verification_source_settles_no_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """The source a verification resolves its roots through settles no head: a newest root
    whose head its records cannot serve raises `HeadsUnsettled` and never reaches
    `settle_head`."""
    _served(monkeypatch)
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: None)
    monkeypatch.setattr(heads, "settle_head", Unwired("settle_head"))
    monkeypatch.setattr(verify, "analysis_bounds", lambda current: None)
    monkeypatch.setattr(verify, "analysis_stores", lambda current, **_: None)
    monkeypatch.setattr(verify, "verification_charge", lambda current, deps: None)
    met: list[BaseException] = []

    def resolving(body: object, *, source: LiveRootSource, **_: object) -> object:
        try:
            source.resolve(SpecRoot(spec_id=_SPEC), latest=False, trace_id=None)
        except HeadsUnsettled as unsettled:
            met.append(unsettled)
        raise _Probed

    monkeypatch.setattr(verify, "verify_analysis", resolving)

    with pytest.raises(_Probed):
        verify.verify_request(
            deps=Unwired("deps"),  # ty: ignore[invalid-argument-type]
            current=SimpleNamespace(recipe_store=Unwired("recipes")),  # ty: ignore[invalid-argument-type]
            body=Unwired("body"),  # ty: ignore[invalid-argument-type]
            trace_id=None,
        )

    (unsettled,) = met
    assert isinstance(unsettled, HeadsUnsettled)
    assert unsettled.heads == {_SPEC: _SPEC}


class _Probed(Exception):
    """Ends a probed verification once its source has been read."""


class _NeedsOrWaits:
    """A root source whose first root needs a frame read to be keyed and whose second is
    still building."""

    code_index = None

    def resolve(self, root: Any, **_: object) -> ResolvedRoot:
        if root.content_version == _CV:
            raise analysis.RenderNeeded(
                spec_id=root.spec_id, content_version=_CV, rows=1, options={}
            )
        raise AnalysisPending(operations=("op_building",), retry_after_s=2.0)


def test_a_root_still_building_answers_pending_before_one_that_needs_a_render() -> None:
    """A request with one root still building and another that needs a frame read to be keyed
    answers pending on the rebuild, so no analysis thread renders a root of a run that waits."""
    planned = [
        PlannedRoot(root=DatasetRoot(spec_id=_SPEC, content_version=version))
        for version in (_CV, "cv_" + "2" * 32)
    ]

    with pytest.raises(AnalysisPending) as pending:
        computing.resolve_roots(planned, source=_NeedsOrWaits(), latest=False, trace_id=None)

    assert pending.value.operations == ("op_building",)


def test_settling_files_each_version_under_the_definition_its_posted_id_serves_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A posted id that a registry change moved to another served definition since keying is
    settled as that definition, and its version is filed under that definition's id, so the
    next key reads it for the definition it was read from and none other. Keying named that
    definition too, so it is judged and settled once."""
    moved = "spec_" + "b" * 32
    _served(monkeypatch, **{_SPEC: moved})
    settles: list[str] = []
    judged: list[str] = []

    def settle(*, stored: Any, **_: object) -> str:
        settles.append(stored.spec_id)
        return _CV

    def judge(*, stored: Any, **kwargs: Any) -> JudgedHead:
        judged.append(stored.spec_id)
        return _judged_cold(**kwargs)

    monkeypatch.setattr(heads, "settle_head", settle)
    monkeypatch.setattr(heads, "judge_head", judge)

    settled = heads.settle_heads(
        {_SPEC: _SPEC, moved: moved},
        # `settle_heads` reads the inline rebuilds setting before it settles any head.
        deps=SimpleNamespace(  # ty: ignore[invalid-argument-type]
            settings=DatasetsBuildSettings.from_env()
        ),
        trace_id=None,
    )

    assert (judged, settles) == ([moved], [moved])
    assert settled == {moved: _CV}


def _judged_cold(**_: object) -> JudgedHead:
    """`judge_head` for a head that rebuilds."""
    return JudgedHead(version=None, head_read=None, requests=list)


@pytest.mark.parametrize(
    ("inline_rebuilds", "kept", "expected"),
    [
        pytest.param(
            1,
            set(),
            [("spec_b", False), ("spec_c", False), ("spec_a", True)],
            id="others-submitted-before-the-inline-rebuild",
        ),
        pytest.param(
            1,
            {"spec_a"},
            [("spec_a", False), ("spec_c", False), ("spec_b", True)],
            id="the-first-cold-head-rebuilds-inline",
        ),
        pytest.param(
            0,
            set(),
            [("spec_a", False), ("spec_b", False), ("spec_c", False)],
            id="none-inline",
        ),
    ],
)
def test_settling_judges_every_head_then_submits_the_others_before_the_inline_rebuilds(
    monkeypatch: pytest.MonkeyPatch,
    inline_rebuilds: int,
    kept: set[str],
    expected: list[tuple[str, bool]],
) -> None:
    """Every head is judged before any settles. The first `analysis_settle_inline_rebuilds`
    heads that need a rebuild may rebuild inline, and every other head settles first, its
    rebuild submitted as an operation, so those operations run while the inline rebuild does.
    A kept head takes no inline rebuild. At 0 no head rebuilds inline."""
    _served(monkeypatch)
    events: list[tuple[str, str] | tuple[str, str, bool]] = []

    def judge(*, stored: Any, **_: object) -> JudgedHead:
        events.append(("judge", stored.spec_id))
        version = _CV if stored.spec_id in kept else None
        return JudgedHead(version=version, head_read=None, requests=list)

    def settle(*, stored: Any, inline: bool, judged: JudgedHead, **_: object) -> str:
        events.append(("settle", stored.spec_id, inline))
        return _CV

    monkeypatch.setattr(heads, "judge_head", judge)
    monkeypatch.setattr(heads, "settle_head", settle)
    settings = settings_with(
        DatasetsBuildSettings.from_env(),
        update={"analysis_settle_inline_rebuilds": inline_rebuilds},
    )

    settled = heads.settle_heads(
        {spec_id: spec_id for spec_id in ("spec_a", "spec_b", "spec_c")},
        deps=SimpleNamespace(settings=settings),  # ty: ignore[invalid-argument-type]
        trace_id=None,
    )

    assert events == [
        *(("judge", spec_id) for spec_id in ("spec_a", "spec_b", "spec_c")),
        *(("settle", spec_id, inline) for spec_id, inline in expected),
    ]
    assert settled == dict.fromkeys(("spec_a", "spec_b", "spec_c"), _CV)


@pytest.mark.parametrize(
    ("identity", "roles", "columns"),
    [
        pytest.param(
            {"entities": {}},
            ("financingProvider", "financingRecipient"),
            list(_FLOW_COLUMNS),
            id="flow-binding-and-opening-no-role",
        ),
        pytest.param(
            {"entities": {"observationAbout": ["country/KEN"]}},
            ("observationAbout",),
            ["observationAbout_type"],
            id="place",
        ),
    ],
)
def test_a_spec_root_records_the_default_enrichment_of_the_version_it_reads(
    monkeypatch: pytest.MonkeyPatch, identity: dict, roles: tuple, columns: list
) -> None:
    """A Spec root names no columns, so it is read in the default enrichment, its columns
    resolved against the roles of the version its head names, as the record keeps them."""
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity=identity),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity=identity),
    )
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: _CV)
    stored = SimpleNamespace(
        content_version=_CV, coverage=_coverage(*roles), artifacts=[], trace={}
    )
    monkeypatch.setattr(analysis_roots, "load_stored", lambda **_: stored)
    monkeypatch.setattr(roots_planning, "load_stored", lambda **_: stored)
    rendered: list[dict] = []

    def stored_rendering(self: object, resolution: Any, **__: Any):
        root, options = resolution.named, resolution.options
        rendered.append(dict(options))
        pair = FrameRef(spec_id=root.spec_id, content_version=root.content_version)
        return ResolvedRoot(
            frame=pair, dataset=pair, record={"options": dict(options)}, rendering={}
        )

    monkeypatch.setattr(RootPlanner, "read_of", stored_rendering)
    _plans_as_resolved(monkeypatch)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]

    resolved = roots.resolve(SpecRoot(spec_id=_SPEC), latest=False, trace_id=None)

    assert rendered == [
        {"format": "parquet", "bundle": False, "layout": "frame", "columns": columns}
    ]
    assert resolved.dataset == FrameRef(spec_id=_SPEC, content_version=_CV)


def _profile(stat_vars: int | None, *, within: bool | None) -> OutputProfile:
    """An output profile counting `stat_vars` distinct StatVars, none when `None`, and saying
    `within` of whether each is among its trace's."""
    columns = () if stat_vars is None else (ColumnProfile("stat_var", "grain", False, stat_vars),)
    return OutputProfile(
        schema_version=1,
        rows=1,
        columns=columns,
        pivots=(),
        enrichments=(),
        stat_vars_within_trace=within,
    )


_TRACED = [{"ref": "dcid:A"}, {"ref": "dcid:B"}]


@pytest.mark.parametrize(
    ("profile", "resolved", "groups", "per_row"),
    [
        pytest.param(_profile(3, within=None), _TRACED, 120_000, 825, id="unsaid-counts-the-frame"),
        pytest.param(
            _profile(3, within=False), _TRACED, 120_000, 825, id="outside-counts-the-frame"
        ),
        pytest.param(_profile(3, within=True), _TRACED, 80_000, 504, id="within-counts-the-trace"),
        pytest.param(_profile(1, within=True), _TRACED, 40_000, 504, id="within-at-most-the-frame"),
        pytest.param(
            _profile(3, within=True), None, 120_000, 825, id="within-untraced-counts-the-frame"
        ),
        pytest.param(_profile(None, within=None), _TRACED, None, 825, id="no-count"),
        pytest.param(None, _TRACED, None, 825, id="no-profile"),
    ],
)
def test_a_root_s_groups_count_the_trace_s_stat_vars_only_where_the_frame_holds_no_other(
    profile: OutputProfile | None, resolved: list | None, groups: int | None, per_row: int
) -> None:
    """A version of 200 recipients and 200 donors whose trace resolved two StatVars bounds a
    root at 80,000 groups, a reducer's low-cardinality figure, only where its build recorded
    every StatVar of the frame among the trace's. A frame holding a third outside it holds
    120,000 groups, so without that word the root counts the frame's StatVars, as it does
    where the trace names no StatVars, and with no count it bounds none
    (`groupby.recorded_stat_var_bound`)."""
    manifest = SimpleNamespace(
        trace={} if resolved is None else {"resolved_stat_vars": resolved},
        coverage=SimpleNamespace(
            dimensions=[
                SimpleNamespace(label="recipient", count=200),
                SimpleNamespace(label="donor", count=200),
                SimpleNamespace(label="years", count=10),
            ]
        ),
    )

    recorded = roots_rendering.recorded_groups(manifest, profile=profile)  # ty: ignore[invalid-argument-type]

    assert recorded == groups
    roots = [pricing.RootRead(rows=1, held=0, groups=recorded)]
    assert pricing.engine_bytes_per_row([pricing.Step(Verb.AGGREGATE)], roots) == per_row


def test_a_root_read_from_its_stored_frame_is_read_only_once_located(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`resolve` leaves a root read from its stored frame unlocated, so a reader that skips
    `analysis.locate_roots` refuses before it reads a store."""
    _served(monkeypatch)
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: _CV)
    monkeypatch.setattr(
        analysis_roots,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=_coverage("recipient"),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            move_facts=None,
            trace={},
            warnings=[],
        ),
    )
    monkeypatch.setattr(
        roots_planning,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=_coverage("recipient"),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            move_facts=None,
            trace={},
            warnings=[],
        ),
    )
    # The version's stored profile is a record read, which this test leaves out.
    monkeypatch.setattr(LiveRootSource, "_stored_profile", lambda *_: None)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]
    resolved = roots.resolve(
        SpecRoot(spec_id=_SPEC, rendering=RootRendering(columns=())), latest=False, trace_id=None
    )
    assert "columns" not in resolved.record["options"]

    with pytest.raises(TypeError):
        roots.read(resolved)  # ty: ignore[invalid-argument-type] -- the unlocated read under test


def test_a_root_that_expires_once_resolved_counts_nothing_against_the_render_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root of 1,500,000 rows resolves and then has no servable stored frame, so nothing of
    it is read: a later root's in-memory rendering of 1,000,000 rows stays within the bound of
    2,000,000 and is rendered."""
    expired_cv, rendered_cv = "cv_" + "1" * 32, "cv_" + "2" * 32
    rows = {expired_cv: 1_500_000, rendered_cv: 1_000_000}
    renders: list[str] = []

    def stored(*, content_version: str, **_: object) -> object:
        coverage = CoverageModel(rows=rows[content_version], dimensions=[])
        return SimpleNamespace(
            content_version=content_version,
            coverage=coverage,
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            trace={},
            move_facts=None,
            warnings=[],
        )

    def render(*, content_version: str, **_: object) -> None:
        renders.append(content_version)

    monkeypatch.setattr(analysis_roots, "load_stored", stored)
    monkeypatch.setattr(roots_planning, "load_stored", stored)
    monkeypatch.setattr(analysis_roots, "head_rendering", lambda **_: None)
    monkeypatch.setattr(roots_planning, "head_rendering", lambda **_: None)
    monkeypatch.setattr(analysis_roots, "plan_unstored", _planned)
    monkeypatch.setattr(analysis_roots, "render_unstored", render)
    deps = SimpleNamespace(
        snapshot_reader=SimpleNamespace(
            read_version=lambda *_: SimpleNamespace(
                base_content_version=None, frame_summed=None, facts=None
            ),
            read_artifact_locations=lambda *_: (),
        ),
        coverage=SimpleNamespace(snapshot=lambda: None),
        now=lambda: datetime.now(UTC),
        version_lister=None,
        code_index=None,
    )
    roots = LiveRootSource(
        deps=deps,  # ty: ignore[invalid-argument-type]
        recipes=Unwired("recipes"),  # ty: ignore[invalid-argument-type]
        render=False,
    )
    expired = roots.resolve(
        DatasetRoot(spec_id=_SPEC, content_version=expired_cv, rendering=RootRendering(columns=())),
        latest=False,
        trace_id=None,
    )
    with pytest.raises(RootExpired):
        roots.locate(expired)
    summed = RootRendering(columns=(), groupby={"by": ["time_period"], "op": "sum"})

    # The fake renders nothing, so the root is refused as expired once it has been rendered.
    with pytest.raises(RootExpired):
        roots.resolve(
            DatasetRoot(spec_id=_SPEC, content_version=rendered_cv, rendering=summed),
            latest=False,
            trace_id=None,
        )
    assert renders == [rendered_cv]


def _planned(**_: object) -> current.UnstoredPlan:
    """An in-memory rendering's plan whose stored frame and render plan no fake reads."""
    return current.UnstoredPlan(
        options=MintOptions(),
        location=Unwired("location"),  # ty: ignore[invalid-argument-type]
        plan=Unwired("plan"),  # ty: ignore[invalid-argument-type]
        charge=pricing.Price(1, pricing.PriceKind.render),
    )


def test_an_in_memory_rendering_asked_outside_a_reservation_reads_nothing() -> None:
    """`render_unstored` takes no reservation of its own, since its bytes outlive it: with a
    ledger and none held in context it refuses before it reads a byte."""
    deps = SimpleNamespace(
        materialise_ledger=ledger.ByteLedger.single(1),
        snapshot_reader=Unwired("snapshot_reader"),
        artifact_store=Unwired("artifact_store"),
    )

    with pytest.raises(RuntimeError, match="outside a ledger reservation"):
        current.render_unstored(
            subject_id=_SPEC,
            content_version=_CV,
            planned=Unwired("planned"),  # ty: ignore[invalid-argument-type]
            manifest=SimpleNamespace(coverage=CoverageModel(rows=2, dimensions=[])),  # ty: ignore[invalid-argument-type]
            deps=deps,  # ty: ignore[invalid-argument-type]
            coverage_snapshot=Unwired("coverage"),  # ty: ignore[invalid-argument-type]
        )


_TWO_COUNTED = {
    "resolved_stat_vars": [
        {"ref": "dcid:A", "observation_count": 3},
        {"ref": "dcid:B", "observation_count": 2},
    ]
}


@pytest.mark.parametrize(
    ("version", "rendered", "count"),
    [
        pytest.param(None, None, 2, id="no-record-is-unknown"),
        pytest.param(
            SimpleNamespace(base_content_version=_CV, frame_summed=None),
            None,
            2,
            id="unrecorded-frame-summed-is-unknown",
        ),
        pytest.param(
            SimpleNamespace(base_content_version=_CV, frame_summed=True), 3, 3, id="renderer-count"
        ),
        pytest.param(
            SimpleNamespace(base_content_version=_CV, frame_summed=False), 3, 0, id="a-cut-frame"
        ),
        pytest.param(
            SimpleNamespace(base_content_version=None, frame_summed=None), 3, 0, id="no-derived"
        ),
    ],
)
def test_a_groupby_counts_the_stat_vars_it_summed_unless_its_record_says_none(
    version: object, rendered: int | None, count: int
) -> None:
    """The renderer's count wins over the StatVars the trace counts (2 here)."""
    assert summed_count(version, rendered=rendered, contributors=2) == count  # ty: ignore[invalid-argument-type]


def test_a_groupby_rendered_in_memory_names_the_stat_vars_it_summed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification renders a root's groupby in memory (`render` false), and the root names
    the StatVars it summed as a stored rendering does."""
    derived_cv = "cv_" + "2" * 32
    monkeypatch.setattr(
        analysis_roots,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=CoverageModel(rows=2, dimensions=[]),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            trace=_TWO_COUNTED,
            warnings=[],
        ),
    )
    monkeypatch.setattr(
        roots_planning,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=CoverageModel(rows=2, dimensions=[]),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            trace=_TWO_COUNTED,
            warnings=[],
        ),
    )
    monkeypatch.setattr(analysis_roots, "head_rendering", lambda **_: None)
    monkeypatch.setattr(roots_planning, "head_rendering", lambda **_: None)
    monkeypatch.setattr(analysis_roots, "plan_unstored", _planned)
    monkeypatch.setattr(
        analysis_roots,
        "render_unstored",
        lambda **_: SimpleNamespace(
            content_version=derived_cv, artifact=None, data=b"", rows=1, frame=None, warnings=()
        ),
    )
    deps = SimpleNamespace(
        snapshot_reader=SimpleNamespace(
            read_version=lambda *_: SimpleNamespace(base_content_version=None, frame_summed=None)
        ),
        coverage=SimpleNamespace(snapshot=lambda: None),
        code_index=_hierarchical_code_index(),
        version_lister=None,
    )
    roots = LiveRootSource(
        deps=deps,  # ty: ignore[invalid-argument-type]
        recipes=Unwired("recipes"),  # ty: ignore[invalid-argument-type]
        render=False,
    )
    summed = RootRendering(columns=(), groupby={"by": ["time_period"], "op": "sum"})

    resolved = roots.resolve(
        DatasetRoot(spec_id=_SPEC, content_version=_CV, rendering=summed),
        latest=False,
        trace_id=None,
    )

    assert resolved.dataset.content_version == derived_cv
    assert (resolved.summed_count, resolved.stat_vars_summed) == (2, ("A", "B"))


@pytest.mark.parametrize(
    ("rendering", "answers", "warns"),
    [
        pytest.param(RootRendering(columns=()), _CV, True, id="no-groupby"),
        pytest.param(
            RootRendering(columns=(), groupby={"by": ["time_period"], "op": "sum"}),
            _CV,
            True,
            id="groupby-of-the-same-version",
        ),
        pytest.param(
            RootRendering(columns=(), groupby={"by": ["time_period"], "op": "sum"}),
            "cv_" + "2" * 32,
            False,
            id="groupby-making-another-version",
        ),
    ],
)
def test_a_root_rendered_in_memory_keeps_its_version_s_stored_reporters_summed(
    monkeypatch: pytest.MonkeyPatch, rendering: RootRendering, answers: str, warns: bool
) -> None:
    """A summed groupby version whose rendering aged out is rendered in memory, which raises
    no warning of its own. Where the rendering answers the version read, the root carries the
    version's stored `reporters_summed`, as a root read from its servable file does; a
    rendering making another version carries only what its own render raised."""
    summed = WarningModel(
        code="reporters_summed", severity="warn", message=reporters_summed_message()
    )
    monkeypatch.setattr(
        analysis_roots,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=CoverageModel(rows=2, dimensions=[]),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            trace=_TWO_COUNTED,
            move_facts=None,
            warnings=[summed],
        ),
    )
    monkeypatch.setattr(
        roots_planning,
        "load_stored",
        lambda **_: SimpleNamespace(
            content_version=_CV,
            coverage=CoverageModel(rows=2, dimensions=[]),
            artifacts=[],
            definition=SimpleNamespace(identity={}),
            trace=_TWO_COUNTED,
            move_facts=None,
            warnings=[summed],
        ),
    )
    monkeypatch.setattr(analysis_roots, "head_rendering", lambda **_: None)
    monkeypatch.setattr(roots_planning, "head_rendering", lambda **_: None)
    monkeypatch.setattr(analysis_roots, "plan_unstored", _planned)
    monkeypatch.setattr(
        analysis_roots,
        "render_unstored",
        lambda **_: SimpleNamespace(
            content_version=answers, artifact=None, data=b"", rows=1, frame=None, warnings=()
        ),
    )
    deps = SimpleNamespace(
        snapshot_reader=SimpleNamespace(
            read_version=lambda *_: SimpleNamespace(
                base_content_version=None, frame_summed=None, facts=None
            )
        ),
        coverage=SimpleNamespace(snapshot=lambda: None),
        code_index=_hierarchical_code_index(),
        version_lister=None,
    )
    roots = LiveRootSource(
        deps=deps,  # ty: ignore[invalid-argument-type]
        recipes=Unwired("recipes"),  # ty: ignore[invalid-argument-type]
        render=False,
    )

    resolved = roots.resolve(
        DatasetRoot(spec_id=_SPEC, content_version=_CV, rendering=rendering),
        latest=False,
        trace_id=None,
    )

    assert resolved.reporters_summed is warns


def test_a_frame_of_columns_is_named_by_them_and_by_its_kinds_stamp() -> None:
    plain = frame_ref_for(spec_id=_SPEC, content_version=_CV, columns=(), enrichment_stamp="s")
    typed = frame_ref_for(
        spec_id=_SPEC, content_version=_CV, columns=("observationAbout_type",), enrichment_stamp="s"
    )
    kinds = frame_ref_for(
        spec_id=_SPEC, content_version=_CV, columns=("party_kind",), enrichment_stamp="s"
    )

    assert (plain.spec_id, plain.content_version) == (_SPEC, _CV)
    preimage = {
        "columns": ["observationAbout_type"],
        "content_version": _CV,
        "render_format": RENDER_FORMAT,
    }
    assert typed.content_version == "cv_" + hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    before_formats = frame_ref_under(
        spec_id=_SPEC,
        content_version=_CV,
        columns=("observationAbout_type",),
        groupby=None,
        without_party_totals=False,
        enrichment_stamp="s",
        render_format=None,
        sum_rule=None,
    )
    del preimage["render_format"]
    assert (
        before_formats.content_version
        == "cv_" + hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    )
    salted = {
        "columns": ["party_kind"],
        "content_version": _CV,
        "enrichment_stamp": "s",
        "render_format": RENDER_FORMAT,
    }
    assert kinds.content_version == "cv_" + hashlib.sha256(rfc8785.dumps(salted)).hexdigest()[:32]
    summed = frame_ref_for(
        spec_id=_SPEC,
        content_version=_CV,
        columns=(),
        groupby={"by": ["time_period"], "op": "sum"},
        enrichment_stamp=None,
    )
    grouped = {
        "columns": [],
        "content_version": _CV,
        "groupby": {"by": ["time_period"], "op": "sum"},
        "sum_rule": SUM_RULE,
    }
    assert summed.content_version == "cv_" + hashlib.sha256(rfc8785.dumps(grouped)).hexdigest()[:32]


@pytest.mark.parametrize(
    "columns",
    [("party_kind",), ("stat_var_crsPurpose",), ("observationAbout_type",)],
    ids=["kinds", "decoded_axis", "graph_field"],
)
def test_a_frame_of_columns_rendered_under_another_format_is_another_frame(
    monkeypatch: pytest.MonkeyPatch, columns: tuple[str, ...]
) -> None:
    """A frame read from a frame-layout file is named by the render format its cells were
    written under, so an analysis over it after a format change is a new output pair. A
    stored frame, read with no columns, keeps its pair."""
    named = {"spec_id": _SPEC, "content_version": _CV, "enrichment_stamp": "s"}
    old, old_plain = frame_ref_for(columns=columns, **named), frame_ref_for(columns=(), **named)
    monkeypatch.setattr(frame_refs, "RENDER_FORMAT", "another_format")

    assert frame_ref_for(columns=columns, **named) != old
    assert frame_ref_for(columns=(), **named) == old_plain


@pytest.mark.parametrize("columns", [("stat_var_crsPurpose",), ()], ids=["file", "stored_frame"])
def test_a_frame_summed_under_another_sum_rule_is_another_frame(
    monkeypatch: pytest.MonkeyPatch, columns: tuple[str, ...]
) -> None:
    """A summed frame is named by the rule its sums were added by, so an analysis over it after
    a sum rule change is a new output pair, as its file's link key moves. A frame that sums
    nothing keeps its pair."""
    named = {"spec_id": _SPEC, "content_version": _CV, "enrichment_stamp": None}
    groupby = {"by": ["time_period"], "op": "sum"}
    old_summed = frame_ref_for(columns=columns, groupby=groupby, **named)
    old_plain = frame_ref_for(columns=columns, **named)
    monkeypatch.setattr(roots_recorded, "SUM_RULE", "another_rule")
    monkeypatch.setattr(frame_refs, "SUM_RULE", "another_rule")

    assert frame_ref_for(columns=columns, groupby=groupby, **named) != old_summed
    assert frame_ref_for(columns=columns, **named) == old_plain


_SHARED_PAIR = "cv_c8083e27e6fc61edde09d1fbe5f69daf"


@pytest.mark.parametrize("by", [["origin", "time_period"], ["time_period", "origin"]])
def test_a_frame_cut_of_party_totals_is_named_by_the_cut_and_its_groupby_in_any_order(
    by: list[str],
) -> None:
    ref = frame_ref_for(
        spec_id=_SPEC,
        content_version=_CV,
        columns=("party_kind",),
        groupby={"by": by, "op": "sum"},
        without_party_totals=True,
        enrichment_stamp=None,
    )
    bare = frame_ref_for(
        spec_id=_SPEC,
        content_version=_CV,
        columns=(),
        without_party_totals=True,
        enrichment_stamp=None,
    )

    assert ref.content_version == _SHARED_PAIR
    assert bare.content_version.startswith("cv_") and bare.content_version != _CV


def test_a_code_selection_names_its_own_frame_and_leaves_an_unselected_one_s_name_alone() -> None:
    """A rendering without `groupby.codes` leaves it out of the dump, so it names its frame and
    record as a groupby that never states it does. One with codes names another frame, the
    same for any order of them."""

    def pair(codes: dict[str, list[str]] | None) -> FrameRef:
        rendering = RootRendering(
            columns=("party_kind",),
            without_party_totals=True,
            groupby=GroupbyOptions(by=["time_period", "origin"], op="sum", codes=codes),
        )
        options = mint_options(rendering)
        return frame_ref_for(
            spec_id=_SPEC,
            content_version=_CV,
            columns=options["columns"],
            groupby=options["groupby"],
            without_party_totals=True,
            enrichment_stamp=None,
        )

    assert mint_options(RootRendering(groupby=GroupbyOptions(by=["b", "a"], op="sum")))[
        "groupby"
    ] == {"by": ["a", "b"], "op": "sum"}
    assert pair(None).content_version == _SHARED_PAIR
    selected = pair({"origin": ["B", "A", "B"]})
    assert selected.content_version not in {_SHARED_PAIR, pair({"origin": ["A"]}).content_version}
    assert selected == pair({"origin": ["A", "B"]})


def test_a_frame_layout_file_decodes_as_data_mcp_reads_it() -> None:
    converted = json.dumps(
        {"base_year": 2021, "currency": "EUR", "deflation_basis": "donor", "prices": "constant"},
        separators=(",", ":"),
    )
    table = pa.table(
        {
            "stat_var": ["dcid:Amount", "dcid:Amount"],
            "financingRecipient": ["country/KEN", "country/NGA"],
            "financingRecipient_party_kind": ["party", ""],
            "time_period": ["2022", "2022"],
            "value": [1.5, 2.5],
            "unit": ["USDollar", converted],
            "status": pa.nulls(2, pa.string()),
        }
    )
    sink = io.BytesIO()
    pq.write_table(table, sink)

    frame = frame_from_frame_layout(sink.getvalue())

    assert frame.table.column("financingRecipient_party_kind").to_pylist() == ["party", "untyped"]
    units = [row[frame.columns.index("unit")] for row in frame.rows]
    assert units[0] == "USDollar"
    assert units[1] == UnitRequest("EUR", "constant", 2021, deflation_basis="donor")


_LEDGER_ROLES = ("financingProvider", "financingRecipient")
# A list naming every column a frame-layout selection cannot drop, and no `reporting_organisation`.
_SELECTING = ("stat_var", *_LEDGER_ROLES, "time_period", "value", "unit", "provenance")


def _ledger_frame_layout(
    columns: Sequence[str], *, reporters: Sequence[str | None] | None
) -> bytes:
    """The frame-layout file of Kenya's 2022 receipts from one provider per reporting
    organisation in `reporters`, rendered with `columns` by the renderer a root is served by.
    `None` renders two rows of a frame without a `reporting_organisation` column."""
    count = 2 if reporters is None else len(reporters)
    cells: dict[str, Any] = {
        "stat_var": ["dcid:Amount"] * count,
        "financingProvider": [f"country/P{at}" for at in range(count)],
        "financingRecipient": ["country/KEN"] * count,
        "time_period": ["2022"] * count,
        "value": [100.0 + at for at in range(count)],
        "unit": ["dcid:USDollar"] * count,
        "provenance": [LEDGER] * count,
    }
    if reporters is not None:
        cells[REPORTING_ORGANISATION_COLUMN] = pa.array(reporters, pa.string())
    frame = build_frame_from_arrow(pa.table(cells), role_keys=list(_LEDGER_ROLES))
    artifact_store = FakeArtifactStore()
    rendered = render_and_store(
        facts_stamp=serving_facts_stamp(ledger_index()),
        frame_chunks=lambda: iter((frame,)),
        options=MintOptions(format="parquet", bundle=False, layout="frame", columns=list(columns)),
        spec={"spec_id": _SPEC},
        provenance_refs=[LEDGER],
        citations={},
        reproducing_call=None,
        content_version=mint_version(frame),
        artifact_store=artifact_store,
        entity_columns=_LEDGER_ROLES,
        enrichment=ENRICHMENT,
        code_index=ledger_index(),
        resolved_stat_var_refs=("dcid:Amount",),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=2_000_000,
        prepared_at=PREPARED_AT,
        site=SITE,
    )
    return artifact_store.fetch(rendered.artifact.url)


@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(enrichment_columns(_LEDGER_ROLES), id="default-enrichment"),
        pytest.param(_SELECTING, id="selecting-list"),
    ],
)
@pytest.mark.parametrize(
    "reporters",
    [
        pytest.param((NORTH, SOUTH), id="two-reporters"),
        pytest.param((None, None), id="every-reporter-cell-null"),
    ],
)
def test_a_root_s_frame_layout_file_reads_back_with_its_reporting_organisation(
    columns: tuple[str, ...], reporters: tuple[str | None, ...]
) -> None:
    """The engine counts the reporting organisations a step adds from the column, so the file
    keeps it whatever `columns` names (`render._reshape_select_pivot_enrich`)."""
    frame = frame_from_frame_layout(_ledger_frame_layout(columns, reporters=reporters))

    assert frame.table.column(REPORTING_ORGANISATION_COLUMN).to_pylist() == list(reporters)


def test_a_frame_without_reporting_organisation_renders_a_selecting_list_as_named() -> None:
    data = _ledger_frame_layout(_SELECTING, reporters=None)

    assert sorted(pq.read_schema(pa.BufferReader(data)).names) == sorted(_SELECTING)
    assert REPORTING_ORGANISATION_COLUMN not in frame_from_frame_layout(data).columns


def test_a_spec_root_that_selects_columns_is_one_read_of_the_posted_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The root reads the code index for nothing, so a list that leaves out
    `reporting_organisation` is read once and recorded as the posted list, sorted."""
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity={"entities": {}}),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity={"entities": {}}),
    )
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: _CV)
    stored = SimpleNamespace(
        content_version=_CV, coverage=_coverage(*_LEDGER_ROLES), artifacts=[], trace={}
    )
    monkeypatch.setattr(analysis_roots, "load_stored", lambda **_: stored)
    monkeypatch.setattr(roots_planning, "load_stored", lambda **_: stored)
    read: list[dict] = []

    def stored_rendering(self: object, resolution: Any, **__: Any):
        root, options = resolution.named, resolution.options
        read.append(dict(options))
        pair = FrameRef(spec_id=root.spec_id, content_version=root.content_version)
        return ResolvedRoot(
            frame=pair, dataset=pair, record={"options": dict(options)}, rendering={}
        )

    monkeypatch.setattr(RootPlanner, "read_of", stored_rendering)
    _plans_as_resolved(monkeypatch)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]

    resolved = roots.resolve(
        SpecRoot(spec_id=_SPEC, rendering=RootRendering(columns=_SELECTING)),
        latest=False,
        trace_id=None,
    )

    assert [options["columns"] for options in read] == [sorted(_SELECTING)]
    assert resolved.record["options"]["columns"] == sorted(_SELECTING)


# `get_data`'s `stat_vars="sum"` and a `breakdown` of `testAxis` at level 0.


@pytest.mark.parametrize(
    ("state", "refused"),
    [
        pytest.param("pending", AnalysisPending, id="pending-waits"),
        pytest.param("failed", RefreshRebuildFailed, id="failed-refuses"),
    ],
)
def test_a_root_whose_rebuild_was_queued_waits_unless_the_rebuild_failed(
    monkeypatch: pytest.MonkeyPatch, state: str, refused: type[Exception]
) -> None:
    """A rebuild that failed for good refuses as the refresh door refuses it, so a caller that
    follows `Retry-After` is not told to wait for it forever."""
    operation = _operation(state=state, refusal_code="over_ceiling" if state == "failed" else None)

    def submitted(**_: object) -> None:
        raise OperationSubmitted(operation=operation)

    _served(monkeypatch)
    monkeypatch.setattr(heads, "fresh_head_version", lambda *_, **__: None)
    monkeypatch.setattr(heads, "settle_head", submitted)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]

    with pytest.raises(refused):
        roots.resolve(SpecRoot(spec_id=_SPEC), latest=False, trace_id=None)


def test_a_stored_head_revoked_under_one_posted_id_refuses_that_id_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two roots of one dataset posted under two ids, the head's version taken down under the
    first: that root refuses `snapshot_revoked`, and the root posted under the served id still
    reads the head, judged as `latest: true` judges each id."""
    alias = "spec_" + "b" * 32
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity={"entities": {}}),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda **_: SimpleNamespace(spec_id=_SPEC, identity={"entities": {}}),
    )

    def head(stored: object, *, revoked_under: Sequence[str], **_: object) -> object:
        if alias in revoked_under:
            raise SnapshotRevoked(id=alias, content_version=_CV, reason="taken down")
        return StoredHeadVersion(content_version=_CV, freshness="current")

    monkeypatch.setattr(heads, "stored_head_version", head)
    pair = FrameRef(spec_id=_SPEC, content_version=_CV)
    monkeypatch.setattr(
        RootPlanner,
        "at_version",
        lambda self, root, **_: ResolvedRoot(
            frame=pair, dataset=pair, record={}, rendering=dict(root.rendering)
        ),
    )
    _plans_as_resolved(monkeypatch)
    roots = LiveRootSource(deps=Unwired("deps"), recipes=Unwired("recipes"))  # ty: ignore[invalid-argument-type]

    with pytest.raises(SnapshotRevoked):
        roots.resolve(SpecRoot(spec_id=alias), latest="stored", trace_id=None)
    resolved = roots.resolve(SpecRoot(spec_id=_SPEC), latest="stored", trace_id=None)

    assert resolved.version() == {"spec_id": _SPEC, "content_version": _CV}


def _frame_file(key: str, rendering: dict[str, object]) -> Any:
    return SimpleNamespace(rendering=rendering, rendering_key=key)


_PARTY_FRAME = {"bundle": "x", "layout": "frame"}
_DIGEST = "d" * 64


def test_a_frame_file_linked_under_a_current_key_is_not_an_earlier_format() -> None:
    """A current key is any `current_rendering_keys` gives: the digest's and `NO_PARTY_ROLE`'s
    (a frame with no party role). A key of the serving format under another enrichment digest
    is stale enrichment, not an earlier format. A key of an earlier render format is one."""
    rendering = {**_PARTY_FRAME, "columns": ["party_kind"]}
    keys = current_rendering_keys(rendering, _DIGEST)
    assert len(keys) == 2
    stale = rendering_key_under(
        rendering, "e" * 64, render_format=RENDER_FORMAT, sum_rule=SUM_RULE, party_roles=None
    )
    earlier = rendering_key_under(
        rendering, _DIGEST, render_format="axis_label", sum_rule=None, party_roles=None
    )

    held = [
        roots_recorded.holds_earlier_format(
            [_frame_file(key, rendering)], enrichment_digest=_DIGEST
        )
        for key in (*keys, stale, earlier)
    ]

    assert held == [False, False, False, True]
    assert NO_PARTY_ROLE != _DIGEST


def _refusing_source(**deps: Any) -> LiveRootSource:
    class Lister:
        def record_sum_refused(self, *_: object, **__: object) -> None:
            raise DatasetsStoreUnavailable("insert failed")

        def record_frame_stat_vars(self, *_: object, **__: object) -> None:
            raise DatasetsStoreUnavailable("insert failed")

        def read_frame_stat_vars(self, *_: object) -> None:
            return None

    full = SimpleNamespace(
        version_lister=Lister(),
        now=lambda: datetime.now(UTC),
        code_index=SimpleNamespace(stamp=SimpleNamespace(content_hash="h")),
        **deps,
    )
    return LiveRootSource(
        deps=full,  # ty: ignore[invalid-argument-type]
        recipes=Unwired("recipes"),  # ty: ignore[invalid-argument-type]
    )


def test_a_failed_record_of_a_refusal_does_not_fail_the_read() -> None:
    """A refused sum's record is a cache: a store that fails its insert leaves the read going."""
    source = _refusing_source()

    source._version_facts.record_refusal(
        _SPEC, _CV, {"by": ["x"]}, {"axis": "a", "precondition": "p"}
    )


def test_a_failed_record_of_the_stat_vars_returns_the_ones_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The StatVars read from the frame are recorded as a cache: a store that fails its insert
    leaves the root with the StatVars it counted."""
    source = _refusing_source(
        settings=SimpleNamespace(groupby_fold_max_rows=10, materialise_wait_seconds=0.0),
        artifact_store=None,
        materialise_ledger=None,
        deadline=None,
    )
    location = SimpleNamespace(media_type="application/vnd.apache.parquet", size_bytes=1)
    monkeypatch.setattr(source._version_facts, "stat_vars_frame", lambda *_: location)
    monkeypatch.setattr(version_facts, "distinct_stat_vars", lambda *_, **__: ["A", "B"])

    assert source._version_facts.stored_stat_vars(_SPEC, _CV, {}, rows=2) == ["A", "B"]


def test_an_old_trace_version_with_no_stored_frame_keys_from_its_trace_on_every_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With renders deferred, a version whose trace counts no observations and which has no
    servable frame names the StatVars its trace resolved, on each keying, since nothing
    records any."""
    trace = {"resolved_stat_vars": [{"ref": "dcid:A"}, {"ref": "dcid:B"}]}
    source = _refusing_source()
    monkeypatch.setattr(source._version_facts, "stat_vars_frame", lambda *_: None)

    again = [source._version_facts.contributing(_SPEC, _CV, trace) for _ in range(2)]

    assert again == [["A", "B"], ["A", "B"]]


def test_two_planned_roots_of_one_request_root_needing_one_version_count_its_rows_once() -> None:
    """A version whose options are known only once its frame is read (`StatVarsNeeded`),
    reached under two word sets by one request root, holds its rows once, the most either
    could hold, in the root-row bound."""

    class Needing:
        code_index = None

        def resolve(self, root: Any, **_: object) -> Any:
            return root

        def locate(self, root: Any) -> Any:
            rows = 10 if root.content_version == _CV else 20
            raise analysis.StatVarsNeeded(
                spec_id=root.spec_id, content_version=_CV, rows=rows, options={}
            )

    root = DatasetRoot(spec_id=_SPEC, content_version=_CV)
    planned = [
        PlannedRoot(root=root, path_words=frozenset({"recipient"})),
        PlannedRoot(root=root, path_words=frozenset({"year"})),
    ]

    staged = verification.staged_roots(
        planned,
        source=Needing(),  # ty: ignore[invalid-argument-type]
        trace_id=None,
        unavailable=verification.Unavailable(),
        cap=10,
    )

    assert len(staged) == 2


@pytest.mark.parametrize(
    ("second", "refused"),
    [({"columns": ["origin"]}, False), ({"columns": ["destination"]}, True)],
    ids=["one-rendering", "two-renderings"],
)
def test_request_roots_needing_one_version_s_stat_vars_count_once_per_rendering(
    second: dict[str, Any], refused: bool
) -> None:
    """Two request roots of one version whose options wait on its StatVars (`StatVarsNeeded`)
    count their rows once when they ask for one rendering, and each when they ask for two,
    since the run reads two frames."""
    staged = [
        (
            PlannedRoot(root=DatasetRoot(spec_id=_SPEC, content_version=_CV), path_words=None),
            analysis.StatVarsNeeded(spec_id=_SPEC, content_version=_CV, rows=6, options=options),
        )
        for options in ({"columns": ["origin"]}, second)
    ]

    if refused:
        with pytest.raises(analysis.AnalysisTooLarge) as raised:
            verification.bounded(staged, cap=10)
        assert raised.value.count == 12
    else:
        verification.bounded(staged, cap=10)


def test_a_rendered_root_that_still_needs_a_render_is_refused_by_name() -> None:
    """A root that a rendering made in memory resolved and that still needs another render
    when located is a fault of its source, so the verification stops, naming the root."""

    class Rendering:
        code_index = None

        def locate(self, root: Any) -> Any:
            raise analysis.RenderNeeded(
                spec_id=_SPEC, content_version=_CV, rows=1, options={}, read=lambda: root
            )

    root = DatasetRoot(spec_id=_SPEC, content_version=_CV)
    needed = analysis.RenderNeeded(
        spec_id=_SPEC, content_version=_CV, rows=1, options={}, read=lambda: root
    )

    with pytest.raises(AssertionError, match=_CV):
        verification.made_in_memory(
            [(PlannedRoot(root=root, path_words=None), needed)],
            source=Rendering(),  # ty: ignore[invalid-argument-type]
            unavailable=verification.Unavailable(),
        )


# The modules whose functions raise `rollup_not_summable` when a groupby sum refuses.
_FOLD_MODULES = (
    "dfo_data_tools.materialise.output.reshape",
    "dfo_data_tools.materialise.output.groupby_codes",
    "dfo_apis.datasets.frames.groupby",
    "dfo_apis.datasets.frames.reporter_checks",
    "dfo_apis.datasets.render.reshape",
    "dfo_apis.datasets.render.render_and_store",
    "dfo_apis.datasets.render.streaming",
)

# Definitions no refusing function calls by name that still decide a refusal: `member_coverage`
# builds the `MemberCoverage` that the groupby reshapes take as their `member_coverage` argument.
_FOLD_HELPERS = (("dfo_apis.datasets.render.collapse", "member_coverage"),)

# The fingerprint of those functions (`_fold_fingerprint`) under each `SUM_FOLD_VERSION`.
_FOLD_FINGERPRINTS = {
    1: "5213c3acb69a25e77fad8858a70cc836084db8c046fc2d3caf393530ec4a6e41",
    2: "c3a2f6cbd2a08832ca7fb1cc2c52d8957c8e109bc50767e8eb1e6bf98b794686",
    3: "4ecfd12c6ca3e9be09e632f19486f4ce92e59f047f70f848bef2dd10391e48d2",
    4: "73fa6edacaafceda7a1513eb10d0a173cdbb8f3fb78be7e3e6d285ce409ecdd2",
    5: "47760bdba7d24fb09b74383c8ce024342ef0ff1c497c021ce2757a44f6892f31",
    6: "a4d92287a1936bf4af275423d3c69e4f9a4ade201f5fa196d62addb2e047b0ed",
    7: "0d117ff38f3231356ca68af9edb9ca4dcee484e06abaffed608901bb36b79787",
    8: "7359c4d08fb64007bf5998ab4fbe3e41e6f71ce82d94cd07c49bf03c425b482b",
    # Moving spec-kit into the workspace extends the traversal to the existing
    # grammar and spec helpers. The refusal rules themselves are unchanged.
    9: "5a44dafa8888c0b3e23ddeff9763c3c48ea3d33f8629e4fe5613073d4d9ddf8c",
    10: "eff1129d18d2e16c2bbee9302adabd53d8c0c149a14caee297a389891d61fe9f",
}

# The checkout's root, whose source files outside `.venv` hold the repository's own modules.
_REPOSITORY = Path(__file__).resolve().parents[3]

# A top-level function or class of a module.
_Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _without_docstrings(node: ast.AST) -> ast.AST:
    """`node` with the docstring of each function and class in it removed."""
    node = copy.deepcopy(node)
    for held in ast.walk(node):
        if not isinstance(held, _Definition):
            continue
        first = held.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            held.body = held.body[1:] or [ast.Pass()]
    return node


def _module_spec(name: str) -> importlib.machinery.ModuleSpec | None:
    """The spec of module `name`, or `None` when no module has that name."""
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None


def _own_module(name: str) -> bool:
    """Whether `name` is a module whose source file is in the repository."""
    spec = _module_spec(name)
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        return False
    origin = Path(spec.origin).resolve()
    return origin.is_relative_to(_REPOSITORY) and not origin.is_relative_to(_REPOSITORY / ".venv")


@functools.cache
def _module_names(name: str) -> tuple[dict[str, _Definition], dict[str, tuple[str, str | None]]]:
    """The top-level functions and classes module `name` defines, and each name it imports as
    the module and attribute it imports (`None` for a module bound by `import`)."""
    module = importlib.import_module(name)
    tree = ast.parse(inspect.getsource(module))
    defined = {node.name: node for node in tree.body if isinstance(node, _Definition)}
    imported: dict[str, tuple[str, str | None]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), module.__package__ or ""
            )
            for alias in node.names:
                imported[alias.asname or alias.name] = (base, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                imported[bound] = (alias.name if alias.asname else bound, None)
    return defined, imported


def _definition(module: str, name: str) -> tuple[str, str] | None:
    """The repository module and top-level function or class that `name` in `module` names,
    following re-exports, or `None` for anything outside the repository."""
    seen: set[tuple[str, str]] = set()
    while _own_module(module) and (module, name) not in seen:
        seen.add((module, name))
        defined, imported = _module_names(module)
        if name in defined:
            return module, name
        if name not in imported:
            return None
        module, attribute = imported[name]
        if attribute is None or _module_spec(f"{module}.{attribute}") is not None:
            return None
        name = attribute
    return None


def _named_module(module: str, node: ast.expr) -> str | None:
    """The module that the dotted expression `node` in `module` names, or `None`."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    _, imported = _module_names(module)
    if node.id not in imported:
        return None
    base, attribute = imported[node.id]
    dotted = ".".join([base if attribute is None else f"{base}.{attribute}", *reversed(parts)])
    return dotted if _module_spec(dotted) is not None else None


def _called(module: str, node: ast.AST) -> set[tuple[str, str]]:
    """The repository functions and classes that `node` of `module` calls by name, through a
    module (`groupby.declared_axes_present(...)`) or on a class (`Spec.parse(...)`)."""
    called: set[tuple[str, str]] = set()
    for held in ast.walk(node):
        if not isinstance(held, ast.Call):
            continue
        target = held.func
        if isinstance(target, ast.Name):
            found = _definition(module, target.id)
        elif isinstance(target, ast.Attribute):
            named = _named_module(module, target.value)
            if named is not None:
                found = _definition(named, target.attr)
            elif isinstance(target.value, ast.Name):
                found = _definition(module, target.value.id)
            else:
                found = None
        else:
            found = None
        if found is not None:
            called.add(found)
    return called


def _holds_values_only(module: str, node: _Definition) -> bool:
    """Whether `node` of `module` is a pydantic settings class or a class with no method. A
    value it holds reaches the fold as an argument, and a changed value is not changed code."""
    if not isinstance(node, ast.ClassDef):
        return False
    cls = getattr(importlib.import_module(module), node.name)
    if isinstance(cls, type) and issubclass(cls, pydantic_settings.BaseSettings):
        return True
    return not any(isinstance(held, ast.FunctionDef | ast.AsyncFunctionDef) for held in node.body)


def _raises_refusal(node: ast.AST) -> bool:
    """Whether `node` constructs a `RollupNotSummableError`."""
    return any(
        isinstance(held, ast.Call)
        and isinstance(held.func, ast.Name)
        and held.func.id == "RollupNotSummableError"
        for held in ast.walk(node)
    )


def _fold_definitions() -> dict[tuple[str, str], _Definition]:
    """Every top-level function and class of `_FOLD_MODULES` that raises
    `RollupNotSummableError`, or calls a repository function that raises it, and every function
    and class of the repository it calls, directly or through another, keyed by module and
    name. A function that decides a refusal and has a helper raise it (`refuse_no_summable_axis`)
    is covered as one that raises it. A call into a settings class or a class that holds data
    alone is not followed."""
    pending: list[tuple[str, str]] = []
    for name in _FOLD_MODULES:
        defined, _ = _module_names(name)
        raising = [
            key
            for key, node in defined.items()
            if _raises_refusal(node)
            or any(
                _raises_refusal(_module_names(module)[0][called])
                for module, called in _called(name, node)
            )
        ]
        assert raising, f"{name} raises no RollupNotSummableError"
        pending.extend((name, key) for key in raising)
    pending.extend(_FOLD_HELPERS)
    kept: dict[tuple[str, str], _Definition] = {}
    while pending:
        module, name = pending.pop()
        if (module, name) in kept:
            continue
        kept[module, name] = node = _module_names(module)[0][name]
        pending.extend(
            found
            for found in _called(module, node)
            if not _holds_values_only(found[0], _module_names(found[0])[0][found[1]])
        )
    return kept


def _fold_fingerprint() -> str:
    """The SHA-256 of the code, docstrings and comments aside, of `_fold_definitions`."""
    digest = hashlib.sha256()
    for (module, name), node in sorted(_fold_definitions().items()):
        digest.update(f"{module}.{name}\n".encode())
        digest.update(ast.unparse(_without_docstrings(node)).encode())
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("dfo_apis.datasets.frames.groupby", "declared_axes_present"),
        ("dfo_apis.datasets.frames.groupby", "contributing_dcids"),
        ("dfo_data_tools.indexes.code_index.model.types", "summable_axes"),
        ("dfo_data_tools.indexes.code_index.views.members", "absent_member_reads_zero"),
        ("dfo_apis.datasets.frames.decode", "build_decode_plan"),
        ("dfo_frame_grammar.columnar", "unit_cells"),
    ],
)
def test_the_sum_fold_fingerprint_covers_helpers_in_other_modules(module: str, name: str) -> None:
    """A helper another module imports into a refusing function decides the refusal as much as
    the function does, so the fingerprint covers it."""
    assert (module, name) in _fold_definitions()


def test_the_sum_fold_version_moves_with_the_code_that_refuses_a_sum() -> None:
    """A refused sum is recorded under `SUM_FOLD_VERSION`, so the code that decides a refusal
    changes only with it. On a failure, raise `SUM_FOLD_VERSION` beside `groupby_sum` and pin
    the printed fingerprint under it."""
    fingerprint = _fold_fingerprint()

    assert _FOLD_FINGERPRINTS.get(SUM_FOLD_VERSION) == fingerprint, (
        f"pin {SUM_FOLD_VERSION}: {fingerprint!r}"
    )
