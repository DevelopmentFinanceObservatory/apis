"""Acceptance cases for a card's description, written and rendered by the assembler.

A card's description is composed in `_finish_candidate` from the record of the version the
card draws, which the frame store attaches as `ResolvedFrame.description_record`, the card's
selection facts and today's vocabulary, which `write_component` and `render_component` read
from an injected `VocabularySource`. `stamp_envelope` places it in the envelope.

- Create and revise store the description and its vocabulary revision in the card payload.
  An issued revision keeps its payload byte for byte, whatever the vocabulary or the version's
  record does later.
- A revise is a no-op when its envelope equals the head's in everything a reader sees. One
  that gains or rewords a description, or changes a source, citation or warning, writes a
  revision.
- A create over a version with no record issues the card as before descriptions, and the
  card gains one at its next revision or refresh.
- A live-share render composes per request, stores nothing, and marks its description
  `rendering: "live"` with the frame it rendered on.
- The envelope size bound counts `description`.
- The description matches what the card draws. A stat card's change is a card step. A
  source card takes its source's document. A note narration carries none.
- Under lineage-only `provenance` (U2, P26) a new card's `provenance` holds no `sources`,
  `freshness`, `warnings` or `citation`, and each `source_ref` names a
  `description.sources[].ref`.

These cases run against the catalogue bundle in the workspace.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime
import io
import json
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest

from dfo_apis.datasets.versions.manifests.description_facts import CHOICE_RANKING
from dfo_apis.datasets.versions.manifests.description_record import collapse_steps
from dfo_apis.presentation.frames import labels as frames_labels
from dfo_data_tools.assembler.core.errors import ResourceExhausted, SchemaInvalid
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame, RevisionRecord
from dfo_data_tools.assembler.core.write_token import (
    COMPONENT_WRITE_TOKEN_PREFIX,
    mint_write_token,
    write_token_digest,
)
from dfo_data_tools.assembler.intents.bind import bind_all
from dfo_data_tools.assembler.intents.reply import WriteReply
from dfo_data_tools.assembler.intents.resolve import resolve_selectors
from dfo_data_tools.assembler.mint.card_description import (
    DescribedRevision,
    _card_vocabulary,
    with_card_description,
)
from dfo_data_tools.assembler.mint.dispatch import mint_component
from dfo_data_tools.assembler.pipeline.describe_component import get_component
from dfo_data_tools.assembler.pipeline.export_component import export_component_data
from dfo_data_tools.assembler.pipeline.render import render_component
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.frames import build_resolved_frame, malaria_ethiopia_frame_ref
from dfo_data_tools.description.records.card_facts import CardFacts
from dfo_data_tools.description.records.facts import (
    Builds,
    CaveatFact,
    CodeIndexStamp,
    ComputedFacts,
    DescriptionRecord,
    DimensionFacts,
    DimensionValue,
    Evidence,
    FixedValue,
    InputVersion,
    LabelEvidence,
    SeriesFacts,
    SourceEvidence,
    SourceUnitCount,
    Span,
    StatusCounts,
    VariableFacts,
)
from dfo_data_tools.description.records.steps import Choice, Step, StepRef, VersionRef
from dfo_data_tools.description.records.stored import clipped
from dfo_data_tools.description.text import blocks as description_blocks
from dfo_data_tools.description.text.caveats_text import REPORTERS_SUMMED_TEXT
from dfo_data_tools.description.words.vocabulary import (
    SourceDocumentFacts,
    Vocabulary,
    build_vocabulary,
    vocabulary_revision,
)
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    DAC1,
    DAC2A,
    DAC2A_BILATERAL,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from tests.data_tools.assembler._pipeline_support import computed_record, malaria_intent

_CRS = "provenance/OECDCreditorReportingSystem"
_CRS_NAME = "OECD Creditor Reporting System (CRS)"
_RECIPIENTS = ("country/ETH", "country/GHA", "country/KEN")
_PERIODS = ("2020", "2021", "2022")
_CLOCK = datetime.datetime(2026, 10, 11, 12, 0, tzinfo=datetime.UTC)
_LEGACY = Path(__file__).parent.parent / "fixtures" / "legacy_line_chart_revision.json"
_DOWNLOADED = "2026-10-08"
_NEXT_RELEASE = "2026-12"
_MOVED_PROVENANCE = frozenset({"sources", "freshness", "warnings", "citation"})


def _clock() -> datetime.datetime:
    return _CLOCK


# -- inputs: a frame, its version's record, the vocabulary -----------------------------------


def malaria_frame(
    *,
    frame_ref: FrameRef | None = None,
    recipients: Sequence[str] = _RECIPIENTS,
    moved_by: float = 0.0,
    provenance: str | None = _CRS,
) -> ResolvedFrame:
    """Malaria grant disbursements to three recipients from 2020 to 2022, from the CRS, or
    from no source the rows name when `provenance` is `None`."""
    return build_resolved_frame(
        frame_ref=frame_ref or malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": recipient,
                "time_period": period,
                "value": 100.0 * (n + 1) + 10.0 * p + moved_by,
                "unit": "CurrencyUSD",
                "measurementMethod": None,
                "provenance": provenance,
            }
            for n, recipient in enumerate(recipients)
            for p, period in enumerate(_PERIODS)
        ],
        labels={"country/ETH": "Ethiopia", "country/GHA": "Ghana", "country/KEN": "Kenya"},
    )


def description_record(
    frame: ResolvedFrame, *, source: str = _CRS, series: int = len(_RECIPIENTS)
) -> DescriptionRecord:
    """The record Datasets wrote for `frame`'s version: one variable, its series, one source.
    An `ops_` version's record says it was computed from the malaria version."""
    computed = frame.frame_ref.spec_id.startswith("ops_")
    malaria = malaria_ethiopia_frame_ref()
    return DescriptionRecord(
        id=frame.frame_ref.spec_id,
        content_version=frame.frame_ref.content_version,
        schema_version=2,
        basis="mint",
        index_stamp=None,
        variables=None
        if computed
        else VariableFacts(
            shape=[],
            variable="MalariaGrantDisbursements",
            fixed=[FixedValue(property="financialFlowType", value="Disbursement")],
            dimensions=None,
            admitted_at_mint=1,
            admitted_from="resolved_variables",
            with_data=1,
        ),
        computed=ComputedFacts(
            inputs=[InputVersion(id=malaria.spec_id, content_version=malaria.content_version)],
            composed=None,
        )
        if computed
        else None,
        series=SeriesFacts(
            series=series,
            rows=None,
            periods=None,
            span=Span(start="2015", end="2024"),
            grain="year",
            latest_period="2024",
            series_reaching_latest=None,
            entities_by_role=None,
            by_source_unit=[SourceUnitCount(source=source, unit=None, series=series)],
            status=StatusCounts(estimated=None, provisional=None),
        ),
        steps=[],
        caveats=[],
        evidence=Evidence(
            prepared=datetime.date(2026, 9, 28),
            title="Malaria grant disbursements",
            sources=[
                SourceEvidence(
                    ref=source, name=source, licence=None, downloaded=None, pipeline_steps=None
                )
            ],
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=None, code_index=None, coverage=None, method_status=None
            ),
        ),
        late_fields=[],
    )


@cache
def todays_vocabulary(
    ethiopia: str = "Ethiopia",
    crs: str = _CRS_NAME,
    ghana: str = "Ghana",
    measure: str | None = None,
) -> Vocabulary:
    """Today's words, as the vocabulary source gives them. `measure` labels the malaria
    variable the frame holds, which the measure is named by."""
    return build_vocabulary(
        index=get_index(),
        measure_index=get_measure_index(),
        labels={
            _CRS: crs,
            "src_oecd_dac": "OECD DAC",
            "country/ETH": ethiopia,
            "country/GHA": ghana,
            "country/KEN": "Kenya",
        }
        | ({"MalariaGrantDisbursements": measure} if measure is not None else {}),
        sources={
            _CRS: SourceDocumentFacts(
                publisher=None, last_downloaded=_DOWNLOADED, next_release=_NEXT_RELEASE
            )
        },
        graph_generation=None,
        catalogue_build=None,
    )


def _vocabulary_port() -> Any:
    """The fake of the vocabulary port cards read their words through. Every test reaches it
    before building a described frame, so a tree without the port fails on this import."""
    from dfo_data_tools.assembler.testing.fakes import FakeVocabularySource

    return FakeVocabularySource


def vocabulary_source(vocabulary: Vocabulary) -> Any:
    return _vocabulary_port()(vocabulary=vocabulary)


def described_frame(
    frame: ResolvedFrame,
    record: DescriptionRecord | None = None,
    *,
    graph_generation: str = "gen-1",
    catalogue_build: str = "build-1",
) -> ResolvedFrame:
    """`frame` as the frame store loads it once its version's record exists, its labels read
    at `dfo_data_tools.platform.generation` under catalogue build `catalogue_build`."""
    _vocabulary_port()
    return dataclasses.replace(
        frame,
        description_record=record or description_record(frame),
        graph_generation=graph_generation,
        catalogue_build=catalogue_build,
    )


def _revision(frame: ResolvedFrame) -> str:
    """The vocabulary revision of a card drawn from `frame`."""
    return vocabulary_revision(
        index_stamp=get_index().stamp.content_hash,
        graph_generation=frame.graph_generation,
        catalogue_build=frame.catalogue_build,
    )


def member_intent(frame: ResolvedFrame, member: str, **fields: object) -> dict[str, object]:
    ref = frame.frame_ref
    intent: dict[str, object] = {
        "type": member,
        "frame_ref": {"spec_id": ref.spec_id, "content_version": ref.content_version},
    }
    if member not in ("source_card",):
        intent["select"] = {
            "stat_var": "dcid:MalariaGrantDisbursements",
            "recipient": "country/ETH",
        }
    return intent | fields


def write(
    intent: Mapping[str, object],
    *,
    vocabulary: Vocabulary,
    frame_store,
    revision_store,
    release_registry,
    component_id: str | None = None,
    write_token: str | None = None,
) -> WriteReply:
    return write_component(
        intent=intent,
        component_id=component_id,
        write_token=write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=vocabulary_source(vocabulary),
        clock=_clock,
    )


def _bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _stored(revision_store, component_id: str) -> list[bytes]:
    """Every stored revision's payload, oldest first."""
    head = revision_store.read_current(component_id=component_id)
    return [
        _bytes(revision_store.read_revision(component_id=component_id, revision=n).resolved_payload)
        for n in range(1, head.revision + 1)
    ]


def _description(payload: Mapping[str, object]) -> dict[str, Any]:
    return cast("dict[str, Any]", payload["description"])


def _source_refs(component: object) -> Iterator[str]:
    """Every `source_ref` and `source_refs` member at any depth of a component."""
    if isinstance(component, Mapping):
        for key, value in component.items():
            if key == "source_ref":
                yield cast(str, value)
            elif key == "source_refs":
                yield from cast("list[str]", value)
            else:
                yield from _source_refs(value)
    elif isinstance(component, list):
        for item in component:
            yield from _source_refs(item)


# -- case 2: an issued revision keeps its payload ---------------------------------------------


_ETHIOPIA_REWORDED = "Federal Democratic Republic of Ethiopia"


@pytest.mark.parametrize(
    ("words", "revision"),
    [
        pytest.param({"ghana": "Republic of Ghana"}, 1, id="no-served-word-moves"),
        pytest.param({"crs": "OECD CRS"}, 2, id="the-source-is-reworded"),
        pytest.param({"ethiopia": _ETHIOPIA_REWORDED}, 2, id="the-place-the-lead-names-moves"),
    ],
)
def test_an_issued_revision_keeps_its_payload_through_a_vocabulary_change(
    frame_store, revision_store, release_registry, words, revision
):
    """Today's words and the frame's read move after the card is issued. The stored revision
    and a read of it keep the bytes it was issued with; a live render takes the new words.

    A same-intent revise compares what a reader sees. Where no word the card serves moves, it
    is a no-op, though the vocabulary revision moved with the graph generation. Where the
    source the card names, or the place its lead names, is reworded, it writes a revision with
    the new words."""
    measure = "Malaria grant disbursements"
    today, later = todays_vocabulary(measure=measure), todays_vocabulary(measure=measure, **words)
    frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=today,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    issued = _bytes(created.resolved_payload)

    reread = described_frame(malaria_frame(), graph_generation="gen-2")
    assert _revision(reread) != _revision(frame)
    frame_store.put(resolved_frame=reread)
    revised = write(
        {"title": "Malaria grants to Ethiopia"},
        vocabulary=later,
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=frame.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=vocabulary_source(later),
        clock=_clock,
    )

    assert revised.revision == revision
    assert _stored(revision_store, created.component_id)[0] == issued
    if revision == 1:
        assert _bytes(revised.resolved_payload) == issued
        assert _stored(revision_store, created.component_id) == [issued]
    elif "crs" in words:
        sources = _description(revised.resolved_payload)["sources"]
        assert [source["label"] for source in sources] == ["OECD CRS"]
    else:
        assert _description(revised.resolved_payload)["lead"] == (
            f"Malaria grant disbursements for {_ETHIOPIA_REWORDED} stood at US$120 in 2022."
        )
    read = get_component(
        component_id=created.component_id, revision=1, revision_store=revision_store
    )
    assert _bytes(cast("Mapping[str, object]", read["resolved_payload"])) == issued
    assert _description(created.resolved_payload)["built_from"]["vocabulary"] == _revision(frame)
    assert _description(rendered.resolved_payload)["built_from"]["vocabulary"] == _revision(reread)


def test_a_card_created_before_its_versions_record_gains_a_description_at_its_next_revision(
    frame_store, revision_store, release_registry
):
    """A create over a version with no record issues the card as before descriptions: the
    legacy provenance members and no `description`. Once the record exists, the next
    content-changing revision carries a description and lineage-only provenance, and a
    refresh renders one."""
    source = vocabulary_source(todays_vocabulary())
    bare = malaria_frame()
    frame_store.put(resolved_frame=bare)
    created = write_component(
        intent=member_intent(bare, "line_chart", title="Malaria grants to Ethiopia"),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=source,
        clock=_clock,
    )

    assert "description" not in created.resolved_payload
    assert _MOVED_PROVENANCE.issubset(cast("dict", created.resolved_payload["provenance"]))

    frame_store.put(resolved_frame=described_frame(bare))
    revised = write_component(
        intent={"title": "Malaria grants to Ethiopia, 2020 to 2022"},
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=source,
        clock=_clock,
    )
    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=bare.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=source,
        clock=_clock,
    )

    assert revised.revision == 2
    assert _description(revised.resolved_payload)["describes"]["revision"] == 2
    assert not _MOVED_PROVENANCE & set(cast("dict", revised.resolved_payload["provenance"]))
    assert _description(rendered.resolved_payload)["rendering"] == "live"


def test_an_issued_revision_keeps_its_payload_when_its_versions_record_arrives_later(
    frame_store, revision_store, release_registry
):
    """The Datasets backfill writes a record for a version first read without one. A card
    issued before it keeps its stored bytes and a read returns them. A revise with the intent
    it was issued with writes a revision that carries the description, and a live render
    describes the card from the record."""
    vocabulary = todays_vocabulary()
    source = vocabulary_source(vocabulary)
    bare = malaria_frame()
    frame_store.put(resolved_frame=bare)
    created = write_component(
        intent=member_intent(bare, "line_chart", title="Malaria grants to Ethiopia"),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=source,
        clock=_clock,
    )
    issued = _bytes(created.resolved_payload)

    frame_store.put(resolved_frame=described_frame(bare))
    revised = write(
        {"title": "Malaria grants to Ethiopia"},
        vocabulary=vocabulary,
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=bare.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=source,
        clock=_clock,
    )

    assert revised.revision == 2
    assert _description(revised.resolved_payload)["describes"]["revision"] == 2
    assert _stored(revision_store, created.component_id)[0] == issued
    read = get_component(
        component_id=created.component_id, revision=1, revision_store=revision_store
    )
    assert _bytes(cast("Mapping[str, object]", read["resolved_payload"])) == issued
    assert _description(rendered.resolved_payload)["rendering"] == "live"


# -- P11 and the size bound ---------------------------------------------------------------------


_OPS_FRAME = FrameRef(spec_id="ops_" + "c" * 32, content_version="ocv_" + "d" * 32)


_DATASET_CITATION = "Unnamed source (2026), via the Development Finance Observatory"
_OPS_CITATION = "Unnamed source (2026), processed by the Development Finance Observatory"


@pytest.mark.parametrize(
    ("ops_frame", "head_execution_ref", "replay_key", "recorded", "citation", "revision"),
    [
        pytest.param(None, None, None, False, _DATASET_CITATION, 1, id="dataset-frame"),
        pytest.param(
            _OPS_FRAME,
            None,
            "rpk_" + "a" * 32,
            False,
            _OPS_CITATION,
            1,
            id="ops-frame-head-without-key",
        ),
        pytest.param(
            _OPS_FRAME,
            "rpk_" + "b" * 32,
            "rpk_" + "a" * 32,
            False,
            _OPS_CITATION,
            2,
            id="ops-frame-key-moved",
        ),
        pytest.param(
            None,
            None,
            None,
            True,
            _DATASET_CITATION,
            2,
            id="dataset-frame-whose-version-now-has-a-record",
        ),
        pytest.param(None, None, None, False, None, 2, id="dataset-frame-earlier-citation-line"),
    ],
)
def test_a_revise_of_a_head_issued_before_descriptions(
    frame_store,
    revision_store,
    release_registry,
    release,
    ops_frame: FrameRef | None,
    head_execution_ref: str | None,
    replay_key: str | None,
    recorded: bool,
    citation: str | None,
    revision: int,
):
    """A line chart issued before descriptions, as the assembler stored it then, revised with
    the same intent. On its frame, whose version has no record, the revise writes no revision
    and keeps the head's bytes. Once the version has a record, the revise writes a revision
    that carries the description.

    Over an `ops_` frame the candidate names the frame's replay key as `execution_ref`. A head
    that stores null there still equals it; a head that names another key does not.

    The head's provenance citation is a line a reader sees, so the rows above store the line
    the mint writes (`citation`), and a head keeping the line it was issued with
    (`None`) gains a revision."""
    legacy_text = _LEGACY.read_text()
    frame, _ = malaria_intent()
    if ops_frame is not None:
        legacy_text = legacy_text.replace(frame.frame_ref.spec_id, ops_frame.spec_id).replace(
            frame.frame_ref.content_version, ops_frame.content_version
        )
        frame = dataclasses.replace(frame, frame_ref=ops_frame, replay_key=replay_key)
    legacy = json.loads(legacy_text)
    legacy["resolved_payload"]["provenance"]["execution_ref"] = head_execution_ref
    # The frame's manifest cites nothing, so the mint finds no name for its source.
    legacy["resolved_payload"]["provenance"]["sources"][0]["name"] = "Unnamed source"
    if citation is not None:
        legacy["resolved_payload"]["provenance"]["citation"] = citation
    frame_store.put(
        resolved_frame=described_frame(
            frame, description_record(frame, source="src_oecd_dac", series=1)
        )
        if recorded
        else frame
    )
    component_id = revision_store.allocate_component_id()
    token = mint_write_token(prefix=COMPONENT_WRITE_TOKEN_PREFIX)
    payload = legacy["resolved_payload"] | {
        "component_id": component_id,
        "catalog_version": release.catalog_version,
        "schema_version": release.schema_version,
    }
    with revision_store.begin_write(
        component_id=component_id,
        is_create=True,
        composition_id=None,
        write_token_sha256=write_token_digest(token),
    ) as ctx:
        ctx.append(
            record=RevisionRecord(
                component_id=component_id,
                revision=1,
                stored_intent=legacy["stored_intent"],
                resolved_payload=payload,
                catalog_version=release.catalog_version,
                schema_version=release.schema_version,
                formatter_profile=release.formatter_profile,
                series_coordinates=legacy["series_coordinates"],
            ),
            composition_entry=None,
        )

    revised = write(
        {"title": legacy["stored_intent"]["title"]},
        vocabulary=todays_vocabulary(),
        component_id=component_id,
        write_token=token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == revision
    assert ("description" in revised.resolved_payload) is recorded
    if revision == 1:
        assert revised.changed == ()
        assert _stored(revision_store, component_id) == [_bytes(payload)]


_HEALED_CITATION = {
    "sources": [
        {"ref": _CRS, "label": _CRS_NAME, "url": "https://www.oecd.org/crs", "license": "CC BY 4.0"}
    ]
}
_COVERAGE_WARNING = {"code": "coverage_below_scope", "severity": "warn", "message": "Less asked."}


@pytest.mark.parametrize(
    ("manifest", "revision"),
    [
        pytest.param({}, 1, id="control-the-same-manifest"),
        pytest.param({"citation": _HEALED_CITATION}, 2, id="the-citation-heals"),
        pytest.param({"warnings": [_COVERAGE_WARNING]}, 2, id="a-warning-arrives"),
    ],
)
def test_a_revise_over_a_version_without_a_record_writes_a_changed_provenance(
    frame_store, revision_store, release_registry, manifest, revision
):
    """A card issued over a version with no record, while its citation's documentation read
    had failed, gives its source by dcid with no name, url or licence. A same-intent revise on the
    frame read again writes a revision when the citation has healed or the manifest names a
    warning, and is a no-op on the same manifest."""
    bare = malaria_frame()
    frame_store.put(resolved_frame=bare)
    created = write(
        member_intent(bare, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(
        resolved_frame=dataclasses.replace(bare, manifest={"schema_version": 1, **manifest})
    )

    revised = write(
        {"title": "Malaria grants to Ethiopia"},
        vocabulary=todays_vocabulary(),
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == revision
    provenance = cast("dict[str, Any]", revised.resolved_payload["provenance"])
    assert [source["name"] for source in provenance["sources"]] == [
        _CRS_NAME if "citation" in manifest else "Unnamed source"
    ]
    assert [warning["detail"] for warning in provenance["warnings"]] == (
        ["Less asked."] if "warnings" in manifest else []
    )


def _measured(payload: Mapping[str, object]) -> int:
    """The bytes the size bound measures: the component, its provenance and its description,
    in the encoding a response sends them in."""
    return len(
        json.dumps(
            {key: payload[key] for key in ("component", "provenance", "description")},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


@pytest.mark.parametrize(
    ("headroom", "refused"),
    [
        pytest.param(-1, True, id="one-byte-under-the-card-with-its-description-refuses"),
        pytest.param(0, False, id="control-exactly-the-card-with-its-description-writes"),
    ],
)
@pytest.mark.parametrize(
    "computed",
    [
        pytest.param(False, id="dataset-version"),
        pytest.param(True, id="computed-version-whose-rows-name-no-source"),
    ],
)
def test_the_envelope_size_bound_counts_the_description(
    frame_store, revision_store, release_registry, monkeypatch, headroom, refused, computed
):
    if computed:
        bare = computed_frame()
        frame = described_frame(bare, _computed_record(bare))
    else:
        frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    intent = member_intent(frame, "line_chart", title="Malaria grants to Ethiopia")
    first = write(
        intent,
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    monkeypatch.setattr(
        "dfo_data_tools.assembler.pipeline.candidate.MAX_ENVELOPE_BYTES",
        _measured(first.resolved_payload) + headroom,
    )

    def again() -> WriteReply:
        return write(
            intent,
            vocabulary=todays_vocabulary(),
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )

    if refused:
        with pytest.raises(ResourceExhausted) as exhausted:
            again()
        assert exhausted.value.limit_name == "MAX_ENVELOPE_BYTES"
    else:
        assert _measured(again().resolved_payload) == _measured(first.resolved_payload)


_OVERSIZE_DIMENSIONS = tuple(f"dim{n:02d}" for n in range(32))
_OVERSIZE_SERIES = 24


def _oversize_code(prop: str, series: int) -> str:
    return f"code/{prop}/{series:02d}"


def _oversize_variable(series: int) -> str:
    return f"OversizeVariable{series:02d}"


@pytest.mark.parametrize(
    ("label_length", "defined", "listed"),
    [
        pytest.param(20, [30, 31], list(range(32)), id="definitions-given-up"),
        pytest.param(500, [], list(range(12, 32)), id="values-given-up"),
    ],
)
def test_a_card_whose_drawn_definitions_overrun_the_envelope_degrades_and_mints(
    frame_store, revision_store, release_registry, label_length, defined, listed
):
    """24 variables drawn across 32 dimensions, each value defined at the schema's 4,096
    characters, would encode to about 3.2 MB, over the 2 MiB envelope bound. The card mints
    under it. Its lists give up their definitions first, keeping their labels, one at a time
    and the largest first, the earlier of equal ones first, so short labels leave the last
    two lists defined. Long labels leave no definition and the lists then give up their
    values in the same order, leaving counts and a gap naming each list given up."""
    from dfo_data_tools.description.text.blocks import DRAWN_VALUES_BUDGET_BYTES
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow

    variables = [_oversize_variable(n) for n in range(_OVERSIZE_SERIES)]
    rows = [
        {
            "stat_var": f"dcid:{variable}",
            "recipient": "country/ETH",
            "time_period": period,
            "value": 100.0 * n + p,
            "unit": "CurrencyUSD",
            "measurementMethod": None,
            "provenance": _CRS,
        }
        for n, variable in enumerate(variables)
        for p, period in enumerate(_PERIODS)
    ]
    frame = build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(), role_keys=("recipient",), rows=rows
    )
    record = description_record(frame, series=_OVERSIZE_SERIES)
    assert record.variables is not None
    record = record.model_copy(
        update={
            "index_stamp": CodeIndexStamp(
                content_hash="index-hash", exported_at="2026-10-11T00:00:00Z", graph_endpoint="dev"
            ),
            "variables": record.variables.model_copy(
                update={
                    "dimensions": [
                        DimensionFacts(
                            property=prop,
                            within=None,
                            values=[
                                DimensionValue(value=_oversize_code(prop, n), variables=1)
                                for n in range(_OVERSIZE_SERIES)
                            ],
                            undeclared_variables=0,
                            partial=False,
                        )
                        for prop in _OVERSIZE_DIMENSIONS
                    ]
                }
            ),
        }
    )
    codes = [_oversize_code(prop, n) for prop in _OVERSIZE_DIMENSIONS for n in range(24)]
    base = todays_vocabulary()
    index = CodeIndex(
        stamp=base.index.stamp,
        declarations=base.index.declarations.values(),
        codes=base.index.codes,
        statvars=base.index.statvars,
        datasets=base.index.datasets.values(),
        dataset_members={d: base.index.provenances_of(d) for d in base.index.datasets},
        listed_statvars=[
            StatVarRow(
                dcid=variable,
                population_type=None,
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=(),
                constraint_properties={
                    prop: _oversize_code(prop, n) for prop in _OVERSIZE_DIMENSIONS
                },
            )
            for n, variable in enumerate(variables)
        ],
    )
    vocabulary = build_vocabulary(
        index=index,
        measure_index=base.measure_index,
        labels={**base.labels, **{code: code.ljust(label_length, "x") for code in codes}},
        sources=base.sources,
        graph_generation=None,
        catalogue_build=None,
        definitions=dict.fromkeys(codes, "d" * 4096),
    )
    frame_store.put(resolved_frame=described_frame(frame, record))

    created = write(
        member_intent(frame, "table", select={"stat_var": [f"dcid:{v}" for v in variables]}),
        vocabulary=vocabulary,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    description = _description(created.resolved_payload)
    dimensions = description["about"]["drawn"]["dimensions"]
    values = [dimension["values"] for dimension in dimensions if "values" in dimension]
    assert _measured(created.resolved_payload) < 2 * 1024 * 1024
    assert len(json.dumps(values, separators=(",", ":")).encode()) <= DRAWN_VALUES_BUDGET_BYTES
    assert [dimension["count"] for dimension in dimensions] == [_OVERSIZE_SERIES] * 32
    assert [n for n, dimension in enumerate(dimensions) if "values" in dimension] == listed
    assert [
        n
        for n, dimension in enumerate(dimensions)
        if any("definition" in value for value in dimension.get("values", ()))
    ] == defined
    assert [gap for gap in description["gaps"] if gap.startswith("about.drawn.dimensions")] == [
        *(f"about.drawn.dimensions.{n}.property.label" for n in range(32)),
        *(f"about.drawn.dimensions.{n}.values" for n in range(32) if n not in listed),
    ]


# -- where a description is stored and where it is composed per request ------------------------


def test_create_and_revise_store_a_description_with_its_vocabulary_revision(
    frame_store, revision_store, release_registry
):
    vocabulary = todays_vocabulary()
    frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=vocabulary,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    revised = write(
        {"title": "Malaria grants to Ethiopia, 2020 to 2022"},
        vocabulary=vocabulary,
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    for reply, revision in ((created, 1), (revised, 2)):
        stored = revision_store.read_revision(component_id=created.component_id, revision=revision)
        assert _bytes(stored.resolved_payload) == _bytes(reply.resolved_payload)
        description = _description(stored.resolved_payload)
        assert description["describes"] == {
            "kind": "card_revision",
            "component_id": created.component_id,
            "revision": revision,
        }
        assert description["built_from"]["vocabulary"] == _revision(frame)
        assert "rendering" not in description
        assert "frame" not in description


def test_a_live_render_composes_its_description_and_stores_nothing(
    frame_store, revision_store, release_registry
):
    """A refresh renders revision 1 on a later frame of the same dataset. Its description
    carries `rendering: "live"`, that frame, the vocabulary revision of that frame's read and
    the lead of that frame's values, and the revision store holds exactly what it held
    before."""
    issued_with = todays_vocabulary(measure="Malaria grant disbursements")
    frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=issued_with,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    before = _stored(revision_store, created.component_id)
    target = FrameRef(
        spec_id=frame.frame_ref.spec_id, content_version="cv_0123456789abcdef0123456789abcdef"
    )
    target_frame = described_frame(
        malaria_frame(frame_ref=target, moved_by=5.0), graph_generation="gen-2"
    )
    frame_store.put(resolved_frame=target_frame)

    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=target,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=vocabulary_source(issued_with),
        clock=_clock,
    )

    description = _description(rendered.resolved_payload)
    assert description["rendering"] == "live"
    assert description["frame"] == {"id": target.spec_id, "content_version": target.content_version}
    assert description["built_from"]["vocabulary"] == _revision(target_frame)
    assert description["describes"]["revision"] == 1
    assert _description(created.resolved_payload)["lead"] == (
        "Malaria grant disbursements for Ethiopia stood at US$120 in 2022."
    )
    assert (
        description["lead"] == "Malaria grant disbursements for Ethiopia stood at US$125 in 2022."
    )
    assert _stored(revision_store, created.component_id) == before


@pytest.mark.parametrize(
    ("graph_generation", "catalogue_build", "moves"),
    [
        pytest.param("gen-1", "build-1", False, id="neither-moves"),
        pytest.param("gen-2", "build-1", True, id="graph-generation-moves"),
        pytest.param("gen-1", "build-2", True, id="catalogue-build-moves"),
    ],
)
def test_a_cards_vocabulary_revision_moves_with_its_frames_graph_generation_and_catalogue_build(
    frame_store, revision_store, release_registry, graph_generation, catalogue_build, moves
):
    """A render over the card's frame read again names that read's generation and build."""
    frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(
        resolved_frame=described_frame(
            malaria_frame(), graph_generation=graph_generation, catalogue_build=catalogue_build
        )
    )

    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=frame.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=vocabulary_source(todays_vocabulary()),
        clock=_clock,
    )

    issued = _description(created.resolved_payload)["built_from"]["vocabulary"]
    live = _description(rendered.resolved_payload)["built_from"]["vocabulary"]
    assert live.startswith("voc_")
    assert (live != issued) is moves


# -- journey 1: a card's description matches what it draws -------------------------------------


def _create(member: str, frame_store, revision_store, release_registry, **fields: object):
    frame = described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)
    return write(
        member_intent(frame, member, **fields),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


def _step(description: Mapping[str, Any], op: str) -> tuple[int, dict[str, Any]]:
    steps = cast("list[dict[str, Any]]", description["steps"])
    (found,) = [(n, step) for n, step in enumerate(steps) if step["op"] == op]
    return found


@pytest.mark.parametrize(
    ("member", "select", "drawn"),
    [
        pytest.param(
            "line_chart",
            {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"},
            ["country/ETH"],
            id="line-chart-of-one-recipient",
        ),
        pytest.param(
            "table",
            {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": list(_RECIPIENTS)},
            sorted(_RECIPIENTS),
            id="table-of-three-recipients",
        ),
    ],
)
def test_a_cards_description_counts_the_series_it_draws(
    frame_store, revision_store, release_registry, member, select, drawn
):
    """The frame holds three recipients. The description's selection names the recipients
    the card draws, its series count is theirs, and its sources count only them."""
    created = _create(
        member,
        frame_store,
        revision_store,
        release_registry,
        select=select,
        window={"start": "2020", "end": "2022"},
    )
    description = _description(created.resolved_payload)

    _, select_step = _step(description, "select")
    assert select_step["params"]["coordinates"]["recipient"] == drawn
    assert select_step["params"]["window"] == {"start": "2020", "end": "2022"}
    assert select_step["kept"] == {"series": len(drawn)}
    assert description["about"]["drawn"]["series"] == len(drawn)
    assert [(source["ref"], source["series"]) for source in description["sources"]] == [
        (_CRS, len(drawn))
    ]


_TOP_DONOR_FRAME = FrameRef(spec_id="ops_" + "e" * 32, content_version="ocv_" + "e" * 32)
_IDA = "InternationalDevelopmentAssociation"
_USA = "country/USA"
_GBR = "country/GBR"
_IDA_NAME = "International Development Association"
_GBR_NAME = "United Kingdom"
_USA_NAME = "United States of America"
# Each year's top donor of net ODA to Kenya, as the deployed per-period rank kept it.
_TOP_DONOR_BY_YEAR = (
    ("2018", _USA, 829_231_420.0),
    ("2019", _IDA, 1_357_452_310.0),
    ("2020", _IDA, 1_570_237_409.0),
    ("2021", _IDA, 1_151_749_460.0),
    ("2022", _IDA, 938_795_140.0),
)
_TOP_ONE = {
    "id": "s2",
    "op": "rank",
    "input": "s1",
    "policy": "rank_what_is_present",
    "params": {
        "aggregation": "sum",
        "limit": 1,
        "order": "descending",
        "per_period": True,
        "rank_by": ["financingProvider"],
    },
}
# The table of the Kenya frame as a per-period top one: each year's top donor alone.
_KEPT = [
    (year, _IDA_NAME if provider == _IDA else _USA_NAME, value)
    for year, provider, value in _TOP_DONOR_BY_YEAR
]
# The table of a frame that selects nothing in each period: both donors in every year, a
# year a donor holds no row in reading `missing`.
_PADDED = sorted(
    [(year, _IDA_NAME, "missing") for year, provider, _ in _TOP_DONOR_BY_YEAR if provider != _IDA]
    + [(year, _USA_NAME, "missing") for year, provider, _ in _TOP_DONOR_BY_YEAR if provider != _USA]
    + [
        (year, _IDA_NAME if provider == _IDA else _USA_NAME, value)
        for year, provider, value in _TOP_DONOR_BY_YEAR
    ]
)
_ALL_YEARS = tuple(year for year, _, _ in _TOP_DONOR_BY_YEAR)


def _two_sided(op: str, **inputs: str) -> dict[str, object]:
    """The record of `op` reading the earlier steps `inputs` names by role."""
    return {"id": "s3", "op": op, "inputs": inputs}


_VALUE_FILTER = {
    "id": "s2",
    "op": "filter",
    "input": "s1",
    "params": {"predicates": [{"column": "value", "op": "gt", "operand": 8e8}]},
}


def _top_donor_card(
    frame_store,
    revision_store,
    release_registry,
    *,
    steps: Sequence[Mapping[str, object]] | None,
    top_donors: Sequence[tuple[str, str, float]] = _TOP_DONOR_BY_YEAR,
    years: Sequence[str] | None = None,
    donors: Sequence[str] | str | None = None,
    member: str = "table",
    window: Mapping[str, object],
    vocabulary: Vocabulary | None = None,
    input_records: Sequence[DescriptionRecord] = (),
) -> WriteReply:
    """A `member` card, by default a table, naming `donors`, one donor or a list, by default
    every donor of `top_donors`, over `window`, from a frame holding each year's top donor to
    Kenya in `years`, by default every year, computed by `steps` after its retrieve, or with
    no description record when `steps` is `None`, in the words of `vocabulary`, by default
    `_vocabulary()`, with the records of its inputs `input_records`."""
    frame = described_frame(
        build_resolved_frame(
            frame_ref=_TOP_DONOR_FRAME,
            role_keys=("financingProvider",),
            rows=[
                {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "financingProvider": provider,
                    "time_period": year,
                    "value": value,
                    "unit": "CurrencyUSD",
                    "measurementMethod": None,
                    "provenance": None,
                }
                for year, provider, value in top_donors
                if years is None or year in years
            ],
            labels={_IDA: _IDA_NAME, _USA: _USA_NAME, _GBR: _GBR_NAME},
        ),
        None if steps is None else computed_record(frame_ref=_TOP_DONOR_FRAME, steps=steps),
    )
    frame_store.put(resolved_frame=dataclasses.replace(frame, input_records=input_records))
    return write(
        member_intent(
            frame,
            member,
            select={
                "stat_var": "dcid:MalariaGrantDisbursements",
                "financingProvider": donors
                if isinstance(donors, str)
                else list(donors or dict.fromkeys(one for _, one, _ in top_donors)),
            },
            window=window,
        ),
        vocabulary=vocabulary or todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


def _table_cells(payload: Mapping[str, object]) -> list[tuple[str, str, object]]:
    """Each table row as `(period, donor, value or status)`, sorted."""
    rows = cast("list[dict[str, Any]]", cast("dict[str, Any]", payload["component"])["rows"])
    return sorted(
        (
            row["period"],
            row["dimensions"]["financingProvider"],
            row["value"] if "value" in row else row["status"],
        )
        for row in rows
    )


@pytest.mark.parametrize(
    ("steps", "years", "cells"),
    [
        pytest.param(
            [_TOP_ONE],
            ("2018", "2019", "2020", "2021", "2022"),
            _KEPT,
            id="top-one",
        ),
        pytest.param(
            [_TOP_ONE, {**_VALUE_FILTER, "id": "s3", "input": "s2"}],
            ("2018", "2019", "2020", "2021", "2022"),
            _KEPT,
            id="filter-over-a-per-period-top-one",
        ),
        pytest.param(
            [_TOP_ONE],
            ("2018", "2019", "2021", "2022"),
            [
                ("2018", _USA_NAME, 829_231_420.0),
                ("2019", _IDA_NAME, 1_357_452_310.0),
                ("2020", _IDA_NAME, "missing"),
                ("2020", _USA_NAME, "missing"),
                ("2021", _IDA_NAME, 1_151_749_460.0),
                ("2022", _IDA_NAME, 938_795_140.0),
            ],
            id="top-one-over-a-year-no-donor-holds",
        ),
        pytest.param(
            [_VALUE_FILTER],
            ("2018", "2020", "2022"),
            [
                ("2018", _IDA_NAME, "missing"),
                ("2018", _USA_NAME, 829_231_420.0),
                ("2019", _IDA_NAME, "missing"),
                ("2019", _USA_NAME, "missing"),
                ("2020", _IDA_NAME, 1_570_237_409.0),
                ("2020", _USA_NAME, "missing"),
                ("2021", _IDA_NAME, "missing"),
                ("2021", _USA_NAME, "missing"),
                ("2022", _IDA_NAME, 938_795_140.0),
                ("2022", _USA_NAME, "missing"),
            ],
            id="value-filter",
        ),
        pytest.param(None, ("2018", "2019", "2020", "2021", "2022"), _PADDED, id="no-record"),
        pytest.param([], ("2018", "2019", "2020", "2021", "2022"), _PADDED, id="retrieve-only"),
        pytest.param(
            [
                {
                    **_TOP_ONE,
                    "params": {k: v for k, v in _TOP_ONE["params"].items() if k != "limit"},
                }
            ],
            ("2018", "2019", "2020", "2021", "2022"),
            _PADDED,
            id="per-period-rank-without-a-limit",
        ),
        pytest.param(
            [{**_TOP_ONE, "params": {**_TOP_ONE["params"], "per_period": False}}],
            ("2018", "2019", "2020", "2021", "2022"),
            _PADDED,
            id="whole-window-rank",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("share", denominator="s2", numerator="s1")],
            _ALL_YEARS,
            _PADDED,
            id="share-over-a-per-period-top-one",
        ),
        pytest.param(
            [
                _TOP_ONE,
                {
                    **_two_sided("share", denominator="s2", numerator="s1"),
                    "params": {
                        "denominator_by": {"financingProvider": "financingProvider"},
                        "numerator_by": ["financingProvider"],
                    },
                },
            ],
            _ALL_YEARS,
            _KEPT,
            id="share-over-a-per-period-top-one-by-donor",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("share", denominator="s1", numerator="s2")],
            _ALL_YEARS,
            _KEPT,
            id="share-of-a-per-period-top-one",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("share", denominator="s2", numerator="s2")],
            _ALL_YEARS,
            _KEPT,
            id="share-within-a-per-period-top-one",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("quotient", denominator="s1", numerator="s2")],
            _ALL_YEARS,
            _KEPT,
            id="quotient-of-a-per-period-top-one",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("join", left="s1", right="s2")],
            _ALL_YEARS,
            _KEPT,
            id="join-with-a-per-period-top-one",
        ),
        pytest.param(
            [_TOP_ONE, _two_sided("sum", left="s2", right="s1")],
            _ALL_YEARS,
            _PADDED,
            id="sum-with-a-per-period-top-one",
        ),
    ],
)
def test_a_table_over_a_per_period_top_one_lists_the_donors_each_year_kept(
    frame_store, revision_store, release_registry, steps, years, cells
):
    """A per-period top one, or a step reading only its output, leaves a donor out of a year
    another donor holds, so the table lists only the frame's rows there. A year no donor holds
    is a gap in the data and keeps a missing row per donor. A share, quotient or join takes its
    rows from a top one it reads as its numerator or either side, or as a denominator each
    donor is paired with by `denominator_by`, and keeps its selection. A frame that selects
    nothing in each period, whether a filter, a retrieve alone, a rank without a limit or over
    the whole window, a share over a whole top one or a sum with one computed it, or whose
    steps are unknown, pads every absent year."""
    created = _top_donor_card(
        frame_store,
        revision_store,
        release_registry,
        steps=steps,
        years=years,
        window={"start": "2018", "end": "2022"},
    )
    assert _table_cells(created.resolved_payload) == cells


def _malaria_input() -> DescriptionRecord:
    """The held record of the malaria version a top-donor frame was computed from."""
    return description_record(malaria_frame())


@pytest.mark.parametrize(
    ("steps", "lead"),
    [
        pytest.param(
            [],
            "Malaria grant disbursements for International Development Association stood at"
            " US$939 million in 2022; 1 of 2 series reports 2022.",
            id="retrieve-only",
        ),
        pytest.param([_TOP_ONE], None, id="a-top-donor-each-year-sums"),
        pytest.param(
            [
                {
                    **_TOP_ONE,
                    "params": {
                        k: v
                        for k, v in _TOP_ONE["params"].items()
                        if k not in ("limit", "aggregation")
                    },
                }
            ],
            None,
            id="rank-positions",
        ),
        pytest.param([_TOP_ONE, _two_sided("join", left="s1", right="s2")], None, id="a-join"),
    ],
)
def test_a_computed_card_leads_only_with_stored_values(
    frame_store, revision_store, release_registry, steps, lead
):
    """A card drawn from a computed version that retrieves its one input as stored leads as
    a dataset card does, naming the measure of the version it retrieves.
    The lead follows filters and per-period ranks with a limit after the retrieve; steps that
    sum, rank by position or join leave it a gap."""
    created = _top_donor_card(
        frame_store,
        revision_store,
        release_registry,
        steps=steps,
        member="line_chart",
        window={"start": "2018", "end": "2022"},
        vocabulary=todays_vocabulary(measure="Malaria grant disbursements"),
        input_records=(_malaria_input(),),
    )
    description = _description(created.resolved_payload)

    assert description["lead"] == lead
    assert ("lead" in description["gaps"]) is (lead is None)


def test_a_card_over_ranks_names_the_input_by_the_variables_own_name():
    """The frame labels the variable of its rows as ranks by it."""
    variable = "MalariaGrantDisbursements"
    frame = build_resolved_frame(
        frame_ref=_TOP_DONOR_FRAME,
        role_keys=(),
        rows=[],
        labels={variable: "Malaria grants", f"dcid:{variable}": "Rank by malaria grants"},
    )
    words = _card_vocabulary(
        vocabulary=dataclasses.replace(todays_vocabulary(), labels={}), resolved_frame=frame
    )
    assert words.label(variable) == "Malaria grants"


def test_a_table_over_a_per_period_top_one_describes_only_the_donors_it_lists(
    frame_store, revision_store, release_registry
):
    """From 2019 to 2022 the top donor is the International Development Association each
    year, so the table lists four of its rows, and its fact summary and description count
    and name that one donor."""
    created = _top_donor_card(
        frame_store,
        revision_store,
        release_registry,
        steps=[_TOP_ONE],
        window={"start": "2019", "end": "2022"},
    )
    payload = created.resolved_payload
    description = _description(payload)

    assert [cell[:2] for cell in _table_cells(payload)] == [
        (year, _IDA_NAME) for year in ("2019", "2020", "2021", "2022")
    ]
    assert [one["label"] for one in created.fact_summary["series"]] == [_IDA_NAME]
    _, select_step = _step(description, "select")
    assert select_step["params"]["coordinates"]["financingProvider"] == [_IDA]
    assert select_step["params"]["window"] == {"start": "2019", "end": "2022"}
    assert select_step["kept"] == {"series": 1}
    assert description["about"]["drawn"]["series"] == 1


_LATEST = {"anchor": "latest", "offset": 0}
_LAST_THREE_YEARS = {"start": {"anchor": "latest", "offset": -2}, "end": _LATEST}


@pytest.mark.parametrize(
    ("member", "donors", "window", "resolved", "cells"),
    [
        pytest.param(
            "table",
            (_IDA, _USA, _GBR),
            _LAST_THREE_YEARS,
            {"start": "2019", "end": "2021"},
            [("2019", _IDA_NAME, 3.0), ("2020", _USA_NAME, 4.0), ("2021", _GBR_NAME, 4.0)],
            id="every-donor",
        ),
        pytest.param(
            "table",
            (_IDA, _USA),
            _LAST_THREE_YEARS,
            {"start": "2018", "end": "2020"},
            [
                ("2018", _IDA_NAME, 3.0),
                ("2018", _USA_NAME, 3.0),
                ("2019", _IDA_NAME, 3.0),
                ("2020", _USA_NAME, 4.0),
            ],
            id="a-donor-left-out-leads-the-newest-year",
        ),
        pytest.param(
            "table",
            (_IDA, _USA),
            {"start": _LATEST, "end": _LATEST},
            {"start": "2020", "end": "2020"},
            [("2020", _USA_NAME, 4.0)],
            id="latest-year-a-donor-left-out-leads",
        ),
        pytest.param(
            "stat_card",
            _USA,
            {"start": _LATEST, "end": _LATEST},
            {"start": "2020", "end": "2020"},
            None,
            id="stat-card-a-donor-left-out-leads",
        ),
    ],
)
def test_a_rolling_card_over_a_per_period_top_one_ends_at_the_newest_year_its_donors_lead(
    frame_store, revision_store, release_registry, member, donors, window, resolved, cells
):
    """No year after 2018 has two of the three donors at the top, so "latest" is the newest
    year any of the card's donors leads, and no donor is named as left out there. The United
    Kingdom leads 2021, so a card without it ends at 2020, where the United States leads."""
    created = _top_donor_card(
        frame_store,
        revision_store,
        release_registry,
        steps=[_TOP_ONE],
        top_donors=(
            ("2018", _IDA, 3.0),
            ("2018", _USA, 3.0),
            ("2019", _IDA, 3.0),
            ("2020", _USA, 4.0),
            ("2021", _GBR, 4.0),
        ),
        donors=donors,
        member=member,
        window=window,
    )
    payload = created.resolved_payload
    if cells is None:
        component = cast("dict[str, Any]", payload["component"])
        assert (component["period"], component["value"]) == ("2020", 4.0)
    else:
        assert _table_cells(payload) == cells
    description = _description(payload)
    _, select_step = _step(description, "select")
    assert select_step["params"]["window"] == resolved
    assert description["caveats"] == []


_MALARIA_CONTROL = "CRSPurposeCode12262"


def test_a_cards_description_names_its_versions_measure_and_fixed_values_and_what_it_draws(
    frame_store, revision_store, release_registry
):
    """The card names its version's measure, here its one variable, and the version's fixed
    values, each with the fixture code index's definition, and the recipients it draws in the
    order it draws them. A variable's name need not state its flow type, so the flow type
    stays among the fixed values."""
    frame = malaria_frame()
    record = description_record(frame)
    assert record.variables is not None
    record = record.model_copy(
        update={
            "index_stamp": CodeIndexStamp(
                content_hash="index-hash", exported_at="2026-10-11T00:00:00Z", graph_endpoint="dev"
            ),
            "variables": record.variables.model_copy(
                update={
                    "fixed": [
                        FixedValue(property="financialFlowType", value="Disbursement"),
                        FixedValue(property="crsPurpose", value=_MALARIA_CONTROL),
                    ],
                    "dimensions": [
                        DimensionFacts(
                            property="recipient",
                            within=None,
                            values=[
                                DimensionValue(value=recipient, variables=1)
                                for recipient in _RECIPIENTS
                            ],
                            undeclared_variables=0,
                            partial=False,
                        )
                    ],
                }
            ),
        }
    )
    frame_store.put(resolved_frame=described_frame(frame, record))
    created = write(
        member_intent(
            frame,
            "table",
            select={
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": ["country/KEN", "country/ETH"],
            },
        ),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    about = _description(created.resolved_payload)["about"]
    malaria = get_index().code_by_dcid(_MALARIA_CONTROL)
    assert malaria is not None and malaria.definition
    disbursement = todays_vocabulary().definition("Disbursement")
    assert disbursement is not None

    assert about["measure"] == {
        "ref": "MalariaGrantDisbursements",
        "label": "MalariaGrantDisbursements",
        "definition": None,
    }
    assert about["fixed"] == [
        {
            "property": {"ref": "financialFlowType", "label": "flow type"},
            "value": {"ref": "Disbursement", "label": "disbursement", "definition": disbursement},
        },
        {
            "property": {"ref": "crsPurpose", "label": "sector"},
            "value": {
                "ref": _MALARIA_CONTROL,
                "label": malaria.label,
                "definition": malaria.definition,
            },
        },
    ]
    (recipients,) = about["drawn"]["dimensions"]
    assert recipients["values"] == [
        {"ref": "country/ETH", "label": "Ethiopia"},
        {"ref": "country/KEN", "label": "Kenya"},
    ]


_WDI_GDP = "worldBank/NY_GDP_MKTP_CD"
_GDP_DEFINITION = (
    "GDP at purchaser's prices is the sum of gross value added by all resident producers in the "
    "economy."
)


@pytest.mark.parametrize(
    ("descriptions", "definition"),
    [
        pytest.param(
            {_WDI_GDP: f"{_GDP_DEFINITION} (WorldBank Series Code: NY.GDP.MKTP.CD)"},
            _GDP_DEFINITION,
            id="frame-read-the-variables-description",
        ),
        pytest.param({}, None, id="control-no-description-read"),
    ],
)
def test_a_card_drawing_one_world_bank_variable_is_defined_by_the_frames_description_read(
    frame_store, revision_store, release_registry, descriptions, definition
):
    """The frame store reads a World Development Indicators variable's description into
    `ResolvedFrame.descriptions`, and a card that draws that variable alone takes it, without
    its series code, as its measure's definition."""
    frame = build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": f"dcid:{_WDI_GDP}",
                "recipient": "country/ETH",
                "time_period": period,
                "value": 1.0e9 + p,
                "unit": "CurrencyUSD",
                "measurementMethod": None,
                "provenance": _CRS,
            }
            for p, period in enumerate(_PERIODS)
        ],
        labels={"country/ETH": "Ethiopia", f"dcid:{_WDI_GDP}": "GDP (current US$)"},
    )
    record = description_record(frame)
    assert record.variables is not None
    record = record.model_copy(
        update={
            "variables": record.variables.model_copy(update={"variable": _WDI_GDP, "fixed": []})
        }
    )
    frame_store.put(
        resolved_frame=dataclasses.replace(
            described_frame(frame, record), descriptions=descriptions
        )
    )
    created = write(
        member_intent(
            frame, "line_chart", select={"stat_var": f"dcid:{_WDI_GDP}", "recipient": "country/ETH"}
        ),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    description = _description(created.resolved_payload)

    assert description["about"]["measure"] == {
        "ref": _WDI_GDP,
        "label": "GDP (current US$)",
        "definition": definition,
    }
    assert ("about.measure.definition" in description["gaps"]) is (definition is None)


def test_a_cards_words_from_its_frame_are_clipped_and_blank_ones_dropped(
    frame_store, revision_store, release_registry
):
    """A source the vocabulary does not name takes the frame's label and document facts, as
    the Datasets description door words them: a label past the served length is clipped, and
    a blank publisher is a gap."""
    other = "provenance/Other"
    bare = malaria_frame(provenance=other)
    frame = dataclasses.replace(
        described_frame(bare, description_record(bare, source=other)),
        labels={**bare.labels, other: "Long " * 200},
        source_documents={other: SourceDocumentFacts(publisher="  ", last_downloaded=" ")},
    )
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    description = _description(created.resolved_payload)

    (source,) = description["sources"]
    assert source["label"] == clipped("Long " * 200)
    assert source["publisher"] is None
    assert "sources.0.publisher" in description["gaps"]


def test_a_stat_cards_change_is_a_step_after_its_selection(
    frame_store, revision_store, release_registry
):
    created = _create(
        "stat_card",
        frame_store,
        revision_store,
        release_registry,
        change={"basis": ["2020", "2022"], "derivation": "percent_change"},
    )
    change = cast("dict[str, Any]", created.resolved_payload["component"])["change"]
    description = _description(created.resolved_payload)

    at, _ = _step(description, "select")
    following = description["steps"][at + 1]
    assert following["op"] == "change"
    assert following["params"]["derivation"] == change["derivation"]
    assert following["params"]["basis"] == change["basis"]
    assert following["text"].strip()


_UNDEFINED_AT = FrameRef(
    spec_id=malaria_ethiopia_frame_ref().spec_id,
    content_version="cv_0123456789abcdef0123456789abcdef",
)


def _without_ethiopia_2020(frame: ResolvedFrame) -> ResolvedFrame:
    """`frame` with no row for Ethiopia in 2020."""
    columns = cast("list[str]", frame.frame["columns"])
    kept = [
        {column: cell for column, cell in zip(columns, row, strict=True) if column != "status"}
        for row in cast("list[list[object]]", frame.frame["rows"])
        if row[columns.index("recipient")] != "country/ETH"
        or row[columns.index("time_period")] != "2020"
    ]
    return build_resolved_frame(
        frame_ref=frame.frame_ref, role_keys=("recipient",), rows=kept, labels=frame.labels
    )


_CHANGE_LEFT_OUT = {
    # Ethiopia holds no 2020 value.
    "basis_unobserved": (
        lambda: _without_ethiopia_2020(malaria_frame(frame_ref=_UNDEFINED_AT)),
        ["2020"],
        "The change is left out: 2020 has no value.",
    ),
    # Ethiopia's 2020 value is 0, a percent change's base.
    "change_undefined": (
        lambda: malaria_frame(frame_ref=_UNDEFINED_AT, moved_by=-100.0),
        ["2020", "2022"],
        "The change from 2020 to 2022 is left out: it cannot be computed from their values.",
    ),
}


@pytest.mark.parametrize("reason", list(_CHANGE_LEFT_OUT))
@pytest.mark.parametrize("path", ["write", "render"])
def test_a_stat_cards_left_out_change_is_a_caveat(
    frame_store, revision_store, release_registry, reason, path
):
    """A described stat card whose percent change from 2020 to 2022 cannot be computed, as
    written or as rendered on such data, draws its 2022 value with a `change_left_out` caveat
    naming the basis periods it concerns, and no change step. Its provenance keeps lineage
    alone, so the caveat is where a reader finds it."""
    build, periods, text = _CHANGE_LEFT_OUT[reason]
    defined = described_frame(malaria_frame())
    undefined = described_frame(build())
    frame_store.put(resolved_frame=defined)
    frame_store.put(resolved_frame=undefined)
    created = write(
        member_intent(
            undefined if path == "write" else defined,
            "stat_card",
            change={"basis": ["2020", "2022"], "derivation": "percent_change"},
        ),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    payload = (
        created.resolved_payload
        if path == "write"
        else render_component(
            component_id=created.component_id,
            revision=1,
            target_frame=undefined.frame_ref,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
            vocabulary_source=vocabulary_source(todays_vocabulary()),
            clock=_clock,
        ).resolved_payload
    )

    component = cast("dict[str, Any]", payload["component"])
    assert "change" not in component
    assert component["period"] == "2022"
    description = _description(payload)
    assert description["caveats"] == [
        {"kind": "change_left_out", "periods": periods, "reason": reason, "text": text}
    ]
    assert [step["op"] for step in description["steps"] if step["op"] == "change"] == []
    assert not _MOVED_PROVENANCE & set(cast("dict", payload["provenance"]))


def test_a_revise_removing_a_left_out_change_drops_its_caveat(
    frame_store, revision_store, release_registry
):
    """The card draws its 2022 value either way, so the caveat is all the revise changes, and
    it writes a revision."""
    frame = described_frame(_without_ethiopia_2020(malaria_frame()))
    frame_store.put(resolved_frame=frame)
    created = write(
        member_intent(frame, "stat_card", change={"basis": ["2020", "2022"]}),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    assert [caveat["kind"] for caveat in _description(created.resolved_payload)["caveats"]] == [
        "change_left_out"
    ]

    revised = write(
        {"change": None},
        vocabulary=todays_vocabulary(),
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == 2
    assert revised.resolved_payload["component"] == created.resolved_payload["component"]
    assert _description(revised.resolved_payload)["caveats"] == []


def test_a_source_card_takes_its_sources_document_as_its_description(
    frame_store, revision_store, release_registry
):
    """A card-revision description composed from the sources' documents: `sources` holds each
    source's document fields, `about` names the sources, `freshness` gives each source's latest
    download and next release, `steps` is empty and `cite` names the card and the sources."""
    created = _create("source_card", frame_store, revision_store, release_registry)
    description = _description(created.resolved_payload)
    component = cast("dict[str, Any]", created.resolved_payload["component"])

    assert description["describes"] == {
        "kind": "card_revision",
        "component_id": created.component_id,
        "revision": 1,
    }
    assert [source["ref"] for source in description["sources"]] == [_CRS]
    assert description["sources"][0]["label"] == _CRS_NAME
    assert description["sources"][0]["documentation"] == f"/api/graph/documentation/{_CRS}"
    assert _CRS_NAME in json.dumps(description["about"])
    freshness = json.dumps(description["freshness"])
    assert _DOWNLOADED in freshness
    assert _NEXT_RELEASE in freshness
    assert description["steps"] == []
    assert description["cite"]["component_id"] == created.component_id
    assert _CRS_NAME in description["cite"]["text"]
    assert set(component["source_refs"]) <= {source["ref"] for source in description["sources"]}


_HEADLINE = "provenance/ONEOECDHeadlineODA"
_IMPUTED = "provenance/ONEImputedMultilateralSectors"
_TABLE_NAMES = {
    DAC1: "OECD DAC1",
    DAC2A: "OECD DAC2A",
    _CRS: _CRS_NAME,
    _IMPUTED: "ONE Imputed Multilateral Sectors",
}
_TABLE_LICENCE = "OECD Terms and Conditions"
_SUMMED = "dcid:SummedAcrossComponents"


def _composite_frame(composite: str) -> ResolvedFrame:
    """A frame of `composite` as its version stores it: every row names the composite, each
    component serves one variable, and one variable no component serves sums them. The trace
    names each component's table and the citation lists the tables. The frame's labels give
    the composite its declared label, as the frame store does."""
    components = [
        {"role": one.role, "provenance": one.dataset, "stat_vars": [f"dcid:Served_{one.role}"]}
        for one in DECLARED_COMPOSITES[composite].components
    ]
    tables = list(dict.fromkeys(cast("str", one["provenance"]) for one in components))
    return build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": stat_var,
                "recipient": "country/ETH",
                "time_period": period,
                "value": 100.0,
                "unit": "CurrencyUSD",
                "measurementMethod": None,
                "provenance": composite,
            }
            for stat_var in sorted(
                [*(ref for one in components for ref in one["stat_vars"]), _SUMMED]
            )
            for period in _PERIODS
        ],
        labels={"country/ETH": "Ethiopia", composite: DECLARED_COMPOSITES[composite].label},
        manifest={
            "schema_version": 1,
            "trace": {
                "facets": [{"axis": "provenance", "ref": composite}],
                "components": components,
            },
            "citation": {
                "text": "as cited",
                "sources": [
                    {"ref": table, "label": _TABLE_NAMES[table], "license": _TABLE_LICENCE}
                    for table in tables
                ],
            },
        },
    )


def _composite_record(frame: ResolvedFrame, composite: str) -> DescriptionRecord:
    record = description_record(frame, source=composite, series=3)
    cited = cast("dict[str, Any]", frame.manifest["citation"])["sources"]
    evidence = [
        SourceEvidence(
            ref=one["ref"],
            name=one["label"],
            licence=one["license"],
            downloaded=None,
            pipeline_steps=None,
        )
        for one in cited
    ]
    return record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"sources": evidence})}
    )


@pytest.mark.parametrize(
    ("composite", "stat_var", "tables"),
    [
        pytest.param(_HEADLINE, "dcid:Served_headline_ge", [DAC1], id="dac1"),
        pytest.param(DAC2A_BILATERAL, "dcid:Served_bilateral", [DAC2A], id="dac2a"),
        pytest.param(CRS_INCLUSIVE, "dcid:Served_bilateral", [_CRS], id="crs-bilateral"),
        pytest.param(CRS_INCLUSIVE, "dcid:Served_imputed", [_IMPUTED], id="crs-imputed"),
        pytest.param(CRS_INCLUSIVE, _SUMMED, [_CRS, _IMPUTED], id="crs-summed"),
        pytest.param(CRS_INCLUSIVE, None, [_CRS, _IMPUTED], id="crs-source-card"),
        pytest.param(DAC2A_BILATERAL, None, [DAC2A], id="dac2a-source-card"),
    ],
)
@pytest.mark.parametrize("described", [True, False], ids=["described", "undescribed"])
def test_a_card_over_a_composite_cites_the_tables_its_version_cites(
    composite, stat_var, tables, described, frame_store, revision_store, release_registry
):
    """A composite's rows name the composite, which no citation lists. The card names the
    component table serving each variable it draws, every table for a variable no component
    serves, with the name and licence its version cites it under."""
    frame = _composite_frame(composite)
    if described:
        frame = described_frame(frame, _composite_record(frame, composite))
    frame_store.put(resolved_frame=frame)
    member = "source_card" if stat_var is None else "line_chart"
    selected = (
        {} if stat_var is None else {"select": {"stat_var": stat_var, "recipient": "country/ETH"}}
    )
    payload = write(
        member_intent(frame, member, **selected),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    ).resolved_payload

    names = [_TABLE_NAMES[table] for table in tables]
    if described:
        description = _description(payload)
        sources = description["sources"]
        cite = description["cite"]["text"]
        assert [one["label"] for one in sources] == names
        # The record counts a composite's series together, so a source card over one composed
        # of several tables cannot say how many each serves.
        drawn = 1 if stat_var is not None else 3 if len(tables) == 1 else None
        assert [one["series"] for one in sources] == [drawn] * len(tables)
        version_cites = cast("dict[str, Any]", frame.manifest["citation"])["sources"]
        expected = names if stat_var is None else [one["label"] for one in version_cites]
    else:
        provenance = cast("dict[str, Any]", payload["provenance"])
        sources = provenance["sources"]
        cite = provenance["citation"]
        assert [one["name"] for one in sources] == names
        expected = names
    assert [one["ref"] for one in sources] == tables
    assert {one["licence"] for one in sources} == {_TABLE_LICENCE}
    assert cite.startswith(f"{' and '.join(expected)} (2026), via")


@pytest.mark.parametrize("labelled", [True, False], ids=["labelled", "unlabelled"])
def test_a_table_selecting_a_composite_shows_a_name_in_its_source_cells(
    labelled, frame_store, revision_store, release_registry
):
    """A table's source cell takes the frame's label of the composite, else the names of the
    tables its version cites the row by."""
    frame = _composite_frame(DAC2A_BILATERAL)
    if not labelled:
        frame = dataclasses.replace(frame, labels={"country/ETH": "Ethiopia"})
    frame_store.put(resolved_frame=frame)
    selected = {
        "stat_var": "dcid:Served_bilateral",
        "recipient": "country/ETH",
        "provenance": DAC2A_BILATERAL,
    }
    payload = write(
        member_intent(frame, "table", select=selected),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    ).resolved_payload

    rows = cast("dict[str, Any]", payload["component"])["rows"]
    shown = DECLARED_COMPOSITES[DAC2A_BILATERAL].label if labelled else _TABLE_NAMES[DAC2A]
    assert {row["dimensions"]["provenance"] for row in rows} == {shown}


@pytest.mark.parametrize("member", ["line_chart", "source_card"])
def test_a_source_nothing_names_is_unnamed_and_a_gap(
    member, frame_store, revision_store, release_registry
):
    """A source neither the vocabulary nor the version names is worded as unnamed in the
    label, the title and the citation line, with its dcid in `ref` alone and a gap at the
    label."""
    unnamed = "provenance/NamedNowhere"
    frame = malaria_frame(provenance=unnamed)
    frame = described_frame(frame, description_record(frame, source=unnamed))
    frame_store.put(resolved_frame=frame)
    description = _description(
        write(
            member_intent(frame, member),
            vocabulary=todays_vocabulary(),
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        ).resolved_payload
    )

    (source,) = description["sources"]
    assert (source["ref"], source["label"]) == (unnamed, "Unnamed source")
    assert "sources.0.label" in description["gaps"]
    assert description["cite"]["text"].startswith("Unnamed source (2026)")
    assert unnamed not in description["title"]


def test_a_live_source_cards_freshness_comes_from_the_frame_stores_citation_read(
    revision_store, release_registry
):
    """Production words: the process-wide `LiveVocabularySource`, which holds no source
    documents, and a frame the `LiveFrameStore` loaded, whose citation read documents its
    source. The source card's freshness gives that source's latest download and next
    release."""
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from tests.apis.presentation.frames.test_frame_store import (
        build_store,
        documenting_graph,
        thin_spec_fixture,
    )

    snapshots, artifacts, frame_ref, _ = thin_spec_fixture()
    record = description_record(malaria_frame(frame_ref=frame_ref), source="src_oecd_dac")
    frame_store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=documenting_graph(),
        description_reader=_RecordReader(record),
    )

    created = write_component(
        intent=member_intent(malaria_frame(frame_ref=frame_ref), "source_card"),
        component_id=None,
        write_token=None,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=LiveVocabularySource(),
        clock=_clock,
    )

    freshness = json.dumps(_description(created.resolved_payload)["freshness"])
    assert _DOWNLOADED in freshness
    assert _NEXT_RELEASE in freshness


class _RecordReader:
    def __init__(self, record: DescriptionRecord) -> None:
        self.record = record

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        return self.record


def test_a_note_narration_carries_no_description(frame_store, revision_store, release_registry):
    created = write(
        {"type": "note_narration", "text": "Grants rose after 2020."},
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert "description" not in created.resolved_payload
    assert not _MOVED_PROVENANCE & set(cast("dict", created.resolved_payload["provenance"]))


@pytest.mark.parametrize(
    ("member", "fields", "names_sources"),
    [
        pytest.param("line_chart", {"title": "Malaria grants to Ethiopia"}, True, id="line-chart"),
        pytest.param("bar_chart", {"title": "Malaria grants to Ethiopia"}, True, id="bar-chart"),
        pytest.param("table", {"title": "Malaria grants to Ethiopia"}, True, id="table"),
        pytest.param("stat_card", {}, False, id="stat-card-names-no-source"),
        pytest.param("source_card", {}, True, id="source-card"),
    ],
)
def test_a_new_cards_provenance_is_lineage_only_and_its_source_refs_name_description_sources(
    frame_store, revision_store, release_registry, member, fields, names_sources
):
    """A described card holds lineage alone in `provenance`. A stat card's component names no
    source, as its schema has no `source_ref`; every other card names each source by a
    `description.sources[].ref`."""
    created = _create(member, frame_store, revision_store, release_registry, **fields)
    payload = created.resolved_payload

    assert not _MOVED_PROVENANCE & set(cast("dict", payload["provenance"]))
    named = {source["ref"] for source in _description(payload)["sources"]}
    refs = list(_source_refs(payload["component"]))
    assert bool(refs) is names_sources
    assert set(refs) <= named


def test_a_rolling_cards_left_out_series_are_a_caveat_on_its_selection(
    frame_store, revision_store, release_registry
):
    """A rolling line chart of Ethiopia and Kenya leaves Kenya out at 2022, its latest period.
    The description words that as a `coverage_gap` caveat on the card's `select` step naming
    Kenya. The frame's manifest warning is the version's, so the card does not copy it: the
    version's caveats reach the card through its record, which holds none here."""
    frame = malaria_frame()
    columns = cast("list[str]", frame.frame["columns"])
    kept = [
        {column: cell for column, cell in zip(columns, row, strict=True) if column != "status"}
        for row in cast("list[list[object]]", frame.frame["rows"])
        if row[columns.index("recipient")] != "country/KEN"
        or row[columns.index("time_period")] != "2022"
    ]
    bare = build_resolved_frame(
        frame_ref=frame.frame_ref,
        role_keys=("recipient",),
        rows=kept,
        labels=frame.labels,
        manifest={
            "schema_version": 1,
            "warnings": [
                {"code": "coverage_below_scope", "severity": "warn", "message": "Less asked."}
            ],
        },
    )
    frame_store.put(resolved_frame=described_frame(bare))

    created = write(
        member_intent(
            bare,
            "line_chart",
            select={
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": ["country/ETH", "country/KEN"],
            },
            window={
                "start": {"anchor": "latest", "offset": -2},
                "end": {"anchor": "latest", "offset": 0},
            },
        ),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    description = _description(created.resolved_payload)
    assert description["caveats"] == [
        {
            "kind": "coverage_gap",
            "entities": [{"ref": "country/KEN", "label": "Kenya"}],
            "periods": ["2022"],
            "step": _selection_step_id(description),
            "text": "Kenya left out of the selection in 2022.",
        }
    ]


def test_a_described_card_states_the_version_warnings_its_record_does_not(
    frame_store, revision_store, release_registry
):
    """A described card has no `provenance.warnings`. What the record states as a step or a
    caveat stays there, and a warning about the version's coverage is the version's alone."""
    frame = malaria_frame()
    stated = {
        "places_or_donors_overlap": "A figure here adds up World and Kenya.",
        "official_donors_read": "2 private donors are left out.",
    }
    warnings = [
        {"code": code, "severity": "warn", "message": message}
        for code, message in {
            "coverage_below_scope": "Less asked.",
            "reporters_summed": "Counted twice.",
            **stated,
        }.items()
    ]
    frame = dataclasses.replace(frame, manifest={**frame.manifest, "warnings": warnings})
    frame_store.put(resolved_frame=described_frame(frame))

    created = write(
        member_intent(frame, "line_chart", title="Malaria grants to Ethiopia"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    payload = created.resolved_payload
    assert "warnings" not in cast("dict", payload["provenance"])
    assert _description(payload)["caveats"] == [
        {"kind": code, "text": message} for code, message in stated.items()
    ]


def _selection_step_id(description: dict[str, Any]) -> str:
    (selection,) = [step["id"] for step in description["steps"] if step["op"] == "select"]
    return selection


_MALARIA = "dcid:MalariaGrantDisbursements"
_TB = "dcid:TuberculosisGrantDisbursements"


@pytest.mark.parametrize(
    ("unheld", "stat_vars", "units", "caveats", "texts"),
    [
        pytest.param(
            {(_TB, "country/KEN")},
            [_MALARIA, _TB],
            None,
            [(["TuberculosisGrantDisbursements"], ["country/KEN"])],
            ["Tuberculosis grants for Kenya left out of the selection in 2022."],
            id="one-variable-at-a-place",
        ),
        pytest.param(
            {(_MALARIA, "country/KEN"), (_TB, "country/KEN")},
            [_MALARIA, _TB],
            None,
            [],
            [],
            id="every-variable-at-a-place",
        ),
        pytest.param(
            set(),
            [_MALARIA, "dcid:PolioGrantDisbursements"],
            None,
            [(["PolioGrantDisbursements"], [])],
            ["Polio grants left out of the selection in 2022."],
            id="a-variable-the-frame-lacks",
        ),
        pytest.param(
            set(),
            _MALARIA,
            ["CurrencyUSD", "CurrencyEUR"],
            [(["CurrencyEUR"], [])],
            ["Euros left out of the selection in 2022."],
            id="a-unit-the-frame-lacks",
        ),
    ],
)
def test_a_rolling_cards_left_out_caveat_names_the_variables_left_out(
    frame_store, revision_store, release_registry, unheld, stat_vars, units, caveats, texts
):
    """A rolling line chart of variables at Kenya, over a frame that also holds Ethiopia,
    with no 2022 row for each variable and place in `unheld`. The caveat names the variables
    left out at Kenya. When every variable lacks 2022 the card's window ends at 2021, so it
    leaves nothing out. A selected variable the frame holds no row for is left out everywhere,
    so its caveat names no place, and a selected unit the frame holds no row in is named by
    its value."""
    frame = build_resolved_frame(
        frame_ref=malaria_ethiopia_frame_ref(),
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": stat_var,
                "recipient": recipient,
                "time_period": period,
                "value": 1.0,
                "unit": "CurrencyUSD",
                "measurementMethod": None,
                "provenance": _CRS,
            }
            for stat_var in (_MALARIA, _TB)
            for recipient in ("country/ETH", "country/KEN")
            for period in _PERIODS
            if period != "2022" or (stat_var, recipient) not in unheld
        ],
        labels={
            "country/ETH": "Ethiopia",
            "country/KEN": "Kenya",
            _TB: "Tuberculosis grants",
            "dcid:PolioGrantDisbursements": "Polio grants",
            "CurrencyEUR": "Euros",
        },
    )
    frame_store.put(resolved_frame=described_frame(frame))

    created = write(
        member_intent(
            frame,
            "line_chart",
            select={"stat_var": stat_vars, "recipient": "country/KEN"}
            | ({"unit": units} if units is not None else {}),
            window={
                "start": {"anchor": "latest", "offset": -2},
                "end": {"anchor": "latest", "offset": 0},
            },
        ),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    description = _description(created.resolved_payload)
    served = description["caveats"]
    assert [
        (
            [one["ref"] for one in caveat.get("series", [])],
            [one["ref"] for one in caveat.get("entities", [])],
        )
        for caveat in served
    ] == caveats
    selection = _selection_step_id(description)
    assert all(caveat["periods"] == ["2022"] and caveat["step"] == selection for caveat in served)
    assert [caveat["text"] for caveat in served] == texts


# -- a card over a computed version whose rows name no source --------------------------------


_GNI = FrameRef(spec_id="spec_" + "e" * 32, content_version="cv_" + "f" * 32)


def computed_frame() -> ResolvedFrame:
    """A quotient computed by an analysis: its rows name no source of their own."""
    return malaria_frame(frame_ref=_OPS_FRAME, provenance=None)


def _computed_record(frame: ResolvedFrame) -> DescriptionRecord:
    """The record Datasets writes when the `ops_` version is published with its steps: the two
    versions its `retrieve` steps name, and no source evidence of its own."""
    malaria = malaria_ethiopia_frame_ref()
    record = description_record(frame)
    assert record.computed is not None
    return record.model_copy(
        update={
            "computed": record.computed.model_copy(
                update={
                    "inputs": [
                        InputVersion(id=malaria.spec_id, content_version=malaria.content_version),
                        InputVersion(id=_GNI.spec_id, content_version=_GNI.content_version),
                    ]
                }
            ),
            "series": record.series.model_copy(
                update={"by_source_unit": [SourceUnitCount(source=None, unit=None, series=3)]}
            ),
            "evidence": record.evidence.model_copy(update={"sources": []}),
        }
    )


@pytest.mark.parametrize(
    "member",
    [
        pytest.param("line_chart", id="line-chart"),
        pytest.param("bar_chart", id="bar-chart"),
        pytest.param("table", id="table"),
    ],
)
def test_a_card_over_a_computed_version_names_its_inputs_as_sources(
    frame_store, revision_store, release_registry, member
):
    """A card drawn from an `ops_` version whose rows name no source lists the version's inputs
    as its sources, each with its content version and the link to its description, and each
    series names the first input. Its provenance holds lineage alone."""
    frame = computed_frame()
    frame_store.put(resolved_frame=described_frame(frame, _computed_record(frame)))
    created = write(
        member_intent(frame, member, title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    payload = created.resolved_payload
    malaria = malaria_ethiopia_frame_ref()

    sources = _description(payload)["sources"]
    assert [(one["ref"], one["content_version"]) for one in sources] == [
        (malaria.spec_id, malaria.content_version),
        (_GNI.spec_id, _GNI.content_version),
    ]
    assert sources[0]["description"] == (
        f"/api/datasets/{malaria.spec_id}/{malaria.content_version}/description"
    )
    assert set(_source_refs(payload["component"])) == {malaria.spec_id}
    assert not _MOVED_PROVENANCE & set(cast("dict", payload["provenance"]))
    assert not {"measure", "fixed"} & set(_description(payload)["about"])


def quotient_record(frame: ResolvedFrame) -> DescriptionRecord:
    """`_computed_record` with the steps its publish stored: the malaria grants retrieved, GNI
    retrieved, and the first divided by the second."""
    malaria = malaria_ethiopia_frame_ref()
    return _computed_record(frame).model_copy(
        update={
            "steps": [
                Step(
                    id="s1",
                    op="retrieve",
                    input=VersionRef(id=malaria.spec_id, content_version=malaria.content_version),
                    options={},
                ),
                Step(
                    id="s2",
                    op="retrieve",
                    input=VersionRef(id=_GNI.spec_id, content_version=_GNI.content_version),
                    options={},
                ),
                Step(id="s3", op="quotient", inputs={"numerator": "s1", "denominator": "s2"}),
            ]
        }
    )


@pytest.mark.parametrize("summed", [True, False], ids=["several-reporters", "one-reporter"])
def test_a_card_over_a_computed_version_states_its_reporters_summed_caveat(
    frame_store, revision_store, release_registry, summed
):
    """The quotient's division adds rows several reporting organisations filed, so its record
    holds a `reporters_summed` caveat on that step. The card states it, worded, on the payload
    the card read returns and on a live render, as a share draws it. A division adding one
    organisation's rows states no caveat."""
    frame = computed_frame()
    record = quotient_record(frame)
    assert record.steps is not None
    if summed:
        record = record.model_copy(
            update={
                "schema_version": 4,
                "steps": [
                    *record.steps[:2],
                    record.steps[2].model_copy(update={"reporters_summed": True}),
                ],
                "caveats": [CaveatFact(kind="reporters_summed", step="s3")],
            }
        )
    frame_store.put(resolved_frame=described_frame(frame, record))
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    read = get_component(
        component_id=created.component_id, revision=1, revision_store=revision_store
    )
    rendered = render_component(
        component_id=created.component_id,
        revision=1,
        target_frame=frame.frame_ref,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=vocabulary_source(todays_vocabulary()),
        clock=_clock,
    )

    for payload in (
        cast("Mapping[str, object]", read["resolved_payload"]),
        rendered.resolved_payload,
    ):
        description = _description(payload)
        (division,) = [step for step in description["steps"] if step["op"] == "quotient"]
        assert [
            caveat for caveat in description["caveats"] if caveat["kind"] == "reporters_summed"
        ] == (
            [{"kind": "reporters_summed", "step": division["id"], "text": REPORTERS_SUMMED_TEXT}]
            if summed
            else []
        )
        assert division.get("reporters_summed") == (True if summed else None)


def input_records() -> tuple[DescriptionRecord, DescriptionRecord]:
    """The records of the malaria and GNI versions the quotient was computed from."""
    gni = description_record(malaria_frame(frame_ref=_GNI))
    assert gni.variables is not None
    return description_record(malaria_frame()), gni.model_copy(
        update={"variables": gni.variables.model_copy(update={"variable": "GNI", "fixed": []})}
    )


@pytest.mark.parametrize(
    ("inputs_read", "title", "labels", "step_labels"),
    [
        pytest.param(
            True,
            "Malaria grant disbursements for disbursement per gross national income, 2020 to 2022",
            ["Malaria grant disbursements for disbursement", "Gross national income"],
            ["Malaria grant disbursements for disbursement", "Gross national income"],
            id="inputs-read",
        ),
        pytest.param(
            False,
            "Malaria grant disbursements, 2020 to 2022",
            [malaria_ethiopia_frame_ref().spec_id, _GNI.spec_id],
            [None, None],
            id="input-read-failed",
        ),
    ],
)
def test_a_card_over_a_computed_version_names_its_inputs_by_their_titles(
    frame_store, revision_store, release_registry, inputs_read, title, labels, step_labels
):
    """A card over an `ops_` version whose frame holds its inputs' records titles itself with
    the name its steps derive and its window, and labels its sources and retrieve steps by the
    inputs' titles, worded from the labels the frame store read for their title refs. Where
    the input read failed, its sources keep the ids, its retrieve steps name no input, and its
    title is the one composed at mint."""
    frame = computed_frame()
    frame_store.put(
        resolved_frame=dataclasses.replace(
            described_frame(frame, quotient_record(frame)),
            input_records=input_records() if inputs_read else (),
            labels={
                **frame.labels,
                "MalariaGrantDisbursements": "Malaria grant disbursements",
                "GNI": "Gross national income",
            },
        )
    )
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    description = _description(created.resolved_payload)

    assert description["title"] == title
    inputs = [source for source in description["sources"] if "content_version" in source]
    assert [source["label"] for source in inputs] == labels
    retrieved = [step for step in description["steps"] if step["op"] == "retrieve"]
    assert [step["input"].get("label") for step in retrieved] == step_labels


def test_a_card_names_and_lists_only_the_inputs_its_variable_was_computed_from(
    frame_store, revision_store, release_registry
):
    """A card drawing a variable the version computed from its second input alone lists that
    input as its source, and its series names it, so the minted card's source refs name a
    listed source."""
    frame = computed_frame()
    record = quotient_record(frame)
    retrieved = (record.steps or [])[:2]
    growth = Step(
        id="s3",
        op="growth",
        input="s2",
        policy="growth_endpoint_years",
        params={"start": "2020", "end": "2022"},
        stat_var="MalariaGrantDisbursements",
    )
    frame_store.put(
        resolved_frame=dataclasses.replace(
            described_frame(frame, record.model_copy(update={"steps": [*retrieved, growth]})),
            input_records=input_records(),
        )
    )
    created = write(
        member_intent(frame, "line_chart", title="Growth of gross national income"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    payload = created.resolved_payload

    inputs = [
        source["ref"] for source in _description(payload)["sources"] if "content_version" in source
    ]
    assert inputs == [_GNI.spec_id]
    assert set(_source_refs(payload["component"])) == {_GNI.spec_id}


@pytest.mark.parametrize("inputs_read", [True, False], ids=["inputs-read", "input-read-failed"])
def test_a_card_over_a_computed_version_credits_the_sources_its_inputs_records_hold(
    frame_store, revision_store, release_registry, inputs_read
):
    """A card over an `ops_` version whose frame holds its inputs' records lists the source
    both inputs credit once, counting the series the card draws, ahead of the inputs, and
    its citation line names it. Where the input read failed, it lists and cites the inputs."""
    frame = computed_frame()
    frame_store.put(
        resolved_frame=dataclasses.replace(
            described_frame(frame, quotient_record(frame)),
            input_records=input_records() if inputs_read else (),
        )
    )
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    description = _description(created.resolved_payload)
    malaria = malaria_ethiopia_frame_ref()

    credited = [source for source in description["sources"] if "content_version" not in source]
    inputs = [source["ref"] for source in description["sources"] if "content_version" in source]
    assert inputs == [malaria.spec_id, _GNI.spec_id]
    if inputs_read:
        (source,) = credited
        assert (source["ref"], source["label"]) == (_CRS, _CRS_NAME)
        assert source["series"] == 1, "the one series the card draws names no source"
        assert description["cite"]["text"].startswith(f"{_CRS_NAME} (")
    else:
        assert credited == []
        assert not description["cite"]["text"].startswith(f"{_CRS_NAME} (")


@pytest.mark.parametrize(
    ("member", "record"),
    [
        pytest.param("line_chart", False, id="line-chart-over-a-version-without-a-record"),
        pytest.param("source_card", True, id="source-card-listing-no-source"),
    ],
)
def test_a_card_over_a_computed_version_without_a_record_or_a_source_stays_legacy(
    frame_store, revision_store, release_registry, member, record
):
    """A card over an `ops_` version with no record, and a source card over one whose rows
    name no source, carry no description and keep the legacy provenance members."""
    frame = computed_frame()
    frame_store.put(
        resolved_frame=described_frame(frame, _computed_record(frame)) if record else frame
    )
    fields = {} if member == "source_card" else {"title": "Malaria grants per dollar of GNI"}
    created = write(
        member_intent(frame, member, **fields),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert "description" not in created.resolved_payload
    assert _MOVED_PROVENANCE.issubset(cast("dict", created.resolved_payload["provenance"]))


@pytest.mark.parametrize(
    ("described_at_create", "revision"),
    [
        pytest.param(False, 2, id="head-issued-before-the-versions-record"),
        pytest.param(True, 1, id="head-issued-with-a-description"),
    ],
)
def test_a_revise_with_a_heads_intent_over_a_computed_version(
    frame_store, revision_store, release_registry, described_at_create, revision
):
    """A line chart over an `ops_` version whose rows name no source, revised with the intent
    its head stores once the version has a record. A head issued with a description, which
    names the source by the input its description lists, keeps its bytes. A head issued before
    the record gains the description in a new revision."""
    frame = computed_frame()
    described = described_frame(frame, _computed_record(frame))
    frame_store.put(resolved_frame=described if described_at_create else frame)
    created = write(
        member_intent(frame, "line_chart", title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    assert ("description" in created.resolved_payload) is described_at_create
    frame_store.put(resolved_frame=described)

    revised = write(
        {"title": "Malaria grants per dollar of GNI"},
        vocabulary=todays_vocabulary(),
        component_id=created.component_id,
        write_token=created.write_token,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert revised.revision == revision
    assert "description" in revised.resolved_payload
    assert _stored(revision_store, created.component_id)[0] == _bytes(created.resolved_payload)


_WDI = "dc/base/WorldDevelopmentIndicators"
_ROOTS_CITATION = {
    "text": f"{_CRS_NAME}.\n\nWorld Development Indicators.",
    "sources": [
        {"ref": _CRS, "label": _CRS_NAME, "license": None, "url": ""},
        {"ref": _WDI, "label": "World Development Indicators", "license": None, "url": ""},
    ],
}
"""The citation the frame store gives a quotient of a CRS root over a WDI root
(`datasets_api.derived.recipe_citation`)."""


@pytest.mark.parametrize("member", ["line_chart", "table"])
def test_a_card_over_a_computed_version_published_without_steps_cites_its_roots(
    frame_store, revision_store, release_registry, member
):
    """A card over an `ops_` version whose rows name no source and whose record, written by a
    publish without steps, knows no input id, carries no description: its rows name the first
    source the roots cite, which the record does not list. Its provenance lists every source
    the roots cite, and each `source_ref` names one of them."""
    frame = dataclasses.replace(
        computed_frame(), manifest={"schema_version": 1, "citation": _ROOTS_CITATION}
    )
    record = _computed_record(frame)
    assert record.computed is not None
    unknown = [
        InputVersion(id=None, content_version=one.content_version) for one in record.computed.inputs
    ]
    frame_store.put(
        resolved_frame=described_frame(
            frame,
            record.model_copy(
                update={"computed": record.computed.model_copy(update={"inputs": unknown})}
            ),
        )
    )
    created = write(
        member_intent(frame, member, title="Malaria grants per dollar of GNI"),
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    payload = created.resolved_payload

    assert "description" not in payload
    sources = cast("list[dict[str, Any]]", cast("dict", payload["provenance"])["sources"])
    assert [(one["name"], one["ref"]) for one in sources] == [
        (_CRS_NAME, _CRS),
        ("World Development Indicators", _WDI),
    ]
    assert set(_source_refs(payload["component"])) == {sources[0]["id"]}


def test_a_card_whose_series_name_the_cited_source_and_none_carries_no_description(
    frame_store, revision_store, release_registry
):
    """A line chart over an `ops_` version where Ethiopia's rows name the CRS and the other
    rows name no source, both named by the CRS's provenance id, carries no description, since
    the description would name Ethiopia's series by the version's first input."""
    frame = build_resolved_frame(
        frame_ref=_OPS_FRAME,
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": recipient,
                "time_period": period,
                "value": 100.0,
                "unit": "CurrencyUSD",
                "measurementMethod": None,
                "provenance": _CRS if recipient == "country/ETH" else None,
            }
            for recipient in _RECIPIENTS
            for period in _PERIODS
        ],
        manifest={"schema_version": 1, "citation": _ROOTS_CITATION},
    )
    frame_store.put(resolved_frame=described_frame(frame, _computed_record(frame)))
    intent = member_intent(frame, "line_chart", title="Malaria grants per dollar of GNI")
    intent["select"] = {"stat_var": "dcid:MalariaGrantDisbursements"}
    created = write(
        intent,
        vocabulary=todays_vocabulary(),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert "description" not in created.resolved_payload


def _partial_from(mark: str) -> list[dict[str, object]]:
    return [
        {
            "provenance": _CRS,
            "stat_vars": ["dcid:MalariaGrantDisbursements"],
            "source": _CRS,
            "status": "partial",
            "partial_period": mark,
        }
    ]


@pytest.mark.parametrize(
    ("marked", "window", "stated"),
    [
        pytest.param(
            _partial_from("2022"),
            {"start": "2020", "end": "2022"},
            [{"source": _CRS, "period": "2022"}],
            id="a-card-drawing-the-partial-2022",
        ),
        pytest.param(
            _partial_from("2022"), {"start": "2020", "end": "2021"}, [], id="a-card-over-2020-2021"
        ),
        pytest.param(None, {"start": "2020", "end": "2022"}, None, id="a-version-with-no-record"),
    ],
)
def test_a_cards_description_states_the_partial_periods_it_draws(
    monkeypatch: pytest.MonkeyPatch,
    release,
    marked: list[dict[str, object]] | None,
    window: dict[str, str],
    stated: list[dict[str, str]] | None,
) -> None:
    """The envelope's provenance drops its `freshness` beside a description, so the card
    description states each source of its version's record that a row the card draws reaches
    (`provenance.drawn_partial_entries`), whatever its version's record marks beyond it. The
    pinned description schema gains `freshness.partial_periods` with the kit, and the
    description states it only then, so this composes without the envelope's validation."""
    monkeypatch.setattr(description_blocks, "STATES_PARTIAL_PERIODS", True)
    manifest: dict[str, object] = {"schema_version": 1}
    if marked is not None:
        manifest["incomplete_after"] = marked
    frame = described_frame(dataclasses.replace(malaria_frame(), manifest=manifest))
    selectors = [
        {
            "bindings": [
                {"dimension": "stat_var", "values": ["dcid:MalariaGrantDisbursements"]},
                {"dimension": "recipient", "values": ["country/ETH"]},
            ]
        }
    ]
    series = resolve_selectors(resolved_frame=frame, selectors=selectors, window=window)
    bound = bind_all(resolved_frame=frame, series=series, window=window)
    intent = member_intent(frame, "line_chart", window=window)
    minted = mint_component(
        member="line_chart",
        merged_intent=intent,
        resolved_frame=frame,
        series=series,
        bound_series=bound,
        release=release,
        clock=_clock,
    )

    described = with_card_description(
        minted=minted,
        member="line_chart",
        merged_intent=intent,
        resolved_frame=frame,
        series=series,
        bound_series=bound,
        described=DescribedRevision(
            vocabulary_source=vocabulary_source(todays_vocabulary()),
            component_id="cmp_" + "a" * 20,
            revision=1,
        ),
    )

    assert described.description is not None
    partial_periods = described.description["freshness"]["partial_periods"]
    if stated is None:
        assert partial_periods is None
    else:
        assert [
            {"source": entry["source"]["ref"], "period": entry["period"]}
            for entry in partial_periods
        ] == stated
    assert "freshness" not in described.provenance


def test_a_name_of_today_goes_before_the_one_a_build_stored(release) -> None:
    """A stored name is for what has none today. The sentences of the steps read it, and each
    reference that has it is marked `at_mint`. A currency has its noun today, and a dataset is called what its steps call it."""
    malaria, code, dataset = "MalariaGrantDisbursements", "country/OLD", "spec_" + "a" * 32
    frame = described_frame(malaria_frame())
    labels = {
        ref: name
        for ref, name in frame.labels.items()
        if not ref.endswith((malaria, "CurrencyUSD"))
    }
    kept = {"column": "recipient", "values": [code]}
    read = VersionRef(id=dataset, content_version="cv_" + "a" * 32, label="Grants")
    steps = [
        Step(id="s1", op="retrieve", input=read),
        Step(id="s2", op="filter", input="s1", params={"predicates": [kept]}),
    ]
    record = frame.description_record
    assert record is not None
    frame = dataclasses.replace(
        frame,
        labels=labels | {dataset: "Grants", malaria: malaria},
        description_record=record.model_copy(update={"steps": steps}),
    )
    window = {"start": "2020", "end": "2022"}
    bindings = [
        {"dimension": "stat_var", "values": [f"dcid:{malaria}"]},
        {"dimension": "recipient", "values": ["country/ETH"]},
    ]
    series = resolve_selectors(
        resolved_frame=frame, selectors=[{"bindings": bindings}], window=window
    )
    bound = bind_all(resolved_frame=frame, series=series, window=window)
    intent = member_intent(frame, "line_chart", window=window)

    described = with_card_description(
        minted=mint_component(
            member="line_chart",
            merged_intent=intent,
            resolved_frame=frame,
            series=series,
            bound_series=bound,
            release=release,
            clock=_clock,
        ),
        member="line_chart",
        merged_intent=intent,
        resolved_frame=frame,
        series=series,
        bound_series=bound,
        described=DescribedRevision(
            vocabulary_source=vocabulary_source(todays_vocabulary()),
            component_id="cmp_" + "a" * 20,
            revision=1,
            card=CardFacts(severity=lambda _kind: "warn"),
            names={dataset: "Grants (2)"},
            stored_names={
                "country/ETH": "Abyssinia",
                malaria: "Old grants",
                code: "Old land",
                "CurrencyUSD": "US dollars",
            },
        ),
    ).description

    assert described is not None
    said = json.dumps(described)
    assert "Abyssinia" not in said and "Ethiopia" in said
    assert [step["text"] for step in described["steps"] if step["id"] == "s2"] == [
        "Kept the values of grants (2) for Old land."
    ]
    marked = []

    def walk(value):
        for each in value.values() if isinstance(value, dict) else value:
            if isinstance(each, (dict, list)):
                walk(each)
        if isinstance(value, dict) and value.get("at_mint"):
            marked.append(value["label"])

    walk(described)
    assert set(marked) == {"Old grants"}


@pytest.mark.parametrize(
    ("told", "amount"),
    [
        (None, "US$120"),
        (lambda _unit, _variable: None, "US$120"),
        (
            lambda _unit, _variable: {"currency": "USD", "prices": "constant", "base_year": 2015},
            "US$120 (constant 2015 prices)",
        ),
        (
            lambda _unit, _variable: "Current PPP international dollars",
            "120 current PPP international dollars",
        ),
        (lambda _unit, _variable: "Constant prices", "120"),
    ],
    ids=["no-prices-told", "as-stored", "constant", "purchasing-power", "no-currency"],
)
def test_a_lead_is_in_the_unit_that_the_drawing_states(
    frame_store, revision_store, release_registry, told, amount
) -> None:
    frame = dataclasses.replace(described_frame(malaria_frame()), priced_unit=told)
    frame_store.put(resolved_frame=frame)
    select = {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/ETH"}

    created = write(
        member_intent(frame, "line_chart", select=select),
        vocabulary=todays_vocabulary(measure="Malaria grant disbursements"),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    described = _description(created.resolved_payload)
    said = f"Malaria grant disbursements for Ethiopia stood at {amount} in 2022."
    assert (described["lead"], described["about"]["unit"]["ref"]) == (said, "CurrencyUSD")


_WEO = "provenance/IMFWorldEconomicOutlook"


def _projected_frame() -> ResolvedFrame:
    """`_frame` for Ethiopia under IMF WEO, whose 2022 is a projection (`Estimated`) that
    continues the reported series (`trace.continuations`)."""
    frame = malaria_frame(recipients=("country/ETH",), provenance=_WEO)
    columns = cast("list[str]", frame.frame["columns"])
    rows = [
        dict(zip(columns, row, strict=True))
        for row in cast("list[list[object]]", frame.frame["rows"])
    ]
    for row in rows:
        row.pop("status", None)
        if row["time_period"] == "2022":
            row["measurementMethod"] = "Estimated"
    continued = build_resolved_frame(
        frame_ref=frame.frame_ref,
        role_keys=("recipient",),
        rows=rows,
        labels=frame.labels,
        manifest={
            "schema_version": 1,
            "trace": {
                "continuations": [
                    {"axis": "measurementMethod", "method": "Estimated", "periods": ["2022"]}
                ]
            },
        },
    )
    return described_frame(continued, description_record(continued, source=_WEO, series=1))


@pytest.mark.parametrize(
    ("recipients", "projected", "lead"),
    [
        pytest.param(
            "country/ETH",
            False,
            "Malaria grant disbursements for Ethiopia stood at US$120 in 2022.",
            id="one-series",
        ),
        pytest.param(
            ["country/ETH", "country/KEN"],
            False,
            "In 2022, Kenya had the highest malaria grant disbursements, at US$320, and Ethiopia"
            " the lowest, at US$120.",
            id="several-series",
        ),
        pytest.param(
            "country/ETH",
            True,
            "Malaria grant disbursements for Ethiopia stood at US$110 in 2021.",
            id="a-projected-last-year-never-leads",
        ),
        pytest.param("country/ETH", False, None, id="a-measure-no-label-names"),
    ],
)
def test_a_minted_card_leads_with_its_latest_reported_figure(
    frame_store, revision_store, release_registry, recipients, projected, lead
):
    """The lead names the frame's latest reported values through the mint, and is `null`
    while the measure is known by its dcid alone."""
    frame = _projected_frame() if projected else described_frame(malaria_frame())
    frame_store.put(resolved_frame=frame)

    created = write(
        member_intent(
            frame,
            "line_chart",
            select={"stat_var": "dcid:MalariaGrantDisbursements", "recipient": recipients},
        ),
        vocabulary=todays_vocabulary(measure="Malaria grant disbursements" if lead else None),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    assert _description(created.resolved_payload)["lead"] == lead


def _kenya_ends_in_2021() -> ResolvedFrame:
    """`_frame` for Ethiopia and Kenya, with no Kenya row in 2022, so 2021 is the last period
    both hold a value in while Ethiopia also holds 2022."""
    frame = malaria_frame(recipients=("country/ETH", "country/KEN"))
    columns = cast("list[str]", frame.frame["columns"])
    rows = [
        dict(zip(columns, row, strict=True))
        for row in cast("list[list[object]]", frame.frame["rows"])
    ]
    return described_frame(
        build_resolved_frame(
            frame_ref=frame.frame_ref,
            role_keys=("recipient",),
            rows=[
                {column: cell for column, cell in row.items() if column != "status"}
                for row in rows
                if (row["recipient"], row["time_period"]) != ("country/KEN", "2022")
            ],
            labels=frame.labels,
        )
    )


def _shown_values(payload: Mapping[str, object]) -> list[tuple[str, float]]:
    """The `(period, value)` of each figure a stat card or bar chart shows."""
    component = cast("dict[str, Any]", payload["component"])
    if component["type"] == "stat_card":
        return [(component["period"], component["value"])]
    return [
        (point["period"], point["value"])
        for series in component["series"]
        for point in series["points"]
        if "value" in point
    ]


@pytest.mark.parametrize(
    ("fields", "shown", "lead", "exported", "projected"),
    [
        pytest.param(
            {
                "type": "stat_card",
                "change": {"basis": ["2020", "2021"], "derivation": "percent_change"},
            },
            [("2021", 110.0)],
            "Malaria grant disbursements for Ethiopia stood at US$110 in 2021.",
            [("country/ETH", "2021", "110.0"), ("country/ETH", "2020", "100.0")],
            False,
            id="a-key-number-pinned-to-2021",
        ),
        pytest.param(
            {
                "type": "bar_chart",
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": ["country/ETH", "country/KEN"],
                },
            },
            [("2021", 110.0), ("2021", 210.0)],
            "In 2021, Kenya had the highest malaria grant disbursements, at US$210, and Ethiopia"
            " the lowest, at US$110.",
            [("country/ETH", "2021", "110.0"), ("country/KEN", "2021", "210.0")],
            False,
            id="a-comparison-at-the-common-2021",
        ),
        pytest.param(
            {
                "type": "line_chart",
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": ["country/ETH", "country/KEN"],
                },
                "window": {"start": "2022", "end": "2022"},
            },
            [("2022", 120.0)],
            "Malaria grant disbursements for Ethiopia stood at US$120 in 2022; 1 of 2 series"
            " reports 2022.",
            [("country/ETH", "2022", "120.0")],
            False,
            id="a-series-missing-at-the-drawn-period",
        ),
        pytest.param(
            {
                "type": "stat_card",
                "change": {"basis": ["2021", "2022"], "derivation": "percent_change"},
            },
            [("2022", 120.0)],
            None,
            [("country/ETH", "2022", "120.0"), ("country/ETH", "2021", "110.0")],
            True,
            id="a-projected-headline-never-leads-with-a-basis-period",
        ),
    ],
)
def test_a_cards_headline_lead_and_export_state_the_same_figures(
    frame_store, revision_store, release_registry, fields, shown, lead, exported, projected
):
    """The lead is chosen from the points the card draws, which its export holds, so a card
    that draws 2021 while Ethiopia reports 2022 leads with 2021, and a series the card shows
    without a value at the period it draws, Kenya in a 2022 window, counts among the series
    that could report."""
    frame = _projected_frame() if projected else _kenya_ends_in_2021()
    frame_store.put(resolved_frame=frame)

    created = write(
        member_intent(frame, fields["type"]) | fields,
        vocabulary=todays_vocabulary(measure="Malaria grant disbursements"),
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    rows = csv.DictReader(
        io.StringIO(
            export_component_data(
                component_id=created.component_id,
                revision=created.revision,
                format="csv",
                bundle=False,
                revision_store=revision_store,
                frame_store=frame_store,
                site_url="https://site.example",
            ).data.decode("utf-8")
        )
    )

    assert _shown_values(created.resolved_payload) == shown
    assert _description(created.resolved_payload)["lead"] == lead
    assert [(row["recipient"], row["time_period"], row["value"]) for row in rows] == exported


# -- the variables a sum step names, labelled by the frame store's read -----------------------


_SUMMED_AID = tuple(f"dc/summed/aid{n:02d}" for n in range(64))
_SUMMED_GRANTS = tuple(f"dc/summed/grants{n:02d}" for n in range(64))
_KEPT_READ = datetime.date(2026, 9, 28)


def _graph_named(refs: Sequence[str]) -> dict[str, str]:
    return {ref: f"Member {ref.rsplit('/', 1)[-1]}" for ref in refs}


def _kept(record: DescriptionRecord, refs: Sequence[str]) -> DescriptionRecord:
    """`record` with the labels its mint read for `refs`, kept as evidence."""
    kept = [
        LabelEvidence(ref=ref, label=f"Kept {ref.rsplit('/', 1)[1]}", read=_KEPT_READ)
        for ref in refs
    ]
    return record.model_copy(
        update={"evidence": record.evidence.model_copy(update={"labels": kept})}
    )


def _summed_root_record(frame_ref: FrameRef) -> DescriptionRecord:
    """A dataset version's record whose one step sums the 64 aid members, as a
    multi-contributor collapse writes it (`collapse_steps`)."""
    record = description_record(malaria_frame(frame_ref=frame_ref), source="src_oecd_dac")
    steps = collapse_steps([], trace={}, variables=_SUMMED_AID)
    return record.model_copy(update={"steps": steps})


def _joined_record(frame_ref: FrameRef) -> DescriptionRecord:
    """A computed version's record joining two summed versions: each side's sum and its
    retrieve, then the join, as its publish posts them, so the sums are steps `s1` and `s3`."""
    malaria = malaria_ethiopia_frame_ref()
    record = _computed_record(malaria_frame(frame_ref=frame_ref))
    aid = VersionRef(id=malaria.spec_id, content_version=malaria.content_version, label="Aid")
    grants = VersionRef(id=_GNI.spec_id, content_version=_GNI.content_version, label="Grants")
    steps = collapse_steps([], trace={}, variables=_SUMMED_AID)
    steps = collapse_steps(
        [*steps, Step(id="s2", op="retrieve", input=aid)], trace={}, variables=_SUMMED_GRANTS
    )
    steps += [
        Step(id="s4", op="retrieve", input=grants),
        Step(id="s5", op="join", inputs={"left": "s2", "right": "s4"}),
    ]
    return record.model_copy(update={"steps": steps})


def _chosen_and_summed_record(frame_ref: FrameRef) -> DescriptionRecord:
    """`_summed_root_record` whose version first chose its source over two others."""
    record = _summed_root_record(frame_ref)
    chose = Step(
        id="s1",
        op="choose_source",
        policy="facet_default_by_coverage",
        choice=Choice(
            chosen=StepRef(ref="dc/base/ChosenImport"),
            others=[StepRef(ref="dc/base/OtherImport"), StepRef(ref="dc/base/ThirdImport")],
            ranking=list(CHOICE_RANKING),
        ),
    )
    return record.model_copy(
        update={"steps": collapse_steps([chose], trace={}, variables=_SUMMED_AID)}
    )


_OPEN_VALUES = ("dc/open/value0", "dc/open/value1")
"""Values of an open dimension the rows of `thin_spec_fixture` do not hold."""


def _with_open_values(record: DescriptionRecord) -> DescriptionRecord:
    """`record` with a dimension left open over `_OPEN_VALUES`, when it holds variables."""
    if record.variables is None:
        return record
    dimension = DimensionFacts(
        property="recipient",
        within=None,
        values=[DimensionValue(value=value, variables=1) for value in _OPEN_VALUES],
        undeclared_variables=0,
        partial=False,
    )
    return record.model_copy(
        update={"variables": record.variables.model_copy(update={"dimensions": [dimension]})}
    )


class _RecordingEnrichment:
    """An enrichment lookup that records the refs the description door reads and answers
    none."""

    def __init__(self) -> None:
        self.refs: list[str] = []

    def lookup(self, refs: Sequence[str], *, deadline: float | None = None) -> dict[str, dict]:
        self.refs.extend(refs)
        return {}


def _door_reads(
    record: DescriptionRecord, inputs: Sequence[DescriptionRecord], graph: Any
) -> set[str]:
    """The refs the Datasets description door's label read asks the graph for, for `record`
    computed from `inputs`."""
    from dfo_apis.datasets.doors.stored import description as door

    enrichment = _RecordingEnrichment()
    door.todays_vocabulary(
        record,
        inputs=inputs,
        graph=graph,
        enrichment=cast("Any", enrichment),
        index=get_index(),
    )
    return set(enrichment.refs)


def _summed_refs(description: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each variable a served sum step names, by ref."""
    return {
        served["ref"]: served
        for step in description["steps"]
        if step["op"] == "sum_variables"
        for served in step["summed"]["variables"]
    }


@pytest.mark.parametrize(
    ("fixture", "record_of", "summed"),
    [
        pytest.param(
            "thin_spec_fixture", _summed_root_record, _SUMMED_AID, id="single-summed-root"
        ),
        pytest.param(
            "thin_spec_fixture",
            _chosen_and_summed_record,
            _SUMMED_AID,
            id="chosen-source-summed-root",
        ),
        pytest.param(
            "ops_happy_path_fixture",
            _joined_record,
            (*_SUMMED_AID, *_SUMMED_GRANTS),
            id="join-of-two-summed-roots",
        ),
    ],
)
def test_a_card_over_summed_variables_labels_each_from_the_frame_store_s_read(
    revision_store, release_registry, fixture, record_of, summed
):
    """A card drawn from a version whose steps sum 64 variables, or join two such sums, draws
    with each summed variable named by today's label from the `LiveFrameStore`'s label reads.
    Those reads ask the graph for every ref the Datasets description door's label read asks
    for, less the values of the version's open dimensions, which a card labels only where
    its rows draw them, so the card names no `label` as a gap."""
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from tests.apis.presentation.frames import test_frame_store

    snapshots, artifacts, frame_ref, _ = getattr(test_frame_store, fixture)()
    record = _with_open_values(record_of(frame_ref))
    reader = test_frame_store.RecordReader(record)
    for one in record.computed.inputs if record.computed is not None else ():
        assert one.id is not None
        held = FrameRef(spec_id=one.id, content_version=one.content_version)
        reader.inputs[(one.id, one.content_version)] = description_record(
            malaria_frame(frame_ref=held)
        )
    graph = test_frame_store.documenting_graph()
    from dfo_apis.datasets.versions.manifests.description_steps import graph_named_refs

    inputs = list(reader.inputs.values())
    index = get_index()
    indexed = build_vocabulary(
        index=index,
        measure_index=get_measure_index(),
        labels={},
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    shared_reads = graph_named_refs(record, inputs=inputs, index=index, indexed=indexed)
    assert shared_reads == _door_reads(record, inputs, graph)
    assert set(summed) <= shared_reads
    graph._labels.update(_graph_named(sorted(shared_reads)))
    graph.node_arcs_many_requests.clear()
    frame_store = test_frame_store.build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, description_reader=reader
    )

    created = write_component(
        intent=member_intent(
            malaria_frame(frame_ref=frame_ref), "line_chart", title="Summed members"
        ),
        component_id=None,
        write_token=None,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=LiveVocabularySource(),
        clock=_clock,
    )
    description = _description(created.resolved_payload)

    store_reads = {
        dcid
        for dcids, properties, _ in graph.node_arcs_many_requests
        if properties == ("name",)
        for dcid in dcids
    }
    assert store_reads & shared_reads == shared_reads - set(_OPEN_VALUES)
    served = _summed_refs(description)
    assert {ref: one["label"] for ref, one in served.items()} == _graph_named(summed)
    assert not any("at_mint" in one for one in served.values())
    assert not [gap for gap in description["gaps"] if gap.endswith(".label")]


def test_a_card_over_summed_variables_words_them_at_mint_when_the_label_read_fails(
    revision_store, release_registry
):
    """When the frame store's description label read fails, a card over a summed version names
    each summed variable by the label its record kept at mint, marked `at_mint`, in the served
    reference and in the step's sentence, with no gap."""
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from tests.apis.presentation.frames import test_frame_store

    snapshots, artifacts, frame_ref, _ = test_frame_store.thin_spec_fixture()
    graph = test_frame_store.documenting_graph()
    graph.raise_for = frozenset({_SUMMED_AID[0]})
    frame_store = test_frame_store.build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=test_frame_store.RecordReader(
            _kept(_summed_root_record(frame_ref), _SUMMED_AID)
        ),
    )

    created = write_component(
        intent=member_intent(
            malaria_frame(frame_ref=frame_ref), "line_chart", title="Summed members"
        ),
        component_id=None,
        write_token=None,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        vocabulary_source=LiveVocabularySource(),
        clock=_clock,
    )
    description = _description(created.resolved_payload)

    served = _summed_refs(description)
    assert {ref: (one["label"], one.get("at_mint")) for ref, one in served.items()} == {
        ref: (f"Kept {ref.rsplit('/', 1)[1]}", True) for ref in _SUMMED_AID
    }
    (step,) = [step for step in description["steps"] if step["op"] == "sum_variables"]
    assert "Kept aid00, Kept aid01, Kept aid02" in step["text"]
    assert not [
        gap for gap in description["gaps"] if gap.startswith("steps.") and gap.endswith(".label")
    ]


def test_a_card_whose_summed_variables_no_label_names_past_the_gaps_cap_is_refused(
    revision_store, release_registry, caplog
):
    """A card over a join of two summed versions whose 128 variables neither the graph nor the
    record's evidence labels holds more gaps than the kit allows: the mint refuses it as
    `schema_invalid` at the description's `gaps` and the composer logs the count."""
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from tests.apis.presentation.frames import test_frame_store

    snapshots, artifacts, frame_ref, _ = test_frame_store.ops_happy_path_fixture()
    frame_store = test_frame_store.build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=test_frame_store.documenting_graph(),
        description_reader=test_frame_store.RecordReader(_joined_record(frame_ref)),
    )

    with (
        caplog.at_level("WARNING", logger="dfo_data_tools.description.text.compose"),
        pytest.raises(SchemaInvalid) as refused,
    ):
        write_component(
            intent=member_intent(
                malaria_frame(frame_ref=frame_ref), "line_chart", title="Summed members"
            ),
            component_id=None,
            write_token=None,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
            vocabulary_source=LiveVocabularySource(),
            clock=_clock,
        )

    assert refused.value.pointer == "/description/gaps"
    (logged,) = [
        record
        for record in caplog.records
        if record.name == "dfo_data_tools.description.text.compose"
    ]
    assert logged.levelname == "WARNING"
    assert logged.__dict__["description_gaps"] > logged.__dict__["gaps_cap"]
    assert logged.__dict__["description_label_gaps"] >= len(_SUMMED_AID) + len(_SUMMED_GRANTS)


def test_a_card_over_summed_variables_the_graph_holds_no_name_for_probes_at_most_the_budget(
    revision_store, release_registry, monkeypatch, caplog
):
    """When the graph answers every summed variable empty, the frame store's description label
    read reads at most the probe budget its free probe slots allow of them again alone, logs the
    read's probes at INFO, and the card
    still draws, naming each summed variable by the label its record kept at mint."""
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from tests.apis.presentation.frames import test_frame_store
    from tests.data_tools.datacommons.graph.lone_name_mixer import lone_name_client, wire_nodes

    budget = 8
    monkeypatch.setattr(
        frames_labels,
        "DESCRIPTION_PROBES",
        frames_labels.ProbeSlots(budget * frames_labels.GRAPH_BACKENDS),
    )
    summed = (*_SUMMED_AID, *_SUMMED_GRANTS)
    snapshots, artifacts, frame_ref, _ = test_frame_store.ops_happy_path_fixture()
    requests: list[dict] = []
    graph = lone_name_client(
        {"country/ETH": "Ethiopia", "MalariaGrantDisbursements": "Malaria grants"}, requests
    )
    frame_store = test_frame_store.build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=test_frame_store.RecordReader(_kept(_joined_record(frame_ref), summed)),
    )

    with caplog.at_level("INFO", logger="dfo_apis.presentation.frames"):
        created = write_component(
            intent=member_intent(
                malaria_frame(frame_ref=frame_ref), "line_chart", title="Summed members"
            ),
            component_id=None,
            write_token=None,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
            vocabulary_source=LiveVocabularySource(),
            clock=_clock,
        )
    description = _description(created.resolved_payload)

    probed = [
        nodes
        for payload in requests
        if len(nodes := wire_nodes(payload)) == 1 and nodes[0] in summed
    ]
    assert len(probed) == budget
    (read,) = [record for record in caplog.records if "label_probes" in record.__dict__]
    assert read.__dict__["label_probes"] == budget
    served = _summed_refs(description)
    assert {ref: (one["label"], one.get("at_mint")) for ref, one in served.items()} == {
        ref: (f"Kept {ref.rsplit('/', 1)[1]}", True) for ref in summed
    }
    assert not [
        gap for gap in description["gaps"] if gap.startswith("steps.") and gap.endswith(".label")
    ]
