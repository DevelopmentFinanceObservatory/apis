"""Pins the walk stage (`dfo_data_tools.indexes.origin_catalogue.build.walk_table`) with a fake mixer."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import pytest

from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.origin_catalogue.build.job import (
    FittedBuild,
    fit_walk_to_budget,
)
from dfo_data_tools.indexes.origin_catalogue.build.job_identity import (
    CatalogueBuildError,
)
from dfo_data_tools.indexes.origin_catalogue.build.walk_table import (
    SELECTED_UNLISTED,
    read_walk_table,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import (
    arc_resident_bytes,
    encode_build,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    EncodedBuild,
    budget_bytes,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    EMPTY_WALK_PAGES,
    ArcTables,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import FAMILIES_FILE, WalkRequest
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import wire_arcs
from dfo_data_tools.indexes.statvar_members.member_groups import CANDIDATE_CAP, _reverse_query
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.origin_catalogue.support import (
    BUILT_AT,
    CENSUS_POVERTY,
    build_arc_tables,
    sample_arc_tables,
    sample_tables,
)
from tests.data_tools.indexes.origin_catalogue.un_fake import FakeUn, target

PERSON_LISTED = "Count_Person_Listed"
HOUSEHOLD_LISTED = "Count_Household_Listed"
WALK_DENOMINATOR = "Count_Person_Walk_Denominator"
TWO_RACES = "Count_Person_TwoRaces"


def _variable(population: str, **extra: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "typeOf": [target("StatisticalVariable", "StatisticalVariable", "Class")],
        "populationType": [target(population, population, "Class")],
        "measuredProperty": [target("count", "count", "Property")],
        "statType": [target("measuredValue", "measuredValue", "Property")],
        **extra,
    }


def _persons(count: int) -> list[str]:
    return [f"Count_Person_Unlisted_{i:03d}" for i in range(count)]


def _households(count: int) -> list[str]:
    return [f"Count_Household_Unlisted_{i}" for i in range(count)]


def mixer_nodes() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """A Person family past the selection rule, a withheld variable, a member naming a
    denominator no table holds and one asserting two values of `race` among them, and a
    Household family under it."""
    nodes = {
        PERSON_LISTED: _variable("Person"),
        HOUSEHOLD_LISTED: _variable("Household"),
        **{dcid: _variable("Person") for dcid in _persons(SELECTED_UNLISTED - 1)},
        CENSUS_POVERTY: _variable("Person"),
        TWO_RACES: _variable(
            "Person",
            constraintProperties=[target("race", "race", "Property")],
            race=[
                target("HispanicOrLatino__AsianAlone", "Hispanic or Latino, Asian alone"),
                target("AsianAlone", "Asian alone"),
            ],
            measurementDenominator=[target(WALK_DENOMINATOR, None, "StatisticalVariable")],
        ),
        WALK_DENOMINATOR: {"typeOf": [target("StatisticalVariable", None, "Class")]},
        **{dcid: _variable("Household") for dcid in _households(3)},
    }
    nodes[WALK_DENOMINATOR]["name"] = [{"value": "Walk denominator"}]
    return nodes


class Mixer:
    """Our mixer over `nodes`: `/v2/node` reads through `FakeUn`, and a reverse read
    answering, in dcid order, every node whose `property` arc names `dcid` and whose arcs
    name each filter's value. `failing_subjects` fails every `/v2/node` read naming one of
    them, and `failing_reverse` every reverse read. `reverse` records each reverse read's
    arguments."""

    def __init__(self, nodes: Mapping[str, dict[str, list[dict[str, Any]]]]) -> None:
        self.un = FakeUn(nodes)
        self.reverse: list[tuple[str, str, dict[str, str], int]] = []
        self.failing_subjects: frozenset[str] = frozenset()
        self.failing_reverse = False

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        if self.failing_subjects & set(payload["nodes"]):
            raise GraphReadError("graph returned HTTP 503 for /v2/node", upstream_status=503)
        return self.un.post(path, payload, deadline=deadline)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        self.reverse.append((dcid, property, dict(filters or {}), max_results))
        if self.failing_reverse:
            raise GraphReadError("graph returned HTTP 503 for /v2/node", upstream_status=503)

        def names(arcs: Mapping[str, list[dict[str, Any]]], prop: str, value: str) -> bool:
            return any(entry.get("dcid") == value for entry in arcs.get(prop, []))

        found = sorted(
            node
            for node, arcs in self.un.nodes.items()
            if names(arcs, property, dcid)
            and all(names(arcs, prop, value) for prop, value in (filters or {}).items())
        )
        return SubjectPage(dcids=tuple(found[:max_results]), truncated=len(found) > max_results)


def listing(*members: str) -> ArcTables:
    """The sample arc tables with `members` listed in the `base` table."""
    sample = sample_arc_tables()
    nodes = mixer_nodes()
    return build_arc_tables(
        dfo={node: wire_arcs(rows) for node, rows in sample.dfo.items()},
        base={
            **{node: wire_arcs(rows) for node, rows in sample.base.items()},
            **{member: {p: {"nodes": t} for p, t in nodes[member].items()} for member in members},
        },
        schema={node: wire_arcs(rows) for node, rows in sample.schema.items()},
        labels=sample.labels,
    )


PERSON_REQUEST = WalkRequest.of(
    "count",
    property="measuredProperty",
    filters={"populationType": "Person", "statType": "measuredValue"},
)
HOUSEHOLD_REQUEST = WalkRequest.of(
    "count",
    property="measuredProperty",
    filters={"populationType": "Household", "statType": "measuredValue"},
)


def test_the_stage_tables_the_selected_family_alone_and_no_family_summary_changes() -> None:
    tables = listing(PERSON_LISTED, HOUSEHOLD_LISTED)
    mixer = Mixer(mixer_nodes())

    walk = read_walk_table(mixer, tables=tables)

    subjects = [*_persons(SELECTED_UNLISTED - 1), CENSUS_POVERTY, TWO_RACES]
    assert list(walk.pages.pages) == [PERSON_REQUEST]
    page = walk.pages.pages[PERSON_REQUEST]
    assert page.subjects == tuple(sorted([PERSON_LISTED, *subjects]))
    assert (page.truncated, page.cap) == (False, CANDIDATE_CAP)
    assert walk.selection.requests == (PERSON_REQUEST,)
    assert walk.selection.sweep_complete
    # The withheld variable and the denominator a subject names are tabled. The Household
    # family, under the rule, is not.
    assert set(walk.arcs.walk) == {*subjects, WALK_DENOMINATOR}
    assert walk.arcs.walk_targets.keys() >= {WALK_DENOMINATOR, "AsianAlone"}
    assert "AsianAlone" not in walk.arcs.targets
    assert walk.arcs.labels[WALK_DENOMINATOR] == "Walk denominator"
    assert all(walk.arcs.arcs(node) is None for node in walk.arcs.walk)
    # The walk's tables share the arc stage's, so the job holds one copy of them.
    assert (walk.arcs.dfo, walk.arcs.base, walk.arcs.schema) == (
        tables.dfo,
        tables.base,
        tables.schema,
    )
    assert walk.arcs.base is tables.base
    # The family summaries read `dfo` and `base` alone, so they encode to the same bytes.
    plain = encode_build(
        sample_tables(),
        build_id="plain",
        built_at=BUILT_AT,
        build_seconds=1.0,
        identity_inputs={},
        registry_hash="r1",
        arcs=tables,
    )
    walked = encode_build(
        sample_tables(),
        build_id="walked",
        built_at=BUILT_AT,
        build_seconds=1.0,
        identity_inputs={},
        registry_hash="r1",
        arcs=walk.arcs,
        walk_pages=walk.pages,
        walk_selection=walk.selection,
    )
    assert walked.files[FAMILIES_FILE] == plain.files[FAMILIES_FILE]
    assert walked.manifest.families == plain.manifest.families


def test_the_stored_request_is_the_one_the_walk_sends() -> None:
    tables = listing(PERSON_LISTED)
    mixer = Mixer(mixer_nodes())
    read_walk_table(mixer, tables=tables)
    [stored] = mixer.reverse
    mixer.reverse.clear()
    five_tuple = FiveTuple(
        population_type="Person", measured_property="count", stat_type="measuredValue"
    )

    _reverse_query(mixer, five_tuple, slots={}, max_results=CANDIDATE_CAP)

    assert mixer.reverse == [stored]
    dcid, property, filters, _ = stored
    assert WalkRequest.of(dcid, property=property, filters=filters) == PERSON_REQUEST


@pytest.mark.parametrize(
    ("stage", "selected"), [("page", ()), ("arcs", (PERSON_REQUEST,))], ids=["page", "arcs"]
)
def test_a_family_whose_read_fails_is_left_out_whole_with_one_line_naming_it(
    caplog: pytest.LogCaptureFixture, stage: str, selected: tuple[WalkRequest, ...]
) -> None:
    """A failed page read leaves the family unselected and the sweep incomplete. A failed
    arc read, here the denominator after the subjects landed, leaves the selected family
    out, counting none of its reads. Either logs the request, the stage and the error."""
    caplog.set_level(
        logging.WARNING, logger="dfo_data_tools.indexes.origin_catalogue.build.walk_table"
    )
    tables = listing(PERSON_LISTED)
    mixer = Mixer(mixer_nodes())
    if stage == "page":
        mixer.failing_reverse = True
    else:
        mixer.failing_subjects = frozenset({WALK_DENOMINATOR})

    walk = read_walk_table(mixer, tables=tables)

    assert walk.pages.pages == {}
    assert walk.arcs.walk == {}
    assert walk.selection.requests == selected
    assert walk.selection.sweep_complete == (stage == "arcs")
    assert walk.left_out == len(selected)
    assert (walk.rows_read, walk.rows_carried, walk.labels_read) == (0, 0, 0)
    lines = [
        json.loads(record.getMessage().removeprefix("origin_catalogue_walk_family_left_out "))
        for record in caplog.records
        if record.getMessage().startswith("origin_catalogue_walk_family_left_out ")
    ]
    person = {
        "dcid": PERSON_REQUEST.dcid,
        "property": PERSON_REQUEST.property,
        "filters": dict(PERSON_REQUEST.filters),
        "stage": stage,
        "error_type": "GraphReadError",
    }
    assert [
        {key: line[key] for key in person} for line in lines if line["filters"] == person["filters"]
    ] == [person]
    assert all(line["detail"] for line in lines)


def test_a_carried_selection_reads_its_pages_and_takes_carried_rows_without_a_read() -> None:
    tables = listing(PERSON_LISTED)
    first = read_walk_table(Mixer(mixer_nodes()), tables=tables)
    mixer = Mixer(mixer_nodes())

    walk = read_walk_table(
        mixer,
        tables=tables,
        selection=first.selection.requests,
        carried_rows=first.arcs.walk,
        carried_labels={dcid: first.arcs.labels[dcid] for dcid in first.arcs.walk_targets},
    )

    assert walk.arcs == first.arcs
    assert walk.pages == first.pages
    assert (walk.reverse_reads, walk.node_requests) == (1, 0)
    assert (walk.rows_read, walk.rows_carried) == (0, len(first.arcs.walk))


def _encoder(walk_selection: Any) -> Any:
    def encode(arcs: ArcTables, pages: WalkPages) -> EncodedBuild:
        return encode_build(
            sample_tables(),
            build_id="fitted",
            built_at=BUILT_AT,
            build_seconds=1.0,
            identity_inputs={},
            registry_hash="r1",
            arcs=arcs,
            walk_pages=pages,
            walk_selection=walk_selection,
        )

    return encode


@pytest.mark.parametrize(
    ("budget", "dropped"),
    [
        ("full", ()),
        ("full - 1", (HOUSEHOLD_REQUEST,)),
        ("bare", (HOUSEHOLD_REQUEST, PERSON_REQUEST)),
        ("bare - 1", None),
    ],
)
def test_a_build_over_the_budget_takes_out_the_smallest_walk_families_until_it_fits(
    budget: str, dropped: tuple[WalkRequest, ...] | None
) -> None:
    """Two families stored, Household's page holding 3 walk subjects and Person's 51: a
    budget one byte under the build takes Household out, the bare build's budget takes
    both out, and a budget the build misses with no walk table fails the build. A build
    within the budget is measured no further."""
    tables = listing(PERSON_LISTED, HOUSEHOLD_LISTED)
    walk = read_walk_table(
        Mixer(mixer_nodes()), tables=tables, selection=(PERSON_REQUEST, HOUSEHOLD_REQUEST)
    )
    assert set(walk.pages.pages) == {PERSON_REQUEST, HOUSEHOLD_REQUEST}
    encode = _encoder(walk.selection)
    full = budget_bytes(encode(walk.arcs, walk.pages).manifest)
    bare = budget_bytes(encode(tables, EMPTY_WALK_PAGES).manifest)
    limit = {"full": full, "full - 1": full - 1, "bare": bare, "bare - 1": bare - 1}[budget]

    measured: list[int] = []

    def measure(arcs: ArcTables, pages: WalkPages) -> int:
        measured.append(len(pages.pages))
        return arc_resident_bytes(arcs, pages)

    def fit() -> FittedBuild:
        return fit_walk_to_budget(
            encode, arcs=walk.arcs, pages=walk.pages, max_resident_bytes=limit, measure=measure
        )

    if dropped is None:
        with pytest.raises(CatalogueBuildError):
            fit()
        return
    fitted = fit()

    assert fitted.dropped == dropped
    assert fitted.needed_bytes == full
    published = budget_bytes(fitted.build.manifest)
    assert published <= limit
    if dropped:
        assert fitted.walk_bytes == published - bare
    else:
        assert (fitted.walk_bytes, measured) == (None, [])
    kept = {PERSON_REQUEST, HOUSEHOLD_REQUEST} - set(dropped)
    assert fitted.build.manifest.walk_pages.row_counts["walk_pages"] == len(kept)
    walk_rows = fitted.build.manifest.arc_tables.row_counts["walk_arcs"]
    if kept == {PERSON_REQUEST}:
        # Person's 51 subjects and the denominator one of them names stay; Household's go.
        assert walk_rows == SELECTED_UNLISTED + 2
    elif not kept:
        assert walk_rows == 0
        assert fitted.walk_bytes == 0
