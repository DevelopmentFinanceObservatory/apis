"""Pins the release gate on releases built from recorded dev data.

The invariant, SDMX and coverage checks run on the platform parts of `raw_inputs.json` (see
`test_platform.py`). The mixer differential runs on
`dc_graph/visible_arcs/ids_variables.json`: five IDS variables' Spanner `Edge` rows and the dev
mixer's `->*` answer for them, whose `constraintProperties` carry the import-added
`sourceIndicatorCode`. Each check first passes on an unbroken release, then fails on one built
to break it.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.transport import GraphTransport
from dfo_data_tools.datacommons.graph.visible_arcs import IMPORT_ADDED_CONSTRAINT_PROPERTIES
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.errors import SdmxQueryError, SdmxTransportError
from dfo_data_tools.datacommons.sdmx.results import SdmxDataResult, SdmxObservation
from dfo_data_tools.indexes.code_index.exchange.export_codes import WHOLE_MARKER_IN_COMPOSITE
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    WholePopulationTotal,
    WholeWindow,
)
from dfo_data_tools.indexes.entity_resolution import shared as entity_shared
from dfo_data_tools.indexes.entity_resolution.pack import pack as entity_pack
from dfo_data_tools.indexes.statvar_members.member_groups import DEFAULT_SUBJECT_CEILING
from dfo_data_tools.platform.vocabulary.roles import ROLE_AXES
from dfo_data_tools.release.format import (
    SOURCE_REVISIONS_PART,
    StagedPart,
    conform_part,
    write_blob_part,
)
from dfo_data_tools.release.jobs.gate import (
    Dependency,
    GateResult,
    check_blind_spots,
    check_dfo_rebuild,
    check_invariants,
    check_mixer,
    check_sdmx,
    check_size,
    check_views,
    merge,
    read_back,
    refused,
    run_gate,
    visible_edges,
)
from dfo_data_tools.release.parts.coverage import role_map
from dfo_data_tools.release.parts.dfo import build_dfo_parts, dfo_inputs, stage_dfo_parts
from dfo_data_tools.release.parts.platform import (
    PlatformParts,
    PlatformRefusal,
    stage_platform_parts,
)
from dfo_data_tools.release.serving.origin import ReleaseOrigin, origin_view
from tests.data_tools.release.recorded import (
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    platform_parts,
    slice_platform_parts,
)

_IDS_FIXTURE = Path(__file__).parents[3] / "fixtures/dc_graph/visible_arcs/ids_variables.json"
_SEED = "seed-a"
_CONSTRAINT_PROPERTIES = "constraintProperties"


@pytest.fixture
def parts() -> PlatformParts:
    return platform_parts()


def _replace(parts: PlatformParts, **tables: pa.Table) -> PlatformParts:
    """`parts` with each table in `tables` conformed to its part."""
    return dataclasses.replace(
        parts, **{name: conform_part(table, name=name) for name, table in tables.items()}
    )


def _codes(result: GateResult | Sequence) -> list[str]:
    findings = result.findings if isinstance(result, GateResult) else result
    return [str(finding.code) for finding in findings]


# ---------------------------------------------------------------- invariants


def _first_variable(parts: PlatformParts, *, roles: int) -> str:
    """A live variable declaring `roles` roles."""
    declared = role_map(parts.edges, ROLE_AXES)
    for variable, names in declared.items():
        if sum(name is not None for name in (names.donor, names.recipient)) == roles:
            return variable
    raise AssertionError(f"the fixture holds no variable with {roles} role(s)")


def _plus_one_observation(parts: PlatformParts) -> PlatformParts:
    """Every series with one more observation than its mask has years, as a second date in one
    year or a year outside the mask gives it."""
    series = parts.series
    counts = pc.add(series["observation_count"], pa.scalar(1, pa.uint32()))
    index = series.schema.get_field_index("observation_count")
    return _replace(parts, series=series.set_column(index, "observation_count", counts))


def _one_more_mask_year(parts: PlatformParts) -> PlatformParts:
    """Every series with a mask bit for 2086, a year none of the recorded series holds."""
    series = parts.series
    words = pc.bit_wise_or(series["period_mask_1"], pa.scalar(1 << 62, pa.int64()))
    index = series.schema.get_field_index("period_mask_1")
    return _replace(parts, series=series.set_column(index, "period_mask_1", words))


def _without_first_facet(parts: PlatformParts) -> PlatformParts:
    return _replace(parts, facets=parts.facets.slice(1))


def _untyped(parts: PlatformParts) -> PlatformParts:
    """A coverage variable whose node is no longer a `StatisticalVariable`, so it has no arcs
    of a variable."""
    variable = _first_variable(parts, roles=2)
    rows = parts.nodes.to_pylist()
    for row in rows:
        if row["subject_id"] == variable:
            row["types"] = ["Thing"]
    return _replace(parts, nodes=pa.Table.from_pylist(rows))


def _with_edge(parts: PlatformParts, subject: str, predicate: str, target: str) -> PlatformParts:
    edges = parts.edges.cast(pa.schema([(name, pa.string()) for name in parts.edges.column_names]))
    added = pa.table(
        {
            "subject_id": [subject],
            "predicate": [predicate],
            "object_id": [target],
            "provenance": ["provenance/OECDDAC1"],
        }
    )
    return _replace(parts, edges=pa.concat_tables([edges, added]))


def _dangling(parts: PlatformParts) -> PlatformParts:
    return _with_edge(parts, _first_variable(parts, roles=1), "measuredProperty", "noSuchNode")


def _undeclared_role(parts: PlatformParts) -> PlatformParts:
    """A variable declaring a second role, a property `ROLE_AXES` has no axis for."""
    properties = [
        row["subject_id"]
        for row in parts.nodes.to_pylist()
        if "Property" in (row["types"] or ()) and row["subject_id"] not in ROLE_AXES
    ]
    variable = _first_variable(parts, roles=1)
    return _with_edge(parts, variable, "observationProperties", properties[0])


@pytest.mark.parametrize(
    ("break_parts", "code"),
    [
        (_one_more_mask_year, "popcount_mismatch"),
        (_without_first_facet, "unknown_facet"),
        (_untyped, "subset_chain"),
        (_undeclared_role, "missing_role_declaration"),
        (_dangling, "dangling_edge"),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_each_invariant_fails_on_a_release_built_to_break_it(
    parts: PlatformParts, break_parts: Callable[[PlatformParts], PlatformParts], code: str
) -> None:
    assert check_invariants(parts, role_axes=ROLE_AXES) == ()

    assert _codes(check_invariants(break_parts(parts), role_axes=ROLE_AXES)) == [code]


def test_observations_the_mask_does_not_count_are_no_popcount_mismatch(
    parts: PlatformParts,
) -> None:
    assert check_invariants(_plus_one_observation(parts), role_axes=ROLE_AXES) == ()


def test_a_platform_refusal_is_a_finding_under_its_own_code() -> None:
    result = refused(PlatformRefusal("unsupported_observation_period", "P1M"))

    assert _codes(result) == ["unsupported_observation_period"]
    assert not result.passed


@pytest.mark.parametrize(("count", "left_out", "omitted"), [(2, 0, None), (7, 0, 2), (7, 40, 42)])
def test_a_platform_refusal_carries_its_steps_code_and_first_rows_into_the_report(
    count: int, left_out: int, omitted: int | None
) -> None:
    rows = tuple((f"P{at}", "origin") for at in range(count))
    refusal = PlatformRefusal(
        "code_index_export_refused",
        "x",
        detail_code="party_kind_unresolved",
        rows=rows,
        omitted=left_out,
    )

    (finding,) = refused(refusal).summary()["findings"]

    assert finding["detail_code"] == "party_kind_unresolved"
    assert finding["rows"] == [list(row) for row in rows[:5]]
    assert finding.get("rows_omitted") == omitted


def test_merge_keeps_every_finding_and_refuses_a_report_twice() -> None:
    first = refused(PlatformRefusal("dangling_edge", "x"))
    second = GateResult(reports={"mixer": {}})

    assert _codes(merge(first, second)) == ["dangling_edge"]
    with pytest.raises(ValueError, match="mixer"):
        merge(second, second)


# ---------------------------------------------------------------- mixer


@pytest.fixture(scope="module")
def ids() -> dict:
    return json.loads(_IDS_FIXTURE.read_text())


def _ids_parts(ids: dict) -> PlatformParts:
    """Platform parts holding the five IDS variables' recorded edges, a `Node` row for each
    variable and each described target, and one series row per variable."""
    rows = ids["spanner_rows"]
    nodes: dict[str, dict] = {
        variable: {
            "subject_id": variable,
            "name": variable,
            "types": ["StatisticalVariable"],
            "value": None,
            "authored": False,
        }
        for variable in ids["variables"]
    }
    for row in rows:
        if row["value"] is not None or row["name"] is not None or row["types"]:
            nodes.setdefault(
                row["object_id"],
                {
                    "subject_id": row["object_id"],
                    "name": row["name"],
                    "types": row["types"],
                    "value": row["value"],
                    "authored": False,
                },
            )
    edges = pa.Table.from_pylist(
        [
            {name: row[name] for name in ("subject_id", "predicate", "object_id", "provenance")}
            for row in rows
        ]
    )
    series = pa.Table.from_pylist(
        [
            {
                "variable_measured": variable,
                "entity1": "country/KEN",
                "extra_entities_id": "",
                "facet_id": "1",
                "entity2": None,
                "observation_count": 0,
                "earliest_date": None,
                "latest_date": None,
                "period_mask_0": 0,
                "period_mask_1": 0,
            }
            for variable in ids["variables"]
        ]
    )
    empty = pa.table({"facet_id": pa.array([], pa.string())})
    return PlatformParts(
        series=series,
        facets=empty,
        edges=conform_part(edges, name="edges"),
        nodes=conform_part(pa.Table.from_pylist(list(nodes.values())), name="nodes"),
        imports=empty,
    )


def _recorded_mixer(ids: dict, monkeypatch: pytest.MonkeyPatch) -> GraphClient:
    """A `GraphClient` whose every `/v2/node` POST answers with the recorded response."""

    def post(self, path, payload, *, deadline=None):
        return ids["mixer_response"]

    monkeypatch.setattr(GraphTransport, "post", post)
    return GraphClient(base_url="http://fake/core/api")


class _Recording:
    """An `ArcReader` that records the dcids it is asked for and holds each with no arcs."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def node_arcs_many(self, dcids: Sequence[str], *, properties: Sequence[str]):
        self.asked.extend(dcids)
        return {dcid: {} for dcid in dcids}

    def node_arcs_batch(self, dcids: list[str]):
        return {}


def test_the_mixer_differential_passes_on_the_recorded_mixer_answer(ids, monkeypatch):
    result = check_mixer(
        _ids_parts(ids),
        previous_edges=None,
        graph=_recorded_mixer(ids, monkeypatch),
        seed=_SEED,
    )

    assert result.passed, result.summary()
    assert result.reports["mixer"] == {"changed": 5, "sampled": 5}
    assert result.reports["mixer_only"] == {"variables": 5, "properties": {}}


def test_an_arc_the_release_lacks_is_a_mixer_mismatch(ids, monkeypatch):
    parts = _ids_parts(ids)
    variable = ids["variables"][0]
    edges = parts.edges.filter(
        pc.invert(
            pc.and_(
                pc.equal(parts.edges["subject_id"].cast(pa.string()), variable),
                pc.equal(parts.edges["predicate"].cast(pa.string()), "statType"),
            )
        )
    )
    graph = _recorded_mixer(ids, monkeypatch)
    assert check_mixer(parts, previous_edges=None, graph=graph, seed=_SEED).passed

    result = check_mixer(
        dataclasses.replace(parts, edges=edges), previous_edges=None, graph=graph, seed=_SEED
    )

    assert _codes(result) == ["mixer_arc_mismatch"]
    assert result.findings[0].examples[0].startswith(f"{variable} statType")


def test_a_variable_the_mixer_omits_is_a_mismatch_and_a_read_error_is_unavailable(ids, monkeypatch):
    parts = _ids_parts(ids)
    graph = _recorded_mixer(ids, monkeypatch)
    omitted = ids["variables"][1]

    class Omitting:
        def __init__(self, times: int) -> None:
            self.times = times

        def node_arcs_many(self, dcids, *, properties):
            served = graph.node_arcs_many(dcids, properties=properties)
            if omitted in dcids and self.times:
                self.times -= 1
                del served[omitted]
            return served

        def node_arcs_batch(self, dcids):
            return graph.node_arcs_batch(dcids)

    class Failing:
        def node_arcs_many(self, dcids, *, properties):
            raise GraphReadError("503 from /v2/node", upstream_status=503)

    assert check_mixer(parts, previous_edges=None, graph=graph, seed=_SEED).passed
    once = check_mixer(parts, previous_edges=None, graph=Omitting(1), seed=_SEED)
    missing = check_mixer(parts, previous_edges=None, graph=Omitting(2), seed=_SEED)
    failed = check_mixer(parts, previous_edges=None, graph=Failing(), seed=_SEED)

    assert once.passed, once.summary()
    assert _codes(missing) == ["mixer_arc_mismatch"]
    assert missing.findings[0].examples == (f"{omitted}: the mixer holds no node",)
    assert failed.findings == ()
    assert [u.dependency for u in failed.unavailable] == [Dependency.MIXER]
    assert not failed.passed


def test_a_property_only_the_mixer_holds_is_reported_and_decides_nothing(ids, monkeypatch):
    """The release here holds no `constraintProperties`, so the report sees the mixer's; an
    import-added target is hidden, as every reader hides it."""
    graph = _recorded_mixer(ids, monkeypatch)
    parts = _ids_parts(ids)
    parts = dataclasses.replace(
        parts,
        edges=parts.edges.filter(
            pc.not_equal(parts.edges["predicate"].cast(pa.string()), _CONSTRAINT_PROPERTIES)
        ),
    )
    variable = ids["variables"][3]
    import_added = sorted(IMPORT_ADDED_CONSTRAINT_PROPERTIES)[0]

    class Extra:
        def node_arcs_many(self, dcids, *, properties):
            return graph.node_arcs_many(dcids, properties=properties)

        def node_arcs_batch(self, dcids):
            served = graph.node_arcs_batch(dcids)
            for dcid in dcids:
                served[dcid] = {
                    **served[dcid],
                    _CONSTRAINT_PROPERTIES: {"nodes": [{"dcid": import_added}]},
                }
            served[variable]["extraProperty"] = {"nodes": [{"value": "x"}]}
            return served

    result = check_mixer(parts, previous_edges=None, graph=Extra(), seed=_SEED)

    assert result.passed, result.summary()
    assert result.reports["mixer_only"] == {"variables": 5, "properties": {"extraProperty": 1}}


def test_the_mixer_only_report_reads_a_seeded_subset_of_the_sample(ids, monkeypatch):
    graph = _recorded_mixer(ids, monkeypatch)
    monkeypatch.setattr("dfo_data_tools.release.jobs.gate.MIXER_ONLY_VARIABLES", 2)

    class Recording:
        def __init__(self) -> None:
            self.batches: list[list[str]] = []

        def node_arcs_many(self, dcids, *, properties):
            return graph.node_arcs_many(dcids, properties=properties)

        def node_arcs_batch(self, dcids):
            self.batches.append(list(dcids))
            return graph.node_arcs_batch(dcids)

    first, second = Recording(), Recording()
    result = check_mixer(_ids_parts(ids), previous_edges=None, graph=first, seed=_SEED)
    check_mixer(_ids_parts(ids), previous_edges=None, graph=second, seed=_SEED)

    assert result.reports["mixer"] == {"changed": 5, "sampled": 5}
    assert result.reports["mixer_only"] == {"variables": 2, "properties": {}}
    assert len(first.batches) == 1 and len(first.batches[0]) == 2
    assert set(first.batches[0]) <= set(ids["variables"])
    assert first.batches == second.batches


def test_the_mixer_sample_takes_changed_variables_first_then_seeded_others(ids, monkeypatch):
    parts = _ids_parts(ids)
    graph = _recorded_mixer(ids, monkeypatch)
    variable = ids["variables"][2]
    before = parts.edges.filter(pc.not_equal(parts.edges["subject_id"].cast(pa.string()), variable))

    unchanged = check_mixer(parts, previous_edges=parts.edges, graph=graph, seed=_SEED)
    one = check_mixer(parts, previous_edges=before, graph=graph, seed=_SEED)

    assert unchanged.reports["mixer"] == {"changed": 0, "sampled": 5}
    assert one.reports["mixer"] == {"changed": 1, "sampled": 5}

    monkeypatch.setattr("dfo_data_tools.release.jobs.gate.MIXER_CHANGED_CAP", 1)
    monkeypatch.setattr("dfo_data_tools.release.jobs.gate.MIXER_RANDOM", 1)
    first, second = _Recording(), _Recording()
    check_mixer(parts, previous_edges=before, graph=first, seed=_SEED)
    check_mixer(parts, previous_edges=before, graph=second, seed=_SEED)
    assert variable in first.asked
    assert len(first.asked) == 2
    assert first.asked == second.asked


# ---------------------------------------------------------------- SDMX


class _Sdmx:
    """A `SeriesReader` answering each request with `count(variable, entities, facet)` rows."""

    def __init__(self, count: Callable[[str, Mapping[str, Sequence[str]], str], int]) -> None:
        self.count = count
        self.requests: list[tuple[str, dict, str]] = []

    def data(self, *, variables, entities, facet_ids=None) -> SdmxDataResult:
        (variable,), (facet,) = variables, facet_ids
        self.requests.append((variable, dict(entities), facet))
        row = SdmxObservation(
            variable=variable,
            role_values={},
            unit=None,
            measurement_method=None,
            observation_period="P1Y",
            provenance=None,
            time_period="2020",
            value="1",
            scaling_factor=None,
            facet_id=facet,
        )
        n = self.count(variable, entities, facet)
        return SdmxDataResult(roles=tuple(entities), rows=(row,) * n)


def _series_counts(parts: PlatformParts) -> Callable[..., int]:
    """What `/data` returns for each series of `parts`, keyed on the entity cells in order."""
    counts = {}
    for row in parts.series.to_pylist():
        entities = tuple(e for e in (row["entity1"], row["entity2"], row.get("entity3")) if e)
        counts[(row["variable_measured"], entities, row["facet_id"])] = row["observation_count"]

    def count(variable, entities, facet):
        return counts[(variable, tuple(v for (v,) in entities.values()), facet)]

    return count


def test_sdmx_counts_match_the_series_rows_they_sample(parts):
    sdmx, again = _Sdmx(_series_counts(parts)), _Sdmx(_series_counts(parts))

    result = check_sdmx(parts, sdmx=sdmx, seed=_SEED)
    check_sdmx(parts, sdmx=again, seed=_SEED)

    assert result.passed, result.summary()
    assert len(sdmx.requests) == 30
    assert again.requests == sdmx.requests


def test_sdmx_requests_fill_the_sorted_roles_with_the_series_entities(parts):
    variable = _first_variable(parts, roles=2)
    declared = role_map(parts.edges, ROLE_AXES)[variable]
    keep = pc.equal(parts.series["variable_measured"].cast(pa.string()), variable)
    only = _replace(parts, series=parts.series.filter(keep))
    sdmx = _Sdmx(_series_counts(only))

    assert check_sdmx(only, sdmx=sdmx, seed=_SEED).passed

    rows = {(r["entity1"], r["entity2"], r["facet_id"]) for r in only.series.to_pylist()}
    assert sdmx.requests
    for requested, entities, facet in sdmx.requests:
        assert requested == variable
        assert list(entities) == [declared.donor, declared.recipient]
        assert (entities[declared.donor][0], entities[declared.recipient][0], facet) in rows


def test_an_sdmx_count_short_by_one_is_a_finding(parts):
    counts = _series_counts(parts)
    first = []

    def short(variable, entities, facet):
        first.append(variable)
        return counts(variable, entities, facet) - (len(first) == 1)

    result = check_sdmx(parts, sdmx=_Sdmx(short), seed=_SEED)

    assert _codes(result) == ["sdmx_count_mismatch"]
    assert result.findings[0].detail.startswith("1 of 30")


def test_a_refused_sdmx_query_is_a_finding_and_a_transport_error_unavailable(parts):
    def refuse(*_):
        raise SdmxQueryError("reserved character")

    def drop(*_):
        raise SdmxTransportError("connection reset")

    assert _codes(check_sdmx(parts, sdmx=_Sdmx(refuse), seed=_SEED)) == ["sdmx_count_mismatch"]
    unavailable = check_sdmx(parts, sdmx=_Sdmx(drop), seed=_SEED)
    assert unavailable.findings == ()
    assert [u.dependency for u in unavailable.unavailable] == [Dependency.SDMX]


# ---------------------------------------------------------------- DFO rebuild and run_gate


def _staged_release(tmp_path: Path) -> tuple[PlatformParts, list[StagedPart]]:
    """The recorded slice's platform and DFO parts, staged as the builder stages them."""
    parts = slice_platform_parts()
    staged = [
        *stage_platform_parts(parts, staging_dir=tmp_path, execution_id="exec-1"),
        *stage_dfo_parts(
            build_dfo_parts(dfo_inputs(parts, SLICE_DECLARATIONS), SLICE_BASE_PARTIES),
            staging_dir=tmp_path,
            execution_id="exec-1",
        ),
    ]
    return parts, staged


def _drop_crs_variable(staged: list[StagedPart]) -> str:
    """Rewrites one CRS `series` file in place without one variable's rows, keeping its name.
    Returns the variable. The file is read into memory: a mapped read leaves the filtered
    table's dictionaries in the mapping, which truncating the file zeroes on Linux."""
    part = next(
        part
        for part in staged
        if part.ref.name == "series" and part.ref.provenance == SLICE_DECLARATIONS.datasets[0].id
    )
    table = pa.ipc.open_file(pa.py_buffer(part.path.read_bytes())).read_all()
    variable = table["variable_measured"].cast(pa.string())[0].as_py()
    kept = table.filter(pc.not_equal(table["variable_measured"].cast(pa.string()), variable))
    with pa.OSFile(str(part.path), "wb") as sink, pa.ipc.new_file(sink, kept.schema) as writer:
        writer.write_table(kept)
    return variable


def test_a_corrupted_platform_file_fails_the_dfo_rebuild(tmp_path):
    parts, staged = _staged_release(tmp_path)
    assert (
        check_dfo_rebuild(read_back(staged), staged=staged, declarations=SLICE_DECLARATIONS) == ()
    )

    _drop_crs_variable(staged)

    assert check_dfo_rebuild(parts, staged=staged, declarations=SLICE_DECLARATIONS) == ()
    result = check_dfo_rebuild(read_back(staged), staged=staged, declarations=SLICE_DECLARATIONS)
    assert _codes(result) == ["dfo_rebuild_mismatch"]
    assert result[0].examples == ("code_index_blocks",)


def test_a_dfo_rebuild_without_the_national_currencies_part_is_a_mismatch(tmp_path):
    parts, staged = _staged_release(tmp_path)
    without = [part for part in staged if part.ref.name != "national_currencies"]
    assert len(without) == len(staged) - 1

    result = check_dfo_rebuild(parts, staged=without, declarations=SLICE_DECLARATIONS)
    assert _codes(result) == ["dfo_rebuild_mismatch"]


def test_a_dfo_rebuild_the_export_refuses_names_the_refusal(tmp_path):
    parts, staged = _staged_release(tmp_path)
    base_parties = next(part for part in staged if part.ref.name == "base_parties")
    base_parties.path.write_bytes(b"{}")

    result = check_dfo_rebuild(parts, staged=staged, declarations=SLICE_DECLARATIONS)
    assert _codes(result) == ["dfo_rebuild_mismatch"]
    assert result[0].examples == ("code_index_export_refused",)


def test_a_dfo_rebuild_the_export_refuses_carries_the_exports_code_and_rows(tmp_path):
    parts, staged = _staged_release(tmp_path)
    crs, _imputed = provenance_datasets(CRS_INCLUSIVE)
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        whole_totals={
            "DACOfficialDonors": WholePopulationTotal(
                "origin", {crs: WholeWindow(("official",), None)}, "a"
            )
        },
    )

    (finding,) = check_dfo_rebuild(parts, staged=staged, declarations=declarations)

    assert (finding.detail_code, finding.rows) == (
        WHOLE_MARKER_IN_COMPOSITE,
        (("DACOfficialDonors", crs, CRS_INCLUSIVE),),
    )


def test_run_gate_reads_the_staged_files_and_never_passes_an_unavailable_dependency(tmp_path):
    _, staged = _staged_release(tmp_path)

    class Failing:
        def node_arcs_many(self, dcids, *, properties):
            raise GraphReadError("connection reset")

    def drop(*_):
        raise SdmxTransportError("connection reset")

    result = run_gate(
        staged,
        declarations=SLICE_DECLARATIONS,
        previous=None,
        graph=Failing(),
        sdmx=_Sdmx(drop),
        seed=_SEED,
    )

    assert result.findings == ()
    assert [u.dependency for u in result.unavailable] == [Dependency.MIXER, Dependency.SDMX]
    assert not result.passed
    assert result.reports["rows"]["series"] == platform_parts().series.num_rows

    _drop_crs_variable(staged)
    broken = run_gate(
        staged,
        declarations=SLICE_DECLARATIONS,
        previous=None,
        graph=Failing(),
        sdmx=_Sdmx(drop),
        seed=_SEED,
    )
    assert "dfo_rebuild_mismatch" in _codes(broken)


# ---------------------------------------------------------------- serving views


def _rewrite_index(staged: list[StagedPart], change: Callable[[dict], dict]) -> None:
    """Rewrites the staged `code_index_blocks` file in place with `change` applied to its
    document, keeping its name."""
    part = next(part for part in staged if part.ref.name == "code_index_blocks")
    document = change(json.loads(gzip.decompress(part.path.read_bytes())))
    part.path.write_bytes(gzip.compress(json.dumps(document).encode(), mtime=0))


def _unstamped(document: dict) -> dict:
    """The document without its stamp, as the builder wrote the part before it stamped it."""
    return {block: rows for block, rows in document.items() if block != "stamp"}


def _undeclared_dataset(document: dict) -> dict:
    """The document with a dataset declared that no StatVar row belongs to."""
    extra = {**document["datasets"][0], "id": "provenance/NoSuchDataset", "rank": 99}
    return {**document, "datasets": [*document["datasets"], extra]}


def test_the_views_of_the_staged_slice_build(tmp_path):
    parts, staged = _staged_release(tmp_path)

    assert check_views(parts, staged=staged) == ()


@pytest.mark.parametrize(
    ("break_index", "code"),
    [(_unstamped, "code_index_unloadable"), (_undeclared_dataset, "code_index_unloadable")],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_a_code_index_the_service_cannot_load_fails_the_gate(tmp_path, break_index, code):
    parts, staged = _staged_release(tmp_path)

    _rewrite_index(staged, break_index)

    assert _codes(check_views(parts, staged=staged)) == [code]


@pytest.mark.parametrize(
    "entities",
    [
        pytest.param(b"{}", id="malformed"),
        pytest.param(None, id="missing"),
        pytest.param(
            b'[{"dcid": "A", "name": "   ", "kind": "organisation", "aliases": [], '
            b'"dac_code": null}]',
            id="blank-name-the-pack-refuses",
        ),
    ],
)
def test_entity_records_the_service_cannot_read_fail_the_gate(tmp_path, entities):
    parts, staged = _staged_release(tmp_path)
    part = next(part for part in staged if part.ref.name == "entities")
    if entities is None:
        staged.remove(part)
    else:
        part.path.write_bytes(entities)

    assert _codes(check_views(parts, staged=staged)) == ["entities_refused"]


@pytest.mark.parametrize(
    ("document", "codes"),
    [
        pytest.param(b'{"revisions": {"CRS": "sha256:ab"}}', [], id="well-formed"),
        pytest.param(None, [], id="absent"),
        pytest.param(b"not json", ["source_revisions_refused"], id="not-json"),
        pytest.param(b"{}", ["source_revisions_refused"], id="no-revisions"),
        pytest.param(b'{"revisions": {"CRS": 7}}', ["source_revisions_refused"], id="non-string"),
    ],
)
def test_a_source_revisions_part_the_service_cannot_read_fails_the_gate(tmp_path, document, codes):
    parts, staged = _staged_release(tmp_path)
    if document is not None:
        staged.append(
            write_blob_part(
                document,
                staging_dir=tmp_path,
                name=SOURCE_REVISIONS_PART,
                source="graph_release.source_revisions",
                produced_by_execution="exec-1",
            )
        )

    assert _codes(check_views(parts, staged=staged)) == codes


@pytest.mark.parametrize(
    ("target", "name"),
    [(entity_pack, "build_pack"), (entity_shared.Resolver, "lite")],
    ids=["pack", "resolver"],
)
def test_entity_records_whose_resolver_pack_does_not_build_fail_the_gate(
    tmp_path, monkeypatch, target, name
):
    """Records that parse but whose pack or resolver does not build would stop every serving
    instance from opening the release, so the gate refuses them."""
    parts, staged = _staged_release(tmp_path)

    def fail(*_args, **_kwargs):
        raise ValueError("resolvekit refused the pack")

    monkeypatch.setattr(target, name, fail)

    assert _codes(check_views(parts, staged=staged)) == ["entities_refused"]


def test_coverage_rows_the_service_cannot_index_fail_the_gate(tmp_path):
    parts, staged = _staged_release(tmp_path)
    broken = _plus_one_observation(parts)

    assert check_invariants(broken, role_axes=SLICE_DECLARATIONS.role_axes) == ()
    assert _codes(check_views(broken, staged=staged)) == ["coverage_view_refused"]


def test_run_gate_refuses_a_release_whose_view_does_not_build(tmp_path):
    _, staged = _staged_release(tmp_path)
    _rewrite_index(staged, _unstamped)

    class Failing:
        def node_arcs_many(self, dcids, *, properties):
            raise GraphReadError("connection reset")

    def drop(*_):
        raise SdmxTransportError("connection reset")

    result = run_gate(
        staged,
        declarations=SLICE_DECLARATIONS,
        previous=None,
        graph=Failing(),
        sdmx=_Sdmx(drop),
        seed=_SEED,
    )

    assert "code_index_unloadable" in _codes(result)


def _origin(parts: PlatformParts) -> ReleaseOrigin:
    return origin_view(series=parts.series, edges=parts.edges, nodes=parts.nodes)


def _malformed_target(parts: PlatformParts) -> PlatformParts:
    """A DFO variable's target whose `Node` row is neither an entity nor a literal: typed, with
    a value other than its id."""
    variable = min(_origin(parts).arcs)
    targets = {row["object_id"] for row in parts.edges.to_pylist() if row["subject_id"] == variable}
    rows = parts.nodes.to_pylist()
    row = next(
        row for row in rows if row["subject_id"] in targets and row["types"] and not row["authored"]
    )
    row["value"] = "not-its-id"
    return _replace(parts, nodes=pa.Table.from_pylist(rows))


def test_an_origin_view_the_service_cannot_build_fails_the_gate(tmp_path):
    parts, staged = _staged_release(tmp_path)

    assert _codes(check_views(_malformed_target(parts), staged=staged)) == ["origin_view_refused"]


# ---------------------------------------------------------------- blind spots


class _ReverseReads:
    """A `FamilyReader` over `edges`' visible arcs and the arcs of the `extra` variables. Its
    reverse reads stop at the ceiling when `truncated` or when `family_size` is past it, and
    every read raises `error`."""

    def __init__(
        self,
        edges: pa.Table,
        *,
        extra: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
        truncated: bool = False,
        family_size: int = 0,
        error: Exception | None = None,
    ) -> None:
        self.arcs: dict[str, dict[str, list[str]]] = {}
        for row in visible_edges(edges).to_pylist():
            self.arcs.setdefault(row["subject_id"], {}).setdefault(row["predicate"], []).append(
                row["object_id"]
            )
        for variable, arcs in (extra or {}).items():
            self.arcs[variable] = {prop: list(values) for prop, values in arcs.items()}
        self.truncated = truncated
        self.family_size = family_size
        self.error = error

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        if self.error is not None:
            raise self.error
        subjects = self._holding(property, dcid)
        for name, value in (filters or {}).items():
            subjects &= self._holding(name, value)
        return SubjectPage(
            dcids=tuple(sorted(subjects)),
            truncated=self.truncated or self.family_size > max_results,
        )

    def node_arcs_many(self, dcids, *, properties):
        if self.error is not None:
            raise self.error
        return {
            dcid: {prop: tuple(self.arcs[dcid].get(prop, ())) for prop in properties}
            if dcid in self.arcs
            else None
            for dcid in dcids
        }

    def _holding(self, prop: str, value: str) -> set[str]:
        return {subject for subject, arcs in self.arcs.items() if value in arcs.get(prop, ())}


def _copy_of(parts: PlatformParts, variable: str, *, as_variable: str) -> PlatformParts:
    """`parts` with every edge of `variable` copied to `as_variable`, which has no series."""
    edges = parts.edges.cast(pa.schema([(name, pa.string()) for name in parts.edges.column_names]))
    rows = edges.filter(pc.equal(edges["subject_id"], variable)).to_pylist()
    added = pa.Table.from_pylist(
        [{**row, "subject_id": as_variable} for row in rows], schema=edges.schema
    )
    return _replace(parts, edges=pa.concat_tables([edges, added]))


def test_blind_spots_outside_the_release_families_are_reported_and_pass(parts):
    result = check_blind_spots(_origin(parts), parts=parts, graph=_ReverseReads(parts.edges))

    assert result.passed, result.summary()
    report = result.reports["blind_spots"]
    assert report["five_tuples"] == 6
    assert report["shared"] == 0
    assert result.notices == ()
    assert report["unobserved"] == {
        "count": 1,
        "in_release_families": 0,
        "outside_examples": [
            "ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption"
            "_CyclicallyAdjusted_RealValue"
        ],
    }


@pytest.mark.parametrize("blind_spot", ["unobserved", "unread"])
def test_a_blind_spot_in_a_release_family_fails_the_gate(parts, blind_spot):
    origin = _origin(parts)
    graph = _ReverseReads(parts.edges)
    if blind_spot == "unobserved":
        parts = _copy_of(parts, min(origin.arcs), as_variable="Unobserved_Copy")
    else:
        graph.truncated = True

    result = check_blind_spots(origin, parts=parts, graph=graph)

    assert _codes(result) == ["release_family_blind_spot"]
    assert result.notices == ()
    report = result.reports["blind_spots"]
    assert (report["unobserved"]["in_release_families"], report["unread"]) == {
        "unobserved": (1, 0),
        "unread": (0, 6),
    }[blind_spot]
    if blind_spot == "unobserved":
        assert result.findings[0].examples == ("Unobserved_Copy",)


def test_a_release_family_past_a_member_walks_ceiling_is_read_whole(parts):
    graph = _ReverseReads(parts.edges, family_size=DEFAULT_SUBJECT_CEILING + 1)

    result = check_blind_spots(_origin(parts), parts=parts, graph=graph)

    assert result.passed, result.summary()
    assert result.reports["blind_spots"]["unread"] == 0


def test_a_mixer_variable_sharing_a_release_five_tuple_is_reported_and_passes(parts):
    origin = _origin(parts)
    arcs = _ReverseReads(parts.edges).arcs[min(origin.arcs)]
    graph = _ReverseReads(parts.edges, extra={"Base_Copy": arcs})

    result = check_blind_spots(origin, parts=parts, graph=graph)

    assert result.passed, result.summary()
    assert _codes(result.notices) == ["release_family_shared_with_base"]
    assert result.notices[0].examples == ("Base_Copy",)
    assert result.reports["blind_spots"]["shared"] == 1


def test_a_blind_spot_read_error_is_unavailable(parts):
    graph = _ReverseReads(parts.edges, error=GraphReadError("connection reset"))

    result = check_blind_spots(_origin(parts), parts=parts, graph=graph)

    assert result.findings == ()
    assert [u.dependency for u in result.unavailable] == [Dependency.MIXER]


# ---------------------------------------------------------------- size


def test_a_release_past_the_size_ceiling_fails_the_gate(tmp_path):
    _, staged = _staged_release(tmp_path)
    total = sum(part.ref.bytes for part in staged)

    assert check_size(staged, max_part_bytes=total) == ()
    assert _codes(check_size(staged, max_part_bytes=total - 1)) == ["release_over_size_ceiling"]

    class Failing:
        def node_arcs_many(self, dcids, *, properties):
            raise GraphReadError("connection reset")

    def drop(*_):
        raise SdmxTransportError("connection reset")

    result = run_gate(
        staged,
        declarations=SLICE_DECLARATIONS,
        previous=None,
        graph=Failing(),
        sdmx=_Sdmx(drop),
        seed=_SEED,
        max_part_bytes=total - 1,
    )
    assert _codes(result) == ["release_over_size_ceiling"]
