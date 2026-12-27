"""Pins the serving views of a release against the loaders they stand in for.

The session release's coverage view equals the recorded coverage slice it is built from. The
code index of a release whose part is the recorded index document (`INDEX_FIXTURE`) equals that
index, its stamp naming the release. The recorded slice's own DFO parts open as both views. The
origin view of the recorded release is the DFO arc table and family summaries the origin
catalogue job reads from the same rows.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import cast

import pyarrow as pa
import pytest

from dfo_apis.presentation.app import presentation_surface
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.exchange.export import index_bytes
from dfo_data_tools.indexes.code_index.exchange.loader_checks import (
    ContentHashMismatch,
    content_hash,
)
from dfo_data_tools.indexes.code_index.model.types import IndexFormatError
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    ArcTablesBuilder,
    ArcTablesError,
    SpannerNode,
    spanner_wire_arcs,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import summarise_table
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.release.format import (
    DFO,
    PLATFORM,
    SOURCE_REVISIONS_PART,
    LoadedRelease,
    PartRef,
    open_release,
)
from dfo_data_tools.release.parts.dfo import build_dfo_parts, dfo_inputs
from dfo_data_tools.release.serving.origin import ReleaseOrigin, origin_view, release_origin
from dfo_data_tools.release.serving.service import Release
from dfo_data_tools.release.serving.views import (
    CODE_INDEX_PART,
    DECLARATIONS_PART,
    ViewRefused,
    coverage_view_build,
    read_document,
    release_code_indexes,
    release_coverage_index,
    release_entities,
    release_exported_at,
    staged_code_indexes,
    view_build,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index, load_measure_axes
from tests.data_tools.indexes.series_coverage.support import slice_index
from tests.data_tools.release.recorded import (
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    platform_parts,
    recorded_dfo_arcs,
    slice_platform_parts,
)
from tests.data_tools.release.support import (
    build_fixture_index_release,
    build_test_release,
    build_view_release,
    origin_release,
    release_at_revision,
    release_with,
    sample_tables,
    serving_release,
)

_READ_AT = "2026-10-19T00:00:00Z"
"""`build_test_release`'s `read_timestamp`, as `release_exported_at` writes it."""


def _open(root: Path, manifest_id: str) -> LoadedRelease:
    return open_release(root.as_uri(), local_dir=root / "local", release_id=manifest_id)


def test_the_session_release_s_coverage_view_is_the_recorded_coverage_slice() -> None:
    """Each slice row, years and all, though the release counts years from its own mask
    epoch, and no other; its origin view holds no DFO variable."""
    release = current_release()
    view = release.views.coverage
    loaded = slice_index()
    variables = loaded.role_names.keys()

    assert loaded.horizon != view.horizon
    assert view.num_rows == loaded.num_rows
    assert _years_by_row(view, variables) == _years_by_row(loaded, variables)
    assert {v: view.role_names[v] for v in variables} == loaded.role_names
    assert view.facet_metadata == loaded.facet_metadata
    assert view.variable_provenances() == loaded.variable_provenances()
    assert release.origin.arcs == {}


def _years_by_row(index: CoverageIndex, variables: Collection[str]) -> list[tuple]:
    """`index`'s rows of `variables`, each with the years its mask counts, sorted."""
    rows = []
    for row in index._rows.table.to_pylist():
        if row["variable"] not in variables:
            continue
        mask = sum(
            row.pop(column) << (64 * word) for word, column in enumerate(index.horizon.mask_columns)
        )
        years = [
            index.horizon.epoch_year + bit for bit in range(mask.bit_length()) if mask >> bit & 1
        ]
        rows.append((*row.values(), years))
    return sorted(rows)


def test_the_code_index_view_is_the_fixture_index_and_the_release_holds_its_read_time(
    tmp_path: Path,
) -> None:
    manifest = build_fixture_index_release(tmp_path.as_uri())

    index, measures = release_code_indexes(_open(tmp_path, manifest.release_id))
    fixture = load_index(INDEX_FIXTURE)

    assert index.stamp == fixture.stamp
    assert release_exported_at(manifest) == _READ_AT
    for block in ("codes", "statvars", "listed_statvars", "source_codes"):
        assert getattr(index, block) == getattr(fixture, block), block
    assert measures == load_measure_axes(INDEX_FIXTURE)


def test_a_code_index_edited_after_export_fails_the_gate_read_alone(tmp_path: Path) -> None:
    """The fixture index with its last party row cut still parses, but its blocks no longer
    hash to the stamp's `content_hash`, so the gate's read refuses it and names both. A
    serving process opens it: the part's bytes match the manifest, so it rehashes no blocks."""
    manifest = build_fixture_index_release(tmp_path.as_uri())
    release = _open(tmp_path, manifest.release_id)
    document = read_document(release.blobs[CODE_INDEX_PART])
    stamp = cast(dict, document["stamp"])
    document["parties"] = cast(list, document["parties"])[:-1]
    edited = dataclasses.replace(
        release, blobs={**release.blobs, CODE_INDEX_PART: index_bytes(document)}
    )

    release_code_indexes(edited)
    with pytest.raises(ViewRefused) as refused:
        staged_code_indexes(read_document(index_bytes(document)))

    mismatch = refused.value.__cause__
    assert isinstance(mismatch, ContentHashMismatch)
    blocks = {key: value for key, value in document.items() if key != "stamp"}
    assert (mismatch.stated, mismatch.computed) == (stamp["content_hash"], content_hash(blocks))


def test_a_release_whose_code_index_party_lacks_types_refuses_the_view(tmp_path: Path) -> None:
    """A party row without `types`, as format 2 wrote it, refuses where the release opens, so
    `dfo_data_tools.release.jobs.verify` fails on such a release and the deploy rebuilds."""
    manifest = build_fixture_index_release(tmp_path.as_uri())
    release = _open(tmp_path, manifest.release_id)
    document = read_document(release.blobs[CODE_INDEX_PART])
    party = cast(list, document["parties"])[0]
    del party["types"]
    edited = dataclasses.replace(
        release, blobs={**release.blobs, CODE_INDEX_PART: index_bytes(document)}
    )

    with pytest.raises(ViewRefused) as refused:
        release_code_indexes(edited)

    assert isinstance(refused.value.__cause__, IndexFormatError)


@pytest.mark.parametrize(
    ("argument", "keyed"),
    [
        (lambda loaded: loaded.tables["series"], True),
        (lambda loaded: 2026, True),
        (lambda loaded: loaded.tables["series"].slice(0), False),
        (lambda loaded: object(), False),
    ],
    ids=["part", "json", "derived-table", "unserialisable"],
)
def test_a_view_build_is_keyed_only_on_parts_and_json(
    tmp_path: Path, argument: Callable[[LoadedRelease], object], keyed: bool
) -> None:
    """A derived table or a value with no JSON form leaves the build without a key, so the
    release service builds the view for every release."""
    manifest = build_test_release(tmp_path.as_uri(), tables=sample_tables())
    loaded = _open(tmp_path, manifest.release_id)

    build = view_build(loaded, lambda **_: None, value=argument(loaded))

    assert (build.key is not None) is keyed


def test_the_coverage_view_key_moves_with_the_donors_left_out_alone(tmp_path: Path) -> None:
    """The coverage view keys on the donors its code index leaves out of official-finance
    variables, by provenance (`dfo_data_tools.indexes.code_index.views.donor_classes.provenance_exclusions`): another index
    leaving out the same donors keeps the key, and one leaving out fewer moves it."""
    manifest = build_view_release(tmp_path.as_uri())
    loaded = _open(tmp_path, manifest.release_id)
    index, _ = release_code_indexes(loaded)
    assert index.official_exclusions
    alike = copy.copy(index)
    fewer = copy.copy(index)
    dropped = next(iter(index.official_exclusions))
    fewer.official_exclusions = {
        key: donors for key, donors in index.official_exclusions.items() if key != dropped
    }

    key = coverage_view_build(loaded, code_index=index).key

    assert key is not None
    assert coverage_view_build(loaded, code_index=alike).key == key
    assert coverage_view_build(loaded, code_index=fewer).key != key


def test_the_slice_release_opens_as_both_views(tmp_path: Path) -> None:
    parts = slice_platform_parts()
    dfo = build_dfo_parts(dfo_inputs(parts, SLICE_DECLARATIONS), SLICE_BASE_PARTIES)
    manifest = build_test_release(tmp_path.as_uri(), tables=parts.tables(), blobs=dfo.blobs())
    release = _open(tmp_path, manifest.release_id)

    index, _ = release_code_indexes(release)
    coverage = release_coverage_index(release)

    blocks = read_document(dfo.code_index_blocks)
    del blocks["stamp"]
    assert index.stamp.content_hash == content_hash(blocks)
    assert {row.dcid for row in index.statvars} <= coverage.variable_provenances().keys()


def test_the_origin_view_is_the_catalogue_job_s_dfo_table(tmp_path: Path) -> None:
    """Each DFO variable's rows, the import-added `sourceIndicatorCode` constraint and the
    authored base targets included, and each family's members in order."""
    manifest = build_test_release(tmp_path.as_uri(), tables=platform_parts().tables())
    builder = ArcTablesBuilder()
    read = recorded_dfo_arcs(builder)
    job = builder.table("dfo")

    origin = release_origin(_open(tmp_path, manifest.release_id))

    assert list(origin.arcs) == sorted(job)
    assert origin.arcs == job
    assert len(job) == 20
    assert read.base_targets
    assert list(origin.families.items()) == list(summarise_table(job).items())


_ENTITY_NODES = {
    "StatisticalVariable": SpannerNode("StatisticalVariable", "Statistical variable", ("Class",)),
    "Debt": SpannerNode("Debt", None, ("Class", "Topic")),
    "dc/\u00e9t\u00e9": SpannerNode("dc/\u00e9t\u00e9", "\u00c9t\u00e9", ("Class",)),
}
_LITERAL_NODES = {
    # Two ids of one value, and a literal whose value is an entity's id.
    "name:2": SpannerNode("Dette \u00e9mise", None, ()),
    "name:1": SpannerNode("Dette \u00e9mise", None, ()),
    "a:3": SpannerNode("Debt", None, ()),
}


def test_the_origin_view_reads_edges_in_any_order_as_the_catalogue_job_reads_them() -> None:
    """The view equals `ArcTablesBuilder`'s table over each variable's `Edge` rows, with edges
    shuffled and repeated under a second provenance, two literal nodes of one value, a literal
    whose value is another target's dcid, an authored target with no name, types or value, and
    ids outside ASCII."""
    targets = {
        "typeOf": ["StatisticalVariable"],
        "name": ["name:2", "name:1"],
        "populationType": ["dc/\u00e9t\u00e9", "Debt", "a:3", "Unnamed"],
        "alternateName": ["name:2"],
    }
    variables = {
        "Var_B": targets,
        "Var_\u00e9": targets,
        "Var_A": {"typeOf": ["StatisticalVariable"], "populationType": ["a:3"]},
    }
    edges = [
        (variable, predicate, target, provenance)
        for variable, arcs in variables.items()
        for predicate, objects in arcs.items()
        for target in objects
        for provenance in ("dc/p1", "dc/p2")
    ]
    random.Random(4).shuffle(edges)
    nodes = _ENTITY_NODES | _LITERAL_NODES
    job = ArcTablesBuilder()
    for variable in sorted(variables):
        job.add("dfo", variable, spanner_wire_arcs(variables[variable], nodes))

    origin = _origin(edges, nodes)

    assert list(origin.arcs.items()) == list(job.table("dfo").items())
    assert list(origin.families.items()) == list(summarise_table(job.table("dfo")).items())


def test_an_origin_view_target_neither_entity_nor_literal_is_refused() -> None:
    """A typed node whose value is not its id refuses the view."""
    nodes = _ENTITY_NODES | {"Debt": SpannerNode("Other", None, ("Class",))}
    edges = [
        ("Var", "typeOf", "StatisticalVariable", "dc/p1"),
        ("Var", "populationType", "Debt", "dc/p1"),
    ]

    with pytest.raises(ViewRefused) as refused:
        _origin(edges, nodes)

    assert isinstance(refused.value.__cause__, ArcTablesError)
    assert refused.value.__cause__.subject == "Debt"


def _origin(
    edges: list[tuple[str, str, str, str]], nodes: Mapping[str, SpannerNode]
) -> ReleaseOrigin:
    """The origin view of `edges` over `nodes`, every subject observed, and an empty authored
    row for each end `nodes` lacks."""
    ends = {end for subject, _, target, _ in edges for end in (subject, target)}
    empty = SpannerNode(None, None, ())
    rows = [(end, nodes.get(end, empty), end not in nodes) for end in sorted(ends)]
    return origin_view(
        series=pa.table({"variable_measured": sorted({edge[0] for edge in edges})}),
        edges=pa.table(
            dict(
                zip(
                    ("subject_id", "predicate", "object_id", "provenance"),
                    map(list, zip(*edges, strict=True)),
                    strict=True,
                )
            )
        ),
        nodes=pa.table(
            {
                "subject_id": [end for end, _, _ in rows],
                "name": pa.array([node.name for _, node, _ in rows], pa.string()),
                "types": pa.array(
                    [list(node.types) or None for _, node, _ in rows], pa.list_(pa.string())
                ),
                "value": pa.array([node.value for _, node, _ in rows], pa.string()),
                "authored": [authored for _, _, authored in rows],
            }
        ),
    )


def test_a_release_declaring_no_variable_has_an_empty_origin_view(tmp_path: Path) -> None:
    manifest = build_test_release(tmp_path.as_uri(), tables=sample_tables())

    origin = release_origin(_open(tmp_path, manifest.release_id))

    assert origin.arcs == {}
    assert origin.families == {}


def test_a_release_without_a_view_part_refuses_the_view(tmp_path: Path) -> None:
    manifest = build_fixture_index_release(tmp_path.as_uri())
    release = _open(tmp_path, manifest.release_id)

    with pytest.raises(ViewRefused, match="no series part"):
        release_coverage_index(release)
    with pytest.raises(ViewRefused, match="no series part"):
        release_origin(release)
    stripped = dataclasses.replace(release, blobs={})
    with pytest.raises(ViewRefused, match="no code_index_blocks part"):
        release_code_indexes(stripped)
    with pytest.raises(ViewRefused, match="no entities part"):
        release_entities(release)


def test_an_origin_release_answers_its_variables_arcs_as_the_arc_tables_hold_them() -> None:
    """Typed targets, an untyped one and a literal, each variable's family summarised, and the
    release under an id of its own."""
    variables = {
        "Debt_Total": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable", "types": ["Class"]}]},
            "name": {"nodes": [{"value": "Total debt"}]},
            "populationType": {"nodes": [{"dcid": "Debt", "name": "Debt", "types": ["Class"]}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        },
        "Debt_Gov": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable", "types": ["Class"]}]},
            "populationType": {"nodes": [{"dcid": "Debt", "name": "Debt", "types": ["Class"]}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "debtor": {"nodes": [{"dcid": "Government", "types": ["DebtorType"]}]},
            "constraintProperties": {"nodes": [{"dcid": "debtor", "types": ["Property"]}]},
        },
    }
    builder = ArcTablesBuilder()
    for variable, arcs in variables.items():
        builder.add("dfo", variable, arcs)
    held = builder.table("dfo")

    release = origin_release(variables)

    assert release.origin.arcs == held
    assert release.origin.families == summarise_table(held)
    assert release.release_id != current_release().release_id
    assert release.served


def test_a_surface_built_while_serving_a_release_binds_it_and_the_session_s_after() -> None:
    session = current_release()
    release = release_at_revision("serving-test")

    with serving_release(release):
        inside = presentation_surface(revision_store=object(), frame_store=object())
    outside = presentation_surface(revision_store=object(), frame_store=object())

    for surface, served in ((inside, release), (outside, session)):
        assert surface.request_scope is not None
        with surface.request_scope():
            assert current_release() is served


def _moved(name: str) -> dict[str, object]:
    """Manifest changes giving the bound release's part `name` another hash, or adding it as a
    JSON part of the DFO layer where the release holds none."""
    parts = current_release().manifest.parts
    if not any(ref.name == name for ref in parts):
        added = PartRef(
            name=name,
            layer=DFO,
            sha256="e" * 64,
            bytes=2,
            rows=None,
            columns=(),
            source="test",
            produced_by_execution="execution",
            suffix=".json",
        )
        return {"parts": (*parts, added)}
    return {
        "parts": tuple(
            dataclasses.replace(ref, sha256="f" * 64) if ref.name == name else ref for ref in parts
        )
    }


def _source_revisions_added() -> dict[str, object]:
    """Manifest changes adding a `source_revisions` part, which digests the platform parts."""
    added = PartRef(
        name=SOURCE_REVISIONS_PART,
        layer=PLATFORM,
        sha256="a" * 64,
        bytes=2,
        rows=None,
        columns=(),
        source="test",
        produced_by_execution="execution",
        suffix=".json",
    )
    return {"parts": (*current_release().manifest.parts, added)}


def _role_axes_moved() -> dict[str, object]:
    declarations = json.loads(current_release().loaded.blobs[DECLARATIONS_PART])
    role, axis = next(iter(sorted(declarations["role_axes"].items())))
    declarations["role_axes"][role] = "destination" if axis != "destination" else "origin"
    return {"blobs": {DECLARATIONS_PART: json.dumps(declarations).encode()}}


def _declarations_text_moved() -> dict[str, object]:
    declarations = json.loads(current_release().loaded.blobs[DECLARATIONS_PART])
    declarations["unread_by_a_mint"] = True
    return {
        "blobs": {DECLARATIONS_PART: json.dumps(declarations).encode()},
        "declarations_hash": "d" * 64,
        **_moved(DECLARATIONS_PART),
    }


@pytest.mark.parametrize(
    ("changes", "moves"),
    [
        pytest.param(lambda: {"dc_serving_revision": "revision-2"}, False, id="serving-revision"),
        pytest.param(lambda: {"builder_code_hash": "c" * 64}, False, id="builder"),
        pytest.param(_declarations_text_moved, False, id="declarations-text"),
        pytest.param(lambda: _moved("base_parties"), False, id="base-parties"),
        pytest.param(_source_revisions_added, False, id="source-revisions"),
        pytest.param(lambda: {"import_execution_id": "execution-2"}, True, id="import"),
        pytest.param(lambda: _moved("series"), True, id="platform-part"),
        pytest.param(lambda: _moved(CODE_INDEX_PART), True, id="code-index"),
        pytest.param(_role_axes_moved, True, id="role-axes"),
        pytest.param(
            lambda: {"read_timestamp": "2031-01-01T00:00:00+00:00"}, True, id="build-year"
        ),
    ],
)
def test_the_import_key_moves_with_what_a_mint_reads_alone(changes, moves):
    bound = current_release()

    changed = release_with(**changes())

    assert (changed.imported_data != bound.imported_data) is moves


_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"
_IATI = "dataset/InternationalAidTransparencyInitiative"
_IATI_MEMBER = "provenance/IATICanadaGlobalAffairsCanada"
_IATI_MEMBERS = (
    "AfricanDevelopmentBank",
    "BelgianDevelopmentCooperation",
    "CanadaGlobalAffairsCanada",
    "EuropeanInvestmentBank",
    "IrelandDepartmentOfForeignAffairs",
    "SwedenThroughSwedishInternationalDevelopmentCooperationAgency",
    "UKForeignCommonwealthAndDevelopmentOffice",
    "UnitedNationsHighCommissionerForRefugees",
    "UnitedNationsPopulationFund",
    "UnitedNationsReliefAndWorksAgencyForPalestineRefugeesInTheNearEast",
)
_RECORDED = {
    _CRS: "sha256:crs-1",
    _DAC1: "sha256:dac1-1",
    **{f"provenance/IATI{name}": "sha256:iati-1" for name in _IATI_MEMBERS},
}


def _recorded(revisions: dict[str, str], **manifest_changes: object) -> Release:
    """The bound release carrying `revisions` as its `source_revisions` part."""
    document = json.dumps({"revisions": revisions}).encode()
    return release_with(blobs={SOURCE_REVISIONS_PART: document}, **manifest_changes)


@pytest.mark.parametrize(
    ("source", "changes", "moves"),
    [
        pytest.param(_CRS, {"revisions": {_DAC1: "sha256:dac1-2"}}, False, id="another"),
        pytest.param(_CRS, {"revisions": {_CRS: "sha256:crs-2"}}, True, id="its-own"),
        pytest.param(_IATI, {"revisions": {_IATI_MEMBER: "sha256:iati-2"}}, True, id="a-member"),
        pytest.param(_CRS, {"read_timestamp": "2031-01-01T00:00:00+00:00"}, True, id="build-year"),
    ],
)
def test_a_source_revision_moves_with_its_own_provenances_and_the_view_inputs(
    source, changes, moves
):
    before = _recorded(_RECORDED).source_revision(source)

    revisions = {**_RECORDED, **changes.pop("revisions", {})}
    after = _recorded(revisions, **changes).source_revision(source)

    assert (after != before) is moves


def test_a_dataset_member_has_its_dataset_s_revision():
    recorded = _recorded(_RECORDED)

    assert recorded.source_revision(_IATI_MEMBER) == recorded.source_revision(_IATI)


def test_a_release_without_source_revisions_gives_every_source_its_imported_data():
    bound = current_release()
    recorded = _recorded(_RECORDED)

    assert bound.source_revisions is None
    assert bound.source_revision(_CRS) == bound.source_revision(_IATI) == bound.imported_data
    assert recorded.source_revision(_CRS) not in {bound.imported_data, recorded.imported_data}


def test_a_source_with_a_member_the_part_does_not_list_has_its_imported_data():
    """A missing member would leave the digest moving only with the view inputs, so the source
    falls back to the revision every import moves."""
    complete = _recorded(_RECORDED)
    missing = _recorded({key: value for key, value in _RECORDED.items() if key != _IATI_MEMBER})

    assert missing.source_revision(_IATI) == missing.imported_data
    assert missing.source_revision(_CRS) == complete.source_revision(_CRS)


@pytest.mark.parametrize(
    "document", [b"[]", b"{}", b'{"revisions": {"dc/a": 1}}', b"not json"], ids=str
)
def test_a_malformed_source_revisions_part_is_refused(document):
    with pytest.raises(ViewRefused, match=SOURCE_REVISIONS_PART):
        release_with(blobs={SOURCE_REVISIONS_PART: document}).source_revision(_CRS)
