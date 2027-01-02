"""How the dataset a variable asks for reaches its candidate shapes, bindings, slots and sources."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.binding import bind as bind_module
from dfo_apis.search.binding.bind import (
    _build_universal_bind_prompt,
)
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values import bound_values as bound_values_module
from dfo_apis.search.families.values import measure_election, measure_families, walked_members
from dfo_apis.search.families.values.bound_values import (
    five_tuple_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    bound_source,
    shape_query,
    source_binding,
)
from dfo_apis.search.families.values.measure_families import (
    synthetic_shape_for_identity,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    bind_shared_values,
    canonical_pin_bindings,
    shape_invariants,
)
from dfo_apis.search.models.spec.spec_id import build_spec_identity, facets_member, mint_identity
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    GraphRef,
    ProvenanceRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityShapeSchema,
)
from dfo_apis.search.render.facts import pins as heading_pins_module
from dfo_apis.search.render.facts.pins import identity_pinned_properties
from dfo_apis.search.retrieval.materialise.results import NoDataDraft
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeSystemDeclaration,
    DatasetDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.indexes.code_index.views.members import (
    DatasetScope,
    canonical_identity,
    family_for_five_tuple,
    invariant_bindings,
)
from search.engine.region import candidates as candidates_module
from search.engine.region import phase_rank_bind as phase_rank_bind_module
from search.engine.region import source_choice as source_choice_module
from search.engine.region.named_source import with_named_source, without_dataset_drafts
from search.engine.region.phase_rank_bind import _dataset_candidates, _out_of_scope_records
from search.engine.region.place_context import empty_place_context
from search.engine.spec_build import build_slot, elected_sources, pair_slot_drafts
from tests.apis.search.support import _source_scopes as source_scopes_module
from tests.apis.search.support._builders import materialise_alternates
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._source_scopes import part_scope
from tests.data_tools.indexes.code_index.aid_identity import (
    AID_TYPE,
    CRS_PROVENANCE,
    IMPUTED_MULTILATERAL,
    IMPUTED_PROVENANCE,
    education_aid_identity,
    imputed_education_aid_identity,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_INDEX = get_index()
_COMMITMENTS = "FinancialObligation"


def _aid_family_shape(identity: dict | None = None) -> ShapeDraft:
    identity = identity if identity is not None else education_aid_identity()
    _, definition = mint_identity(identity)
    assert isinstance(definition.shape, IdentityShapeSchema)
    return dataclasses.replace(
        synthetic_shape_for_identity(definition.shape),
        sv_arc_facts_complete=False,
        slot_keys=tuple(
            SlotKeyDraft(axis="how", property_dcid=slot["property"], label=slot["property"])
            for slot in identity["slots"]
        ),
    )


def _imputed_family_shape() -> ShapeDraft:
    return _aid_family_shape(imputed_education_aid_identity())


def _population_shape() -> ShapeDraft:
    return dataclasses.replace(
        _aid_family_shape(), pop_type_dcid="Person", meas_prop_dcid="count", meas_qual_dcid=None
    )


def _commitments_shape() -> ShapeDraft:
    rows = [
        row
        for row in _INDEX.statvars
        if row.population_type == _COMMITMENTS
        and row.measurement_denominator is None
        and CRS_PROVENANCE in row.datasets
    ]
    first = rows[0]
    rows = [
        row
        for row in rows
        if (row.measured_property, row.stat_type, row.measurement_qualifier)
        == (first.measured_property, first.stat_type, first.measurement_qualifier)
    ]
    assert not any(IMPUTED_PROVENANCE in row.datasets for row in rows)
    return dataclasses.replace(
        _aid_family_shape(),
        pop_type_dcid=_COMMITMENTS,
        meas_prop_dcid=first.measured_property,
        stat_type_dcid=first.stat_type,
        meas_qual_dcid=first.measurement_qualifier,
        slot_keys=tuple(
            SlotKeyDraft(axis="how", property_dcid=prop, label=prop)
            for prop in sorted({prop for row in rows for prop in row.constraint_properties})
        ),
    )


def _naming(shape: ShapeDraft, source: str | None) -> ShapeDraft:
    return dataclasses.replace(shape, named_dataset=source)


def _purpose(code: str) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid="crsPurpose", kind="value", value_dcids=[code]
    )


def test_a_named_dataset_binds_the_source_the_family_query_reads():
    asked = with_named_source([], _naming(_aid_family_shape(), CRS_PROVENANCE))

    assert asked == [source_binding(CRS_PROVENANCE)]
    assert shape_query(_aid_family_shape(), asked, ()).source == CRS_PROVENANCE


def test_every_drafted_binding_on_the_source_is_removed():
    purpose = _purpose("CRSPurposeCode110")
    drafts = [purpose, source_binding("provenance/Other")]

    assert without_dataset_drafts(drafts) == [purpose]
    assert with_named_source(drafts, _naming(_aid_family_shape(), CRS_PROVENANCE)) == [
        purpose,
        source_binding(CRS_PROVENANCE),
    ]


def test_with_named_source_names_a_dataset_only_for_a_shape_it_publishes():
    drafted = source_binding("provenance/Other")

    assert with_named_source([drafted], _naming(_imputed_family_shape(), IMPUTED_PROVENANCE)) == [
        source_binding(IMPUTED_PROVENANCE)
    ]
    assert with_named_source([drafted], _naming(_imputed_family_shape(), None)) == []
    assert with_named_source([], _naming(_aid_family_shape(), IMPUTED_PROVENANCE)) == []
    assert with_named_source([], _naming(_commitments_shape(), CRS_PROVENANCE)) == [
        source_binding(CRS_PROVENANCE)
    ]
    assert with_named_source([], _naming(_population_shape(), CRS_PROVENANCE)) == []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            None,
            {"aid": None, "imputed": IMPUTED_PROVENANCE, "commitments": None, "population": None},
        ),
        (IMPUTED_PROVENANCE, {"imputed": IMPUTED_PROVENANCE}),
        (CRS_PROVENANCE, {"aid": CRS_PROVENANCE, "commitments": CRS_PROVENANCE}),
    ],
    ids=["unnamed", "opt-in-named", "default-named"],
)
def test_a_part_elects_from_the_shapes_of_the_dataset_it_names(source, kept):
    """A part naming no dataset keeps every recalled shape; one naming a dataset drops the others."""
    shapes = {
        "aid": _aid_family_shape(),
        "imputed": _imputed_family_shape(),
        "commitments": _commitments_shape(),
        "population": _population_shape(),
    }
    candidates = _dataset_candidates(list(shapes.values()), part_scope(source))

    # The stamped and named datasets enter equality.
    unstamped = [
        dataclasses.replace(shape, datasets=None, named_dataset=None) for shape in candidates
    ]
    assert [name for name, shape in shapes.items() if shape in unstamped] == list(kept)
    assert [shape.named_dataset for shape in candidates] == list(kept.values())


@pytest.mark.parametrize(
    ("bindings", "source"),
    [
        ([], None),
        ([source_binding(CRS_PROVENANCE)], CRS_PROVENANCE),
        ([SlotBindingDraft(axis="source", property_dcid=None, kind="unbound")], None),
        (
            [
                SlotBindingDraft(
                    axis="source",
                    property_dcid=None,
                    kind="set",
                    value_dcids=[CRS_PROVENANCE, IMPUTED_PROVENANCE],
                )
            ],
            None,
        ),
        ([source_binding(CRS_PROVENANCE), source_binding(IMPUTED_PROVENANCE)], None),
    ],
    ids=["none", "one-value", "unbound", "set", "two-values"],
)
def test_bound_source_reads_one_source_axis_value_binding(bindings, source):
    assert bound_source(bindings) == source
    assert shape_query(_aid_family_shape(), bindings, ()).source == source


def test_an_alternate_shape_is_materialised_under_the_dataset_its_shape_names(monkeypatch):
    """A candidate's bindings name the dataset its shape names (`ShapeDraft.named_dataset`),
    whatever the elected bindings name.
    """
    captured: list[list[SlotBindingDraft]] = []

    def _capture(shape, bindings, entities, **_kwargs):
        captured.append(list(bindings))
        return NoDataDraft(reason="no_observations")

    monkeypatch.setattr(candidates_module, "materialise", _capture)
    imputed, population = _dataset_candidates(
        [
            dataclasses.replace(_imputed_family_shape(), sv_arc_facts=_imputed_arcs()),
            dataclasses.replace(_population_shape(), sv_arc_facts=_aid_shape().sv_arc_facts),
        ],
        None,
    )

    materialise_alternates(
        [imputed, population],
        elected_bindings=[],
        elected_has_data=False,
        places=[empty_place_context(), empty_place_context()],
        named_place_dcids=(),
        graph=FakeGraph(nodes={}, detect={}, resolve={}, obs={}),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        date_request=None,
        coverage=empty_coverage_snapshot(),
    )

    assert [bound_source(bindings) for bindings in captured] == [IMPUTED_PROVENANCE, None]


def test_an_alternate_whose_bindings_hold_the_pins_mints_the_canonical_spec_id(monkeypatch):
    """An alternate's bindings keep the pins its table declares (`canonical_pin_bindings`), so it
    hashes to the canonical spec_id.
    """
    captured: list[list[SlotBindingDraft]] = []

    def _capture(shape, bindings, entities, **_kwargs):
        captured.append(list(bindings))
        return NoDataDraft(reason="no_observations")

    monkeypatch.setattr(candidates_module, "materialise", _capture)
    (imputed,) = _dataset_candidates(
        [dataclasses.replace(_imputed_family_shape(), sv_arc_facts=_imputed_arcs())], None
    )
    materialise_alternates(
        [imputed],
        elected_bindings=[],
        elected_has_data=False,
        places=[empty_place_context()],
        named_place_dcids=(),
        graph=FakeGraph(nodes={}, detect={}, resolve={}, obs={}),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        date_request=None,
        coverage=empty_coverage_snapshot(),
    )
    (bindings,) = captured
    member = next(iter(_imputed_arcs().values()))
    pins = {AID_TYPE: IMPUTED_MULTILATERAL, "crsTypeOfFlow": "CRSTypeOfFlow10"}
    assert {prop: member[prop]["nodes"][0]["dcid"] for prop in pins} == pins
    assert {
        b.property_dcid: b.value_dcids[0]
        for b in bindings
        if b.kind == "value" and b.property_dcid in pins
    } == pins

    slots = [
        build_slot(
            key,
            draft,
            [GraphRef(ref=value, label=value) for value in draft.value_dcids] if draft else [],
            property_ref=GraphRef(ref=key.property_dcid, label=key.property_dcid)
            if key.property_dcid is not None
            else None,
        )
        for key, draft in pair_slot_drafts((*imputed.slot_keys, _SOURCE_KEY), bindings)
    ]
    spec_id, identity = build_spec_identity(
        {
            "kind": "statvar_schema",
            "population_type": imputed.pop_type_dcid,
            "measured_property": imputed.meas_prop_dcid,
            "stat_type": imputed.stat_type_dcid,
            "measurement_qualifier": imputed.meas_qual_dcid,
        },
        slots,
        identity_version="spec1",
        open_roles=(),
    )

    document = identity.model_dump(mode="json", exclude_none=True)
    assert {
        slot["property"]: slot["binding"] for slot in document["slots"] if slot["property"] in pins
    } == {prop: {"state": "value", "ref": value} for prop, value in pins.items()}
    assert canonical_identity(_INDEX, document) == document
    for slot in document["slots"]:
        if slot["property"] in pins:
            slot["binding"] = {"state": "unbound"}
    assert mint_identity(document)[0] != spec_id
    assert mint_identity(canonical_identity(_INDEX, document))[0] == spec_id


_SOURCE_KEY = SlotKeyDraft(axis="source", property_dcid=None, label="data source")
_WHERE_KEY = SlotKeyDraft(axis="where", property_dcid=None, label="place")
_WHEN_KEY = SlotKeyDraft(axis="when", property_dcid=None, label="time window")


def test_a_source_binding_reaches_the_source_slot_alone():
    purpose = SlotBindingDraft(
        axis="how", property_dcid="crsPurpose", kind="value", value_dcids=["CRSPurposeCode110"]
    )
    place = SlotBindingDraft(
        axis="where", property_dcid=None, kind="value", value_dcids=["country/KEN"]
    )
    source = source_binding(CRS_PROVENANCE)

    pairs = pair_slot_drafts(
        (_PURPOSE_SLOT, _AID_TYPE_SLOT, _WHERE_KEY, _WHEN_KEY, _SOURCE_KEY),
        [purpose, place, source],
    )

    assert [draft for _key, draft in pairs] == [purpose, None, place, None, source]


def test_build_slot_binds_the_source_slot_to_the_dataset_its_draft_names():
    slot = build_slot(_SOURCE_KEY, source_binding(CRS_PROVENANCE), [])

    assert slot.binding.kind == "value"
    assert slot.binding.value.value_kind == "source"
    assert slot.binding.value.ref == GraphRef(
        ref=CRS_PROVENANCE, label=_INDEX.datasets[CRS_PROVENANCE].label
    )
    assert facets_member([slot]) == {"provenance": {"state": "value", "ref": CRS_PROVENANCE}}


@pytest.mark.parametrize(
    "draft",
    [
        None,
        SlotBindingDraft(axis="source", property_dcid=None, kind="unbound"),
        SlotBindingDraft(
            axis="source",
            property_dcid=None,
            kind="set",
            value_dcids=[CRS_PROVENANCE, IMPUTED_PROVENANCE],
        ),
    ],
    ids=["no-draft", "unbound", "set"],
)
def test_build_slot_leaves_the_source_slot_unbound_without_one_named_dataset(draft):
    assert build_slot(_SOURCE_KEY, draft, []).binding == BindingUnbound()


def _provenance(dcid: str) -> ProvenanceRef:
    return ProvenanceRef(ref=dcid, label=f"catalogue name of {dcid}")


@pytest.mark.parametrize(
    ("identity", "elected"),
    [
        (education_aid_identity(), CRS_PROVENANCE),
        (imputed_education_aid_identity(), IMPUTED_PROVENANCE),
        (imputed_education_aid_identity(source=IMPUTED_PROVENANCE), IMPUTED_PROVENANCE),
    ],
    ids=["crs", "imputed", "imputed-source-bound"],
)
def test_the_sources_of_an_index_family_are_its_elected_dataset_alone(identity: dict, elected: str):
    observed = [_provenance(CRS_PROVENANCE), _provenance(IMPUTED_PROVENANCE)]

    sources = elected_sources(observed, BaseIdentity.model_validate(identity))

    assert sources == [ProvenanceRef(ref=elected, label=_INDEX.datasets[elected].label)]


def test_an_answer_that_served_nothing_from_its_elected_dataset_names_no_source():
    sources = elected_sources(
        [_provenance(IMPUTED_PROVENANCE)], BaseIdentity.model_validate(education_aid_identity())
    )

    assert sources == []


def test_sources_pass_through_when_none_is_observed_or_the_index_elects_no_dataset():
    population = BaseIdentity.model_validate(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "Person",
                "measured_property": "count",
                "stat_type": "measuredValue",
            },
            "slots": [],
            "entities": {"observationAbout": ["country/KEN"]},
            "requested_window": {"kind": "all"},
        }
    )
    observed = [_provenance("provenance/A"), _provenance("provenance/B")]

    assert elected_sources(observed, population) == observed
    assert elected_sources([], BaseIdentity.model_validate(education_aid_identity())) == []


_PURPOSE_SLOT = SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="sector")
_AID_TYPE_SLOT = SlotKeyDraft(axis="how", property_dcid=AID_TYPE, label="aid type")


def _constraint_arcs(constraints: dict[str, str]) -> dict:
    return {
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in constraints]},
        **{prop: {"nodes": [{"dcid": value}]} for prop, value in constraints.items()},
    }


def _imputed_arcs() -> dict[str, dict]:
    education = _INDEX.descendants("CRSPurposeCode110")
    return {
        row.dcid: _constraint_arcs(dict(row.constraint_properties))
        for row in _INDEX.statvars
        if IMPUTED_PROVENANCE in row.datasets
        and row.constraint_properties.get("crsPurpose") in education
    }


def _aid_shape() -> ShapeDraft:
    return ShapeDraft(
        shape_id="aid",
        label="aid",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(_PURPOSE_SLOT, _AID_TYPE_SLOT),
        slot_taxonomy={
            "how:crsPurpose": ["CRSPurposeCode110"],
            f"how:{AID_TYPE}": [IMPUTED_MULTILATERAL],
        },
        sv_arc_facts={
            "sv_plain": _constraint_arcs({"crsPurpose": "CRSPurposeCode110"}),
            "sv_imputed": _constraint_arcs(
                {"crsPurpose": "CRSPurposeCode110", AID_TYPE: IMPUTED_MULTILATERAL}
            ),
        },
        representative_score=0.8,
    )


_WIDE = "provenance/Wide"
_OTHER = "provenance/Other"
_NARROW = "provenance/Narrow"
_ONLY = "provenance/Only"

_SHARED_FIVE_TUPLE = ("TestFlow", "amount")
_OWN_FIVE_TUPLE = ("TestFlow", "lineAmount")


def _publisher_row(
    dcid: str, constraints: dict[str, str], provenance: str, *, five_tuple=_SHARED_FIVE_TUPLE
) -> StatVarRow:
    population_type, measured_property = five_tuple
    return StatVarRow(
        dcid=dcid,
        population_type=population_type,
        measured_property=measured_property,
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=(),
        constraint_properties=constraints,
        datasets=(provenance,),
    )


def _publisher(
    provenance: str, *, rank: int, opt_in: bool, invariants: dict[str, str]
) -> DatasetDeclaration:
    return DatasetDeclaration(
        id=provenance,
        label=provenance,
        description="A test table.",
        opt_in=opt_in,
        absent_observation="zero",
        account="provider",
        rank=rank,
        invariants=invariants,
    )


def _code_system(code_system: str) -> CodeSystemDeclaration:
    return CodeSystemDeclaration(
        code_system=code_system,
        hierarchical=False,
        disjoint_from_children=False,
        summable=True,
        absent_reading="not_declared",
        plain_name=code_system,
    )


def _two_publisher_index() -> CodeIndex:
    """`_WIDE` and `_OTHER` serve by default and form one family; the opt-in `_NARROW` alone has
    `line`, so forms another; the opt-in `_ONLY` alone publishes its five-tuple.
    """
    rows = (
        _publisher_row("wide_a", {"basis": "G", "flow": "F1", "sector": "A"}, _WIDE),
        _publisher_row("wide_b", {"basis": "G", "flow": "F1", "sector": "B"}, _WIDE),
        _publisher_row("other_b", {"basis": "G", "flow": "F2", "sector": "B"}, _OTHER),
        _publisher_row("other_d", {"basis": "G", "flow": "F2", "sector": "D"}, _OTHER),
        _publisher_row(
            "narrow_a", {"basis": "G", "flow": "F1", "line": "L1", "sector": "A"}, _NARROW
        ),
        _publisher_row(
            "narrow_c", {"basis": "G", "flow": "F1", "line": "L1", "sector": "C"}, _NARROW
        ),
        _publisher_row("only_a", {"sector": "A"}, _ONLY, five_tuple=_OWN_FIVE_TUPLE),
    )
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test",
        ),
        declarations=tuple(_code_system(prop) for prop in ("basis", "flow", "line", "sector")),
        codes=(),
        statvars=rows,
        datasets=(
            _publisher(_WIDE, rank=0, opt_in=False, invariants={"basis": "G", "flow": "F1"}),
            _publisher(_OTHER, rank=1, opt_in=False, invariants={"basis": "G", "flow": "F2"}),
            _publisher(
                _NARROW,
                rank=2,
                opt_in=True,
                invariants={"basis": "G", "flow": "F1", "line": "L1"},
            ),
            _publisher(_ONLY, rank=3, opt_in=True, invariants={"sector": "A"}),
        ),
    )


@pytest.fixture
def two_publishers(monkeypatch) -> CodeIndex:
    index = _two_publisher_index()
    monkeypatch.setattr(bound_values_module, "get_index", lambda: index)
    monkeypatch.setattr(measure_election, "get_index", lambda: index)
    monkeypatch.setattr(measure_families, "get_index", lambda: index)
    monkeypatch.setattr(walked_members, "get_index", lambda: index)
    monkeypatch.setattr(phase_rank_bind_module, "get_index", lambda: index)
    monkeypatch.setattr(bind_module, "get_index", lambda: index)
    monkeypatch.setattr(heading_pins_module, "get_index", lambda: index)
    return index


def _publisher_shape(
    five_tuple: tuple[str, str] = _SHARED_FIVE_TUPLE,
    shape_id: str = "shared",
    datasets: tuple[str, ...] = (_WIDE, _OTHER),
) -> ShapeDraft:
    population_type, measured_property = five_tuple
    rows = [
        row
        for row in _two_publisher_index().statvars
        if (row.population_type, row.measured_property) == five_tuple
        and set(row.datasets) & set(datasets)
    ]
    props = sorted({prop for row in rows for prop in row.constraint_properties})
    return ShapeDraft(
        shape_id=shape_id,
        label=shape_id,
        pop_type_dcid=population_type,
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=tuple(SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in props),
        slot_taxonomy={
            f"how:{prop}": list(
                dict.fromkeys(
                    row.constraint_properties[prop]
                    for row in rows
                    if prop in row.constraint_properties
                )
            )
            for prop in props
        },
        slot_taxonomy_index_sourced=True,
        sv_arc_facts_complete=False,
    )


def _narrow_shape() -> ShapeDraft:
    return _publisher_shape(shape_id="narrow", datasets=(_NARROW,))


def _candidate(source: str | None) -> ShapeDraft:
    derived = _narrow_shape() if source == _NARROW else _publisher_shape()
    (shape,) = _dataset_candidates([derived], part_scope(source))
    return shape


def _sector(code: str) -> SlotBindingDraft:
    return _value("sector", code)


def _value(prop: str, code: str) -> SlotBindingDraft:
    return SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[code])


_BASE = "provenance/Base"
"""A provenance the code index declares no dataset for, as a base Data Commons source is."""


def _scope_excluding(*datasets: str) -> DatasetScope:
    return DatasetScope(
        allowed=frozenset({_WIDE, _OTHER, _NARROW, _ONLY, _BASE}) - set(datasets), named=False
    )


def _scope_naming(*provenances: str) -> DatasetScope:
    return DatasetScope(allowed=frozenset(provenances), named=True)


@pytest.mark.parametrize(
    ("scope", "kept", "datasets", "named"),
    [
        (
            None,
            ["shared", "narrow", "own", "unindexed"],
            [(_WIDE, _OTHER), (_NARROW,), (_ONLY,), ()],
            [None, _NARROW, _ONLY, None],
        ),
        (_scope_naming(_WIDE), ["shared"], [(_WIDE,)], [_WIDE]),
        (_scope_naming(_NARROW), ["narrow"], [(_NARROW,)], [_NARROW]),
        (_scope_naming(_ONLY), ["own"], [(_ONLY,)], [_ONLY]),
        (_scope_naming(_WIDE, _OTHER), ["shared"], [(_WIDE, _OTHER)], [None]),
        (_scope_naming(_BASE), ["unindexed"], [()], [None]),
        (
            _scope_excluding(_WIDE),
            ["shared", "narrow", "own", "unindexed"],
            [(_OTHER,), (_NARROW,), (_ONLY,), ()],
            [None, _NARROW, _ONLY, None],
        ),
        (
            _scope_excluding(_WIDE, _OTHER),
            ["narrow", "own", "unindexed"],
            [(_NARROW,), (_ONLY,), ()],
            [_NARROW, _ONLY, None],
        ),
        (
            _scope_excluding(_NARROW),
            ["shared", "own", "unindexed"],
            [(_WIDE, _OTHER), (_ONLY,), ()],
            [None, _ONLY, None],
        ),
    ],
    ids=[
        "unnamed",
        "named-default",
        "named-opt-in-on-shared",
        "named-opt-in-alone",
        "named-two-defaults",
        "named-base",
        "excluding-a-default",
        "excluding-every-default",
        "excluding-the-opt-in",
    ],
)
def test_a_part_keeps_the_shapes_its_datasets_publish_on_a_shared_five_tuple(
    two_publishers, scope, kept, datasets, named
):
    """A shape outside the index stays only where the scope allows an undeclared provenance.
    Excluding default publishers never opens the opt-in `_NARROW`.
    """
    shapes = [
        _publisher_shape(),
        _narrow_shape(),
        _publisher_shape(_OWN_FIVE_TUPLE, "own", datasets=(_ONLY,)),
        dataclasses.replace(_publisher_shape(), shape_id="unindexed", pop_type_dcid="Person"),
    ]

    candidates = _dataset_candidates(shapes, scope)

    assert [shape.shape_id for shape in candidates] == kept
    assert [shape.datasets for shape in candidates] == datasets
    assert [shape.named_dataset for shape in candidates] == named


@pytest.mark.parametrize(
    ("excluded", "kept"),
    [(CRS_PROVENANCE, True), (IMPUTED_PROVENANCE, False)],
    ids=["excluding-crs", "excluding-imputed"],
)
def test_imputed_multilateral_aid_excluding_the_crs_answers_from_the_imputed_table(excluded, kept):
    """Only the opt-in imputed table publishes the imputed five-tuple, so excluding the CRS keeps
    it.
    """
    scope = DatasetScope(allowed=frozenset(get_index().datasets) - {excluded}, named=False)
    imputed = dataclasses.replace(_imputed_family_shape(), sv_arc_facts=_imputed_arcs())

    candidates = _dataset_candidates([imputed], scope)

    assert [shape.named_dataset for shape in candidates] == ([IMPUTED_PROVENANCE] if kept else [])


def test_a_scope_leaving_no_shape_names_its_sources_and_the_opt_in_tables(monkeypatch):
    """Excluding `_WIDE` does not open the opt-in `_SIDE` of the same family."""
    side = "provenance/Side"
    index = CodeIndex(
        stamp=_two_publisher_index().stamp,
        declarations=(_code_system("basis"), _code_system("sector")),
        codes=(),
        statvars=(
            _publisher_row("wide", {"basis": "G", "sector": "A"}, _WIDE),
            _publisher_row("side", {"basis": "G", "sector": "B"}, side),
        ),
        datasets=(
            _publisher(_WIDE, rank=0, opt_in=False, invariants={}),
            _publisher(side, rank=1, opt_in=True, invariants={}),
        ),
    )
    for module in (
        bound_values_module,
        phase_rank_bind_module,
        source_choice_module,
        source_scopes_module,
    ):
        monkeypatch.setattr(module, "get_index", lambda: index)
    shape = _publisher_shape(datasets=(_WIDE,))
    scope = part_scope(excluded={_WIDE})
    assert scope.allowed == {side}

    assert _dataset_candidates([shape], scope) == []
    records = _out_of_scope_records([shape], scope)
    assert [record.text for record in records] == [_WIDE, side]
    assert [[ref.ref for ref in record.named] for record in records] == [[_WIDE], [side]]


_IDS = "provenance/WorldBankInternationalDebtStatistics"


@pytest.mark.parametrize(
    ("scope", "kept"),
    [
        (DatasetScope(allowed=frozenset({_IDS}), named=True), True),
        (DatasetScope(allowed=frozenset({CRS_PROVENANCE}), named=True), False),
        (DatasetScope(allowed=frozenset({CRS_PROVENANCE, "provenance/Base"}), named=False), False),
        (DatasetScope(allowed=frozenset({_IDS, "provenance/Base"}), named=False), True),
    ],
    ids=["named-ids", "named-crs", "excluding-ids", "excluding-crs"],
)
def test_a_listed_five_tuple_stays_where_a_listed_row_is_in_scope(scope, kept):
    """The fixture index lists IDS's debt positions without declaring a dataset for them
    (`CodeIndex.listed_statvars`).
    """
    position = dataclasses.replace(
        _aid_shape(),
        shape_id="position",
        pop_type_dcid="FinancialPosition",
        sv_arc_facts=None,
    )
    assert any(_IDS in row.datasets for row in get_index().listed_statvars)

    assert bool(_dataset_candidates([position], scope)) is kept


@pytest.mark.parametrize(
    ("source", "sectors", "lines", "members"),
    [
        (None, ["A", "B", "D"], None, {"wide_a", "wide_b", "other_b", "other_d"}),
        (_WIDE, ["A", "B"], None, {"wide_a", "wide_b"}),
        (_NARROW, ["A", "C"], ["L1"], {"narrow_a", "narrow_c"}),
    ],
    ids=["unnamed", "named-default", "named-opt-in"],
)
def test_the_bind_model_sees_the_codes_of_every_dataset_the_part_may_answer_from(
    two_publishers, source, sectors, lines, members
):
    """The slot keys stay the family's, while the vocabulary is that of the datasets the part may
    answer from.
    """
    shape = _candidate(source)
    taxonomy = shape.slot_taxonomy or {}

    assert taxonomy["how:sector"] == sectors
    assert taxonomy.get("how:line") == lines
    derived = _narrow_shape() if source == _NARROW else _publisher_shape()
    assert shape.slot_keys == derived.slot_keys
    held = five_tuple_member_facts(shape)[0]
    assert set(held) == members
    assert five_tuple_member_facts(shape)[0] is held


def test_a_named_and_an_unnamed_part_on_one_five_tuple_keep_their_own_vocabularies(
    two_publishers,
):
    """One derived shape kept by two parts must be two mapping keys."""
    derived = _publisher_shape()
    unnamed = _dataset_candidates([derived], None)[0]
    named = _dataset_candidates([derived], part_scope(_WIDE))[0]

    by_shape = {unnamed: unnamed.slot_taxonomy, named: named.slot_taxonomy}

    assert unnamed != named
    assert by_shape[unnamed] == {
        "how:basis": ["G"],
        "how:flow": ["F1", "F2"],
        "how:sector": ["A", "B", "D"],
    }
    assert by_shape[named] == {
        "how:basis": ["G"],
        "how:flow": ["F1"],
        "how:sector": ["A", "B"],
    }


@pytest.mark.parametrize(
    ("source", "pins"),
    [
        (None, {}),
        (_WIDE, {"basis": "G", "flow": "F1"}),
        (_NARROW, {"basis": "G", "flow": "F1", "line": "L1"}),
    ],
    ids=["unnamed", "named-default", "named-opt-in"],
)
def test_the_bind_prompt_withholds_the_pins_every_dataset_of_the_part_holds(
    two_publishers, source, pins
):
    """`_WIDE` and `_OTHER` pin `flow` to different values, so an unnamed part withholds only
    `basis`.
    """
    shape = _candidate(source)
    props = {slot.property_dcid for slot in shape.slot_keys}

    prompt = _build_universal_bind_prompt("aid", [shape])

    assert shape_invariants(shape) == pins
    assert {
        prop for prop in ("basis", "flow", "line", "sector") if f"property_dcid={prop} " in prompt
    } == props - pins.keys()
    assert bind_shared_values(shape, []) == ([], [])


@pytest.mark.parametrize(
    ("source", "sector", "elected", "pins"),
    [
        (None, "B", _WIDE, {"basis": "G", "flow": "F1"}),
        (None, "D", _OTHER, {"basis": "G", "flow": "F2"}),
        (None, "C", None, {}),
        (_NARROW, "A", _NARROW, {"basis": "G", "flow": "F1", "line": "L1"}),
    ],
    ids=["rank", "only-other", "only-opt-in", "named"],
)
@pytest.mark.parametrize("model_binds", [True, False], ids=["drafted", "open"])
def test_the_identity_binds_the_invariants_only_of_the_dataset_its_part_names(
    two_publishers, source, sector, elected, pins, model_binds
):
    """A part naming no dataset keeps open invariants open, since a later export may elect another."""
    shape = _candidate(source)
    named = [source_binding(source)] if source else []
    pinned = [_value(prop, code) for prop, code in pins.items()]
    drafted = [_sector(sector), *(pinned if model_binds else []), *named]
    role_keys = RoleKeys(bound=frozenset({"observationAbout"}))

    bindings = canonical_pin_bindings(shape, drafted, role_keys)
    query = shape_query(shape, bindings, role_keys.bound)

    assert {
        b.property_dcid: b.value_dcids[0]
        for b in bindings
        if b.kind == "value" and b.property_dcid is not None
    } == {"sector": sector, **(pins if model_binds or source else {})}
    assert canonical_pin_bindings(shape, bindings, role_keys) == bindings
    assert family_for_five_tuple(two_publishers, query).provenance == elected
    assert family_for_five_tuple(two_publishers, query) == family_for_five_tuple(
        two_publishers, shape_query(shape, [_sector(sector), *pinned, *named], role_keys.bound)
    )
    assert invariant_bindings(two_publishers, query) == {}


@pytest.mark.parametrize(
    ("slots", "source", "pinned"),
    [
        ({"sector": "D"}, None, {"basis", "flow"}),
        ({"sector": "A"}, _NARROW, {"basis", "flow", "line"}),
        ({"sector": "C"}, None, {"basis"}),
    ],
    ids=["elected-other", "named", "none-elected"],
)
def test_an_identity_states_the_pins_of_its_elected_dataset(two_publishers, slots, source, pinned):
    identity: dict = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "TestFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
        },
        "slots": [
            {
                "property": prop,
                "binding": (
                    {"state": "value", "ref": slots[prop]}
                    if prop in slots
                    else {"state": "unbound"}
                ),
            }
            for prop in (
                ("basis", "flow", "line", "sector")
                if source == _NARROW
                else ("basis", "flow", "sector")
            )
        ],
        "entities": {"observationAbout": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    if source is not None:
        identity["facets"] = {"provenance": {"state": "value", "ref": source}}

    assert identity_pinned_properties(mint_identity(identity)[1]) == pinned


@pytest.mark.parametrize(
    ("source", "named"), [(_NARROW, False), (_OTHER, True), (_ONLY, False), (None, False)]
)
def test_with_named_source_names_any_dataset_publishing_the_shapes_family(
    two_publishers, source, named
):
    assert with_named_source([], _naming(_publisher_shape(), source)) == (
        [source_binding(source)] if named and source else []
    )
