"""Tests response assembly, echo handling, candidate ordering, and same-shape merges."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.parts.envelope import (
    QueryEcho,
    Warning,
)
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedPart,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    NoDataPart,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
)
from dfo_apis.search.render.parts.no_data import UnlistedPopulation
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine import conjoin
from search.engine.conjoin import BINDING_FOLDED, assemble_region
from search.engine.envelope import now_ms
from search.engine.region.result import (
    AmbiguousEntity,
    AmbiguousEntityCandidate,
    RegionResult,
    RoleNotAdmittedEntity,
)
from search.engine.same_shape import collapse_same_shape
from tests.apis.search.support._builders import conjoin_spec as _spec
from tests.apis.search.support._conjoin_fixtures import (
    ECON_SHAPE,
    PERSON_SHAPE,
    combine_regions,
    region_result,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# echo kwarg passthrough
# ---------------------------------------------------------------------------


def _assemble_kwargs(region: RegionResult, **overrides):
    """Minimal keyword args for assemble_region / combine_regions."""
    return {
        "query": "test query",
        "extra_warnings": [],
        "start_ms": now_ms(),
        "engine_build": "test",
        "max_candidates": 10,
    } | overrides


def _resubmit_echo(variable_text: str = "aid to ethiopia") -> QueryEcho:
    return QueryEcho(
        entry_path="dataset_resubmit",
        raw_query=None,
        normalized_query=None,
        extract_skipped=True,
    )


def test_assemble_region_default_echo_uses_raw_text():
    """Without an explicit echo, assemble_region builds entry_path='raw_text'."""
    spec = _spec(PERSON_SHAPE, "any")
    region = region_result(spec, "population")
    response = assemble_region(region, **_assemble_kwargs(region))
    assert response.query_echo.entry_path == "raw_text"
    assert response.query_echo.extract_skipped is False


@pytest.mark.parametrize("assemble", ["one", "many"])
def test_the_envelope_total_covers_building_the_parts(monkeypatch, assemble):
    """The request's total is stamped once its parts are built, so it covers their
    assembly."""
    clock = [0]
    monkeypatch.setattr(conjoin, "now_ms", lambda: clock[0])
    build_part = conjoin._build_part

    def slow_build_part(*args, **kwargs):
        clock[0] += 250
        return build_part(*args, **kwargs)

    monkeypatch.setattr(conjoin, "_build_part", slow_build_part)
    region = region_result(_spec(PERSON_SHAPE, "any"), "population")
    kwargs = _assemble_kwargs(region, start_ms=0)

    if assemble == "one":
        response = assemble_region(region, **kwargs)
    else:
        response, _effective = combine_regions([region], identity_version="spec1", **kwargs)

    assert response.diagnostics.timing_ms is not None
    assert response.diagnostics.timing_ms.total == 250


def test_assemble_region_supplied_echo_used_verbatim():
    """When echo is supplied, assemble_region uses it verbatim (entry_path preserved)."""
    spec = _spec(PERSON_SHAPE, "any")
    region = region_result(spec, "aid to ethiopia")
    supplied = _resubmit_echo("aid to ethiopia")
    response = assemble_region(region, echo=supplied, **_assemble_kwargs(region))
    assert response.query_echo.entry_path == "dataset_resubmit"
    assert response.query_echo.extract_skipped is True
    assert response.query_echo.raw_query is None


def test_a_parts_total_leaves_out_the_stages_nested_inside_shape():
    """`shape` spans its `shape_*` stages, so the part's total sums only the top-level
    steps, and the shared `extract` step stays on the envelope."""
    stages = {
        "shape_arcs": 30,
        "shape_probe": 20,
        "shape_labels": 5,
        "shape_groups": 10,
        "shape_admission": 25,
    }
    timing = {"extract": 50, "recall": 10, "shape": 100, **stages, "bind": 7}
    region = dataclasses.replace(
        region_result(_spec(PERSON_SHAPE, "any"), "population"), timing_by_step=timing
    )

    part = assemble_region(region, **_assemble_kwargs(region)).parts[0]

    assert part.timing_ms is not None
    assert part.timing_ms.total == 10 + 100 + 7
    assert part.timing_ms.by_step == {"recall": 10, "shape": 100, **stages, "bind": 7}


def test_assemble_region_candidates_keep_the_status_rules_order():
    """A candidates region states the elected reading first and its rivals in menu order,
    and assembly keeps that order whatever the retrieval scores, as `intent_rank`."""
    spec_a = _spec(PERSON_SHAPE, "any", sv_dcid="sv_a")
    spec_b = _spec(ECON_SHAPE, "any", sv_dcid="sv_b")
    spec_c = _spec(PERSON_SHAPE, "other", sv_dcid="sv_c")

    region = RegionResult(
        variable_text="test variable",
        status="candidates",
        specs=(spec_b, spec_c, spec_a),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
    )

    response = assemble_region(region, **_assemble_kwargs(region))
    part = response.parts[0]
    assert isinstance(part, CandidatesPart)
    assert [s.spec_id for s in part.candidates.specs] == [
        spec_b.spec_id,
        spec_c.spec_id,
        spec_a.spec_id,
    ]
    assert part.candidates.ordering == "intent_rank"


def test_combine_regions_default_echo_uses_raw_text():
    """Without an explicit echo, combine_regions builds entry_path='raw_text'."""
    spec_a = _spec(PERSON_SHAPE, "any", sv_dcid="sv_a")
    spec_b = _spec(ECON_SHAPE, "any", sv_dcid="sv_b")
    regions = [
        region_result(spec_a, "population", earliest_index=0),
        region_result(spec_b, "GDP", earliest_index=1),
    ]
    response, _effective = combine_regions(
        regions,
        identity_version="spec1",
        query="population and GDP",
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
    )
    assert response.query_echo.entry_path == "raw_text"


def test_combine_regions_no_data_part_carries_gate_and_alternate_match():
    """The first no_data part keeps its gate and alternate match when a second part is combined."""
    alternate = _spec(ECON_SHAPE, "any", sv_dcid="sdg/SH_HIV_INCD")
    regions = [
        region_result(
            _spec(PERSON_SHAPE, "any", sv_dcid="sv_a"),
            "population",
            status="no_data",
            no_data_reason="no_matching_slice",
            earliest_index=0,
            gate="only_alternate_has_data",
            alternate_match=alternate,
        ),
        region_result(
            _spec(ECON_SHAPE, "any", sv_dcid="sv_b"),
            "GDP",
            status="no_data",
            no_data_reason="no_observations",
            earliest_index=1,
        ),
    ]

    response, _effective = combine_regions(
        regions,
        identity_version="spec1",
        query="population and GDP",
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
    )

    first = response.parts[0]
    assert first.status == "no_data"
    assert first.no_data.gate == "only_alternate_has_data"
    assert first.no_data.alternate_match is not None
    assert first.no_data.alternate_match.spec_id == alternate.spec_id


def _entity_terms_part(region: RegionResult) -> NoDataPart:
    response = assemble_region(region, **_assemble_kwargs(region))
    part = response.parts[0]
    assert isinstance(part, NoDataPart)
    return part


def test_assemble_region_threads_every_unresolved_entity_term():
    region = RegionResult(
        variable_text="population",
        status="no_data",
        specs=(),
        no_data_reason="entity_not_resolved",
        warnings=(),
        timing_by_step={},
        unresolved_entity_names=("Atlantis", "El Dorado"),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == ["Atlantis", "El Dorado"]
    assert part.rendered_sentence == (
        'Could not use "Atlantis" and "El Dorado" as places for this query. '
        "Try a different place name."
    )


_KEN = "country/KEN"


def test_assemble_region_entity_not_resolved_keeps_ambiguous_candidates_off_the_wire():
    """The entity check names an ambiguous entity with its candidates whatever reason it
    elects. The wire carries candidates only on entity_ambiguous, the one reason whose part
    a client can post back with a candidate pinned."""
    region = RegionResult(
        variable_text="population",
        status="no_data",
        specs=(),
        no_data_reason="entity_not_resolved",
        warnings=(),
        timing_by_step={},
        unresolved_entity_names=("Congo", "Atlantis"),
        parsed_form=ParsedPart(
            variable_text="population",
            entities=[ParsedEntity(text="Congo"), ParsedEntity(text="Atlantis")],
        ),
        ambiguous_entities=(
            AmbiguousEntity(
                text="Congo",
                candidates=(
                    AmbiguousEntityCandidate(
                        dcid="country/COD", name="Congo [DRC]", kind="Country"
                    ),
                    AmbiguousEntityCandidate(
                        dcid="country/COG", name="Congo [Republic]", kind="Country"
                    ),
                ),
            ),
        ),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == ["Congo", "Atlantis"]
    assert part.no_data.ambiguous_entities == []
    assert part.no_data.options == []


def test_assemble_region_threads_every_ambiguous_entity_term():
    """Guinea precedes Congo in query order but not alphabetically, so a
    sorted() regression in _no_data_entity_terms would reorder entity_terms
    and this assertion would catch it.
    """
    region = RegionResult(
        variable_text="population",
        status="no_data",
        specs=(),
        no_data_reason="entity_ambiguous",
        warnings=(),
        timing_by_step={},
        ambiguous_entities=(
            AmbiguousEntity(
                text="Guinea",
                candidates=(
                    AmbiguousEntityCandidate(dcid="country/GIN", name="Guinea", kind="Country"),
                ),
            ),
            AmbiguousEntity(
                text="Congo",
                candidates=(
                    AmbiguousEntityCandidate(
                        dcid="country/COD", name="Congo [DRC]", kind="Country"
                    ),
                    AmbiguousEntityCandidate(
                        dcid="country/COG", name="Congo [Republic]", kind="Country"
                    ),
                ),
            ),
        ),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == ["Guinea", "Congo"]
    assert part.rendered_sentence == (
        '"Guinea" and "Congo" match more than one entity: "Guinea", '
        '"Congo [DRC]", and "Congo [Republic]".'
    )


_DRC_NAME = "Democratic Republic of the Congo"
_ROC_NAME = "Republic of the Congo"


def _congo_to_congo(roles: tuple[RoleAxis | None, RoleAxis | None]) -> RegionResult:
    """An entity_ambiguous region of two names the request writes "Congo", the door giving
    each name the axis in `roles`."""
    return RegionResult(
        variable_text="aid",
        status="no_data",
        specs=(),
        no_data_reason="entity_ambiguous",
        warnings=(),
        timing_by_step={},
        entity_surfaces={_DRC_NAME: "Congo", _ROC_NAME: "Congo"},
        ambiguous_entities=tuple(
            AmbiguousEntity(
                text=name,
                candidates=(
                    AmbiguousEntityCandidate(dcid="country/COD", name=_DRC_NAME, kind="Country"),
                    AmbiguousEntityCandidate(dcid="country/COG", name=_ROC_NAME, kind="Country"),
                ),
                role=role,
            )
            for name, role in zip((_DRC_NAME, _ROC_NAME), roles, strict=True)
        ),
    )


@pytest.mark.parametrize(
    ("roles", "wordings"),
    [
        (("origin", "destination"), '"Congo" (from) and "Congo" (to)'),
        ((None, None), 'The first "Congo" and the second "Congo"'),
        (("origin", "origin"), 'The first "Congo" and the second "Congo"'),
    ],
    ids=["axis-words", "no-roles-by-order", "equal-roles-by-order"],
)
def test_one_wording_naming_two_groups_is_told_apart_in_the_message(roles, wordings):
    """Two groups both written "Congo" keep the one word in every term and slot, and the
    message and sentence tell them apart outside the quotes."""
    part = _entity_terms_part(_congo_to_congo(roles))

    expected = f'{wordings} each match more than one entity: "{_DRC_NAME}" and "{_ROC_NAME}".'
    assert part.no_data.entity_terms == ["Congo", "Congo"]
    assert part.no_data.message == expected
    assert part.rendered_sentence == expected
    assert [
        (token.text, token.entity_choice) for token in part.sentence_plan if token.kind == "slot"
    ] == [("Congo", 0), ("Congo", 1)]


def test_a_refused_role_quotes_the_requests_words_for_the_entity():
    """A role-not-admitted entity is named by its identity, and the refusal quotes the
    request's words for it, keying an unlisted population by those words too."""
    population = UnlistedPopulation(axis="origin", left_out=("private",))
    region = RegionResult(
        variable_text="aid",
        status="no_data",
        specs=(),
        no_data_reason="entity_role_not_admitted",
        warnings=(),
        timing_by_step={},
        entity_words={"DACOfficialDonors": "official donors"},
        role_not_admitted_entities=(
            RoleNotAdmittedEntity(
                text="DACOfficialDonors",
                dcid="DACOfficialDonors",
                graph_type=None,
                unlisted=population,
            ),
        ),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == ["official donors"]
    assert part.no_data.message == (
        '"official donors" cannot be listed donor by donor: every source of the "aid" data '
        'also holds private donors, which "official donors" leaves out. Ask for its total, '
        "or name the donors to list."
    )


_TWO_AMBIGUOUS = RegionResult(
    variable_text="ODA",
    status="no_data",
    specs=(),
    no_data_reason="entity_ambiguous",
    warnings=(),
    timing_by_step={},
    parsed_form=ParsedPart(
        variable_text="ODA",
        entities=[
            ParsedEntity(text="Korea", role_text="from"),
            ParsedEntity(text="Congo", role_text="to"),
            ParsedEntity(text="Kenya", role_text="to"),
        ],
    ),
    resolved_entity_dcids={"Kenya": "country/KEN"},
    ambiguous_entities=(
        AmbiguousEntity(
            text="Korea",
            candidates=(
                AmbiguousEntityCandidate(dcid="country/KOR", name="South Korea", kind="Country"),
                AmbiguousEntityCandidate(dcid="country/PRK", name="North Korea", kind="Country"),
            ),
            role="origin",
        ),
        AmbiguousEntity(
            text="Congo",
            candidates=(
                AmbiguousEntityCandidate(dcid="country/COD", name="Congo [DRC]", kind="Country"),
                AmbiguousEntityCandidate(
                    dcid="country/COG", name="Congo [Republic]", kind="Country"
                ),
            ),
            role="destination",
        ),
    ),
)


def test_each_option_pins_one_ambiguous_wording_and_leaves_the_other_bare():
    """Two ambiguous wordings give one option per wording and candidate, in query order.
    Each pins its wording and every entity that resolved to one node, and leaves the other
    wording unpinned for a second refusal."""
    part = _entity_terms_part(_TWO_AMBIGUOUS)

    def pins(option) -> list[tuple[str, str | None]]:
        return [(e.text, e.dcid) for e in option.data_query.parts[0].entities]

    assert [(o.mentions, o.label, pins(o)) for o in part.no_data.options] == [
        (["Korea"], "South Korea", [("Korea", "country/KOR"), ("Congo", None), ("Kenya", _KEN)]),
        (["Korea"], "North Korea", [("Korea", "country/PRK"), ("Congo", None), ("Kenya", _KEN)]),
        (["Congo"], "Congo [DRC]", [("Korea", None), ("Congo", "country/COD"), ("Kenya", _KEN)]),
        (
            ["Congo"],
            "Congo [Republic]",
            [("Korea", None), ("Congo", "country/COG"), ("Kenya", _KEN)],
        ),
    ]


@pytest.mark.parametrize(
    ("group_name", "group_option"),
    [
        ("European Union", [[ParsedEntity(text="European Union", members=True)]]),
        (None, []),
    ],
    ids=["named", "no-name-resolves-to-the-group-alone"],
)
def test_a_group_candidate_on_a_members_row_posts_the_group_name_without_a_pin(
    group_name, group_option
):
    """A pin on a group's own node cannot ask for its members, so the candidate's option
    posts the group's registered name with the members flag and no dcid. A group node with
    no name that resolves to its group alone has no option."""
    region = dataclasses.replace(
        _TWO_AMBIGUOUS,
        parsed_form=ParsedPart(
            variable_text="ODA", entities=[ParsedEntity(text="the Union", members=True)]
        ),
        resolved_entity_dcids={},
        ambiguous_entities=(
            AmbiguousEntity(
                text="the Union",
                candidates=(
                    AmbiguousEntityCandidate(
                        dcid="EuropeanUnion",
                        name="European Union",
                        kind="continental_union",
                        group_node=True,
                        group_name=group_name,
                    ),
                    AmbiguousEntityCandidate(dcid="africa", name="Africa", kind="continent"),
                ),
            ),
        ),
    )

    part = _entity_terms_part(region)

    assert [o.data_query.parts[0].entities for o in part.no_data.options] == [
        *group_option,
        [ParsedEntity(text="the Union", members=True, dcid="africa")],
    ]
    assert {tuple(o.mentions) for o in part.no_data.options} == {("the Union",)}


def test_an_option_the_parsed_door_would_refuse_is_not_offered():
    """The group candidate's option would post "Africa" asked for its members beside the
    row "Africa" asked as a whole, which the parsed door refuses, so only the continent's
    pin is offered."""
    region = dataclasses.replace(
        _TWO_AMBIGUOUS,
        parsed_form=ParsedPart(
            variable_text="ODA",
            entities=[ParsedEntity(text="the Union", members=True), ParsedEntity(text="Africa")],
        ),
        resolved_entity_dcids={},
        ambiguous_entities=(
            AmbiguousEntity(
                text="the Union",
                candidates=(
                    AmbiguousEntityCandidate(
                        dcid="AfricanUnion",
                        name="African Union",
                        kind="continental_union",
                        group_node=True,
                        group_name="Africa",
                    ),
                    AmbiguousEntityCandidate(dcid="africa", name="Africa", kind="continent"),
                ),
            ),
        ),
    )

    part = _entity_terms_part(region)

    assert [o.data_query.parts[0].entities for o in part.no_data.options] == [
        [ParsedEntity(text="the Union", members=True, dcid="africa"), ParsedEntity(text="Africa")]
    ]


def test_assemble_region_non_entity_reason_ignores_unresolved_entity_names():
    """C50b: entity_terms is empty for every no_data reason other than
    entity_not_resolved, entity_ambiguous, and entity_role_not_admitted, even
    when unresolved_entity_names is (spuriously) populated. This must go
    through assemble_region/build_no_data_part -- a bare NoData(...) never
    reaches _no_data_entity_terms, the function that decides this, and would
    pass vacuously.
    """
    region = RegionResult(
        variable_text="population",
        status="no_data",
        specs=(),
        no_data_reason="no_observations",
        warnings=(),
        timing_by_step={},
        unresolved_entity_names=("Atlantis", "El Dorado"),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == []


def test_assemble_region_threads_every_role_not_admitted_entity_term():
    region = RegionResult(
        variable_text="population",
        status="no_data",
        specs=(),
        no_data_reason="entity_role_not_admitted",
        warnings=(),
        timing_by_step={},
        role_not_admitted_entities=(
            RoleNotAdmittedEntity(
                text="African Development Bank", dcid="org/ADB", graph_type="Organization"
            ),
            RoleNotAdmittedEntity(text="World Bank", dcid="org/WB", graph_type="Organization"),
        ),
    )

    part = _entity_terms_part(region)

    assert part.no_data.entity_terms == ["African Development Bank", "World Bank"]
    assert part.rendered_sentence == (
        '"population" data is not reported for "African Development Bank" and "World Bank".'
    )


def test_combine_regions_supplied_echo_used_verbatim():
    """When echo is supplied, combine_regions uses it verbatim across all branches."""
    spec_a = _spec(PERSON_SHAPE, "any", sv_dcid="sv_a")
    spec_b = _spec(ECON_SHAPE, "any", sv_dcid="sv_b")
    regions = [
        region_result(spec_a, "population", earliest_index=0),
        region_result(spec_b, "GDP", earliest_index=1),
    ]
    supplied = _resubmit_echo("population and GDP")
    response, _effective = combine_regions(
        regions,
        identity_version="spec1",
        query="population and GDP",
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        echo=supplied,
    )
    assert response.query_echo.entry_path == "dataset_resubmit"
    assert response.query_echo.extract_skipped is True


def test_combine_regions_full_collapse_threads_echo():
    """A same-shape collapse reducing every part to one shared spec still
    threads the supplied echo through combine_regions' own per-part loop."""
    # Two regions with the same five-tuple collapse to one shared spec.
    spec_a = _spec(PERSON_SHAPE, "grants", sv_dcid="sv_grants")
    spec_b = _spec(PERSON_SHAPE, "loans", sv_dcid="sv_loans")
    regions = [
        region_result(spec_a, "grants", earliest_index=0),
        region_result(spec_b, "loans", earliest_index=1),
    ]
    supplied = _resubmit_echo("grants and loans")
    response, _effective = combine_regions(
        regions,
        identity_version="spec1",
        query="grants and loans",
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        echo=supplied,
    )
    assert response.query_echo.entry_path == "dataset_resubmit"
    assert response.query_echo.extract_skipped is True
    assert response.parts[0].spec.spec_id == response.parts[1].spec.spec_id
    assert BINDING_FOLDED not in [warning.code for warning in response.parts[0].warnings]
    assert BINDING_FOLDED in [warning.code for warning in response.parts[1].warnings]


@pytest.mark.parametrize("doubted", [(True, False), (False, True), (True, True)])
def test_each_doubted_part_of_a_merge_marks_the_merged_readings(doubted):
    """The merged chart shows both series, so the mark names neither."""
    regions = [
        dataclasses.replace(
            region_result(_spec(PERSON_SHAPE, name, sv_dcid=f"sv_{name}"), name, earliest_index=i),
            closest_only=closest_only,
        )
        for i, (name, closest_only) in enumerate(zip(("grants", "loans"), doubted, strict=True))
    ]
    response, _effective = combine_regions(
        regions, identity_version="spec1", **_assemble_kwargs(regions[0])
    )

    assert response.parts[0].spec.spec_id == response.parts[1].spec.spec_id
    said = [[d.text for d in p.departures if d.code == "closest_match"] for p in response.parts]
    assert said == [
        [f"You asked for {name}. These readings are the closest measures the data holds."] * mark
        for name, mark in zip(("grants", "loans"), doubted, strict=True)
    ]


# ---------------------------------------------------------------------------
# collapse_same_shape propagates value_kind from source binding
# ---------------------------------------------------------------------------


def test_collapse_same_shape_propagates_enum_value_kind():
    """Merged BindingSet carries value_kind from the source slot, not hardcoded 'entity'.

    _value_slot builds what-axis slots with value_kind='enum_value'. After collapse,
    the merged BindingSet values must also carry 'enum_value', not 'entity'.
    """
    spec_a = _spec(PERSON_SHAPE, "ValA")
    spec_b = _spec(PERSON_SHAPE, "ValB")
    r_a = region_result(spec_a, "var A", earliest_index=0)
    r_b = region_result(spec_b, "var B", earliest_index=1)

    effective, residual = collapse_same_shape([r_a, r_b], identity_version="spec1")

    assert len(effective) == 1
    assert residual == []
    merged_binding = effective[0].spec.resolved.slots[0].binding
    assert isinstance(merged_binding, BindingSet)
    # value_kind must come from the source slot (enum_value), not hardcoded entity
    for sv in merged_binding.values:
        assert sv.value_kind == "enum_value", (
            f"expected 'enum_value' from source binding, got {sv.value_kind!r}"
        )


def test_each_part_of_a_fold_states_its_own_departures(monkeypatch):
    """Two parts of one shape fold into one merged Spec ("aid for health and education").
    Its preview, a resubmit of the merged identity, used projected rates, so each part
    states `modelled_values`. The folded part lacks the dropped-filter departure that part
    0 raised, and holds the closest-match mark of its own doubt."""
    from typing import Any, cast

    from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
    from dfo_apis.search.models.spec.observations import (
        ObservationSeries,
        ObservationSeriesConversion,
        SeriesEntityRef,
        SeriesFacetRef,
        SeriesStatVarRef,
        SpecObservations,
    )
    from dfo_apis.search.render.facts.departure_fact import DepartureFact
    from dfo_apis.search.retrieval.units.departures import warning_key
    from dfo_data_tools.indexes.binding.catalogue import current_catalogue
    from search.engine.region import composite_answer
    from search.engine.region.composite_answer import ComponentReads

    dropped = Warning(code=QUERY_QUALIFIER_DROPPED, severity="info", message="malaria")
    dropped_fact = DepartureFact(code="measure_not_applied", binding_ref=None, asked="malaria")

    def _projected(spec_id: str) -> SpecObservations:
        conversion = ObservationSeriesConversion(
            recipe_id="recipe/Test",
            table_provenance=SeriesFacetRef(ref="provenance/TestRateTables"),
            exchange_rate_table_version="2026-01-01T00:00:00Z",
            fallback_count=0,
            projected_count=2,
        )
        return SpecObservations(
            series=[
                ObservationSeries(
                    stat_var=SeriesStatVarRef(ref=spec_id),
                    entities=[SeriesEntityRef(role="observationAbout", ref="country/KEN")],
                    points=[],
                    total_obs=0,
                    conversion=conversion,
                )
            ],
            total_obs=0,
            truncated=False,
        )

    def _previewed(value: str) -> Spec:
        spec = _spec(PERSON_SHAPE, value)
        observed = spec.resolved.model_copy(update={"observations": _projected(spec.spec_id)})
        return spec.model_copy(update={"resolved": observed})

    def _resubmit(*, inp: Any, **_clients: object) -> RegionResult:
        return region_result(_previewed("merged"), "merged")

    monkeypatch.setattr(composite_answer, "resolve_definition", _resubmit)
    reads = ComponentReads(
        identity_version="spec1",
        graph=cast(Any, None),
        sdmx=cast(Any, None),
        coverage=cast(Any, None),
        materialise_graph=None,
        materialise_sdmx=None,
        rate_cache=None,
        deadline=None,
        catalogue=current_catalogue(),
    )

    regions = [
        dataclasses.replace(
            region_result(_previewed("ValA"), "health", earliest_index=0),
            warnings=(dropped,),
            departure_facts={warning_key(dropped): dropped_fact},
        ),
        dataclasses.replace(
            region_result(_previewed("ValB"), "education", earliest_index=1),
            closest_only=True,
        ),
    ]
    response, _effective = combine_regions(
        regions,
        identity_version="spec1",
        **_assemble_kwargs(regions[0], preview_reads=reads, include_observations=True),
    )
    first, folded = response.parts
    assert first.spec.spec_id == folded.spec.spec_id, "the two parts must fold"
    assert [w.code for w in folded.warnings] == [BINDING_FOLDED]

    for part in response.parts:
        assert [d.text for d in part.departures if d.code == "modelled_values"] == [
            "Some of these values are modelled estimates."
        ]
    assert "measure_not_applied" in {d.code for d in first.departures}
    assert "measure_not_applied" not in {d.code for d in folded.departures}
    assert "closest_match" in {d.code for d in folded.departures}
