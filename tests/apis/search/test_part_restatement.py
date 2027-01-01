"""Test per-part restatements across all statuses and both input doors (#593).

Round trips preserve identity entities, requested windows, and spec IDs; folded
parts retain their own restatements.
"""

from __future__ import annotations

import json

import httpx
import pytest

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    EntityRefs,
    Unsupported,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleDirectional,
    EntityRoleSubject,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.conjoin import BINDING_FOLDED, assemble_region
from search.engine.entry.interpreted import finished_region
from search.engine.entry.parsed import interpret_parts
from search.engine.envelope import now_ms
from search.engine.fanout import _unanswered_leg
from search.engine.region.result import RegionResult
from tests.apis.search.support._builders import conjoin_spec as _spec
from tests.apis.search.support._builders import shape_five_tuple as _shape
from tests.apis.search.support._conjoin_fixtures import combine_regions
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    csv_header,
    csv_row,
    make_request,
    materialise_double_from_obs,
    offline_resolve,
)
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.fixtures import FakeGraph, _load_json

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PERSON_SHAPE = _shape("Person", "count")

_SDMX_CSV_CONTENT_TYPE = "application/vnd.sdmx.data+csv;version=2.0.0"
_RECIPE = "ConversionRecipeDAC"
_EUR_SOURCE_PROVENANCE = "dc/base/FertilityEurSource"


def _sdmx_with_rate_anchor(obs: dict) -> MaterialiseSdmxClient:
    """Serve fixture observations and an exchange-rate table holding only `CurrencyUSD`.

    Omit the EUR rate so conversion raises `RateCoverageGapError`.
    """
    bodies: dict[str, str] = {}
    for key, facet_dicts in obs.items():
        sv, entity = key.split("|", 1)
        body = bodies.get(sv, csv_header(["observationAbout"]))
        for i, facet_dict in enumerate(facet_dicts):
            fixture = ObsFacetFixture(
                facet_id=facet_dict.get("facetId") or f"f{i}",
                unit=facet_dict.get("unit"),
                provenance_id=facet_dict.get("provenanceId"),
            )
            body += csv_row(
                stat_var=sv,
                role_dcids=[entity],
                fixture=fixture,
                date_str=facet_dict["dates"][0],
                value=facet_dict["values"][0],
            )
        bodies[sv] = body

    def observations(request: httpx.Request) -> httpx.Response:
        sv = request.url.params.get("c[variableMeasured]", "")
        body = bodies.get(sv, csv_header(["observationAbout"]))
        return httpx.Response(200, text=body, headers={"content-type": _SDMX_CSV_CONTENT_TYPE})

    server = RateTableServer(
        recipe_table_bodies(_RECIPE, rates={"CurrencyUSD": {2020: 1.0}}),
        fallback=observations,
    )
    return server.client(base_url=MATERIALISE_BASE_URL)


def _gr(dcid: str) -> GraphRef:
    return GraphRef(ref=dcid, label=dcid)


def _subject_entity(dcid: str) -> Entity:
    return Entity(ref=_gr(dcid), role=EntityRoleSubject())


def _directional_entity(dcid: str, axis: str) -> Entity:
    return Entity(ref=_gr(dcid), role=EntityRoleDirectional(role=_gr("recipient"), axis=axis))


# ---------------------------------------------------------------------------
# Part construction: restatement reaches every status, and survives folding
# as the ORIGINAL part's own value, never the representative's.
# ---------------------------------------------------------------------------


def _rr(
    variable_text: str,
    status: str,
    spec=None,
    *,
    restatement: ParsedPart | None = None,
    earliest_index: int = 0,
    no_data_reason: str | None = None,
    extra_specs: tuple = (),
    unsupported: Unsupported | None = None,
    entity_refs: dict[str, tuple[str, ...]] | None = None,
) -> RegionResult:
    if status == "definite":
        specs: tuple = (spec,)
    elif status == "candidates":
        specs = (spec, *extra_specs)
    else:
        specs = ()
    return RegionResult(
        variable_text=variable_text,
        status=status,
        specs=specs,
        no_data_reason=no_data_reason,
        warnings=(),
        timing_by_step={},
        earliest_index=earliest_index,
        restatement=restatement,
        unsupported=unsupported,
        entity_refs=entity_refs or {},
    )


def _assemble(region: RegionResult):
    return assemble_region(
        region,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
    )


class TestPartCarriesRestatementOnEveryStatus:
    def test_definite_part(self):
        restatement = ParsedPart(variable_text="GDP", entities=[ParsedEntity(text="Brazil")])
        spec = _spec(_PERSON_SHAPE, "Val", sv_dcid="sv")
        response = _assemble(_rr("GDP", "definite", spec, restatement=restatement))
        assert response.parts[0].restatement == restatement

    def test_no_data_part(self):
        # This part has no Spec to derive its restatement from.
        restatement = ParsedPart(variable_text="GDP", entities=[ParsedEntity(text="Nowhereland")])
        response = _assemble(
            _rr(
                "GDP",
                "no_data",
                restatement=restatement,
                no_data_reason="variable_not_resolved",
            )
        )
        assert response.parts[0].restatement == restatement

    def test_candidates_part(self):
        restatement = ParsedPart(variable_text="GDP")
        spec_a = _spec(_PERSON_SHAPE, "ValA", sv_dcid="sv")
        spec_b = _spec(_PERSON_SHAPE, "ValB", sv_dcid="sv")
        response = _assemble(
            _rr("GDP", "candidates", spec_a, extra_specs=(spec_b,), restatement=restatement)
        )
        assert response.parts[0].restatement == restatement

    def test_unsupported_part(self):
        restatement = ParsedPart(variable_text="GDP", unit_text="PPP dollars")
        response = _assemble(
            _rr(
                "GDP",
                "unsupported",
                restatement=restatement,
                unsupported=Unsupported(
                    code="unit_request_unsupported",
                    pointer="/identity/facets/unit",
                    detail="PPP terms cannot be expressed.",
                    definition={},
                ),
            )
        )
        assert response.parts[0].restatement == restatement


_DRC = "Democratic Republic of the Congo"
_ROC = "Republic of the Congo"


class TestEntityRefs:
    def test_a_resolved_country_states_its_node(self):
        """The part names the node its entity text bound, once per text."""
        for part in offline_resolve(make_request("population and fertility rate in Brazil")).parts:
            assert part.status == "definite"
            assert part.entity_refs == [EntityRefs(text="Brazil", refs=["country/BRA"])]

    def test_a_degraded_placeholder_binds_no_text(self):
        """A soft-deadline placeholder states each restated text with no binding."""
        request = interpret_parts(
            [
                ParsedPart(
                    variable_text="GDP",
                    entities=[ParsedEntity(text="Brazil"), ParsedEntity(text="Kenya")],
                )
            ],
            pointer_prefixes=["/input/parts/0"],
        )
        (leg,) = request.parts
        region = finished_region(_unanswered_leg(leg, 0), leg, request=request)
        part = _assemble(region).parts[0]
        assert part.restatement is not None
        assert part.entity_refs == [
            EntityRefs(text="Brazil", refs=[]),
            EntityRefs(text="Kenya", refs=[]),
        ]

    @pytest.mark.parametrize(
        ("entities", "bound", "refs"),
        [
            (
                [
                    ParsedEntity(text="Kenya", role_text="from"),
                    ParsedEntity(text="Kenya", role_text="to"),
                ],
                {"Kenya": ("country/KEN",)},
                [("Kenya", ["country/KEN"]), ("Kenya", ["country/KEN"])],
            ),
            (
                [
                    ParsedEntity(text="Congo", name=_DRC, role_text="from"),
                    ParsedEntity(text="Congo", name=_ROC, role_text="to"),
                ],
                {_DRC: ("country/COD",), _ROC: ("country/COG",)},
                [("Congo", ["country/COD"]), ("Congo", ["country/COG"])],
            ),
            (
                [
                    ParsedEntity(text="Congo", role_text="from", dcid="country/COG"),
                    ParsedEntity(text="Congo [Republic]", role_text="to", dcid="country/COG"),
                ],
                {"country/COG": ("country/COG",)},
                [("Congo", ["country/COG"]), ("Congo [Republic]", ["country/COG"])],
            ),
        ],
        ids=["self-flow", "congo-to-congo", "one-pin-two-texts"],
    )
    def test_each_restatement_row_states_its_binding(self, entities, bound, refs):
        """One entry per restatement row, in row order, under the row's text, with the refs
        of the row's identity: a self-flow's two rows state the same refs, and two rows
        written alike state each end's."""
        restatement = ParsedPart(variable_text="trade", entities=entities)
        spec = _spec(_PERSON_SHAPE, "Val", sv_dcid="sv")
        region = _rr("trade", "definite", spec, restatement=restatement, entity_refs=bound)
        assert _assemble(region).parts[0].entity_refs == [
            EntityRefs(text=text, refs=list(nodes)) for text, nodes in refs
        ]


class TestFoldedPartKeepsItsOwnRestatement:
    def test_fold_does_not_overwrite_restatement_with_the_representatives(self):
        # Same shape and StatVar with different values collapse into one spec.
        spec_a = _spec(_PERSON_SHAPE, "ValA", sv_dcid="sv")
        spec_b = _spec(_PERSON_SHAPE, "ValB", sv_dcid="sv")
        restatement_a = ParsedPart(variable_text="var A", entities=[ParsedEntity(text="Brazil")])
        restatement_b = ParsedPart(variable_text="var B", entities=[ParsedEntity(text="Angola")])
        response, _effective = combine_regions(
            [
                _rr(
                    "var A",
                    "definite",
                    spec_a,
                    earliest_index=0,
                    restatement=restatement_a,
                    entity_refs={"Brazil": ("country/BRA",)},
                ),
                _rr(
                    "var B",
                    "definite",
                    spec_b,
                    earliest_index=1,
                    restatement=restatement_b,
                    entity_refs={"Angola": ("country/AGO",)},
                ),
            ],
            identity_version="spec1",
            query="test",
            extra_warnings=[],
            start_ms=now_ms(),
            engine_build="test",
            max_candidates=10,
        )
        first, second = response.parts
        # Confirm the parts share the folded spec.
        assert first.spec.spec_id == second.spec.spec_id
        assert any(w.code == BINDING_FOLDED for w in second.warnings)
        assert first.restatement == restatement_a
        assert second.restatement == restatement_b
        assert first.entity_refs == [EntityRefs(text="Brazil", refs=["country/BRA"])]
        assert second.entity_refs == [EntityRefs(text="Angola", refs=["country/AGO"])]


# ---------------------------------------------------------------------------
# End-to-end round trip: real engine, both doors, shared fixtures only.
# ---------------------------------------------------------------------------


class TestRawTextRestatementRoundTrip:
    def test_multi_part_query_echoes_broadcast_entities_and_each_leg_own_variable_text(self):
        # Raw text shares query-level entities across legs, but each echo keeps its variable text.
        result = offline_resolve(make_request("population and fertility rate in Brazil"))
        population, fertility = result.parts
        assert population.restatement == ParsedPart(
            variable_text="population",
            entities=[ParsedEntity(text="Brazil", members=False)],
        )
        assert fertility.restatement == ParsedPart(
            variable_text="fertility rate",
            entities=[ParsedEntity(text="Brazil", members=False)],
        )

    def test_restatement_round_trips_through_the_parsed_door(self):
        """Feeding a raw_text part's own restatement back through ParsedInput
        reproduces the SAME resolution -- identical identity entities,
        requested_window, and spec_id -- even though the two doors never
        shared a single word of query text."""
        raw = offline_resolve(make_request("population and fertility rate in Brazil"))
        for part in raw.parts:
            assert part.restatement is not None
            reparsed = offline_resolve(ResolveRequest(input=ParsedInput(parts=[part.restatement])))
            assert reparsed.status == "definite"
            reparsed_def = reparsed.parts[0].spec.definition
            original_def = part.spec.definition
            assert reparsed_def.identity.entities == original_def.identity.entities
            assert reparsed_def.identity.requested_window == original_def.identity.requested_window
            assert reparsed_def.spec_id == original_def.spec_id

    def test_the_wire_restatement_posts_back_verbatim(self):
        """A part's restatement, read off the response JSON beside its entity_refs,
        validates unchanged as a posted part and resolves to the same spec_id."""
        raw = offline_resolve(make_request("population and fertility rate in Brazil"))
        wire = json.loads(raw.model_dump_json(exclude_none=True))["parts"][0]
        assert wire["entity_refs"] == [{"text": "Brazil", "refs": ["country/BRA"]}]
        posted = ParsedInput.model_validate({"kind": "parsed", "parts": [wire["restatement"]]})
        reparsed = offline_resolve(ResolveRequest(input=posted))
        assert reparsed.parts[0].spec.spec_id == raw.parts[0].spec.spec_id
        assert reparsed.parts[0].entity_refs == raw.parts[0].entity_refs
        DatasetResubmitInput.model_validate(
            {
                "kind": "dataset_resubmit",
                "entries": [{"entry_kind": "parsed", "part": wire["restatement"]}],
            }
        )


class TestParsedDoorRestatementRoundTrip:
    def test_differing_entities_and_window_each_echo_their_own(self):
        """The parsed door has genuine per-part entities and time windows to
        begin with, so each part's echo carries its OWN values rather than
        the query's, and role_text round-trips too."""
        parts = [
            ParsedPart(
                variable_text="population",
                entities=[ParsedEntity(text="Brazil")],
                time_text="2015 to 2020",
            ),
            ParsedPart(
                variable_text="fertility rate",
                entities=[ParsedEntity(text="Kenya", role_text="to")],
                time_text="since 2010",
            ),
        ]
        result = offline_resolve(ResolveRequest(input=ParsedInput(parts=parts)))
        first, second = result.parts
        assert first.restatement == parts[0]
        assert second.restatement == parts[1]

    def test_a_part_asking_for_members_echoes_the_flag(self):
        """The echo of a part that asks for an entity's members asks for them too."""
        part = ParsedPart(
            variable_text="population", entities=[ParsedEntity(text="Brazil", members=True)]
        )
        result = offline_resolve(ResolveRequest(input=ParsedInput(parts=[part])))
        assert result.parts[0].restatement == part

    def test_no_data_part_echoes_its_unit_text_too(self):
        """A part that never reaches a spec (rate_coverage_gap, here) still
        carries its own restatement, unit_text included -- the case this
        field exists for."""
        # The EUR facet and declared nominal recipe pass conversion checks.
        # The absent EUR exchange rate refuses the served year as `rate_coverage_gap`.
        obs = {
            "FertilityRate_Person_Female|country/KEN": [
                {
                    "earliestDate": "2020",
                    "latestDate": "2020",
                    "obsCount": 1,
                    "provenanceId": _EUR_SOURCE_PROVENANCE,
                    "dates": ["2020"],
                    "values": [1.0],
                    "unit": "CurrencyEUR",
                }
            ]
        }
        materialise_graph, _unused_sdmx = materialise_double_from_obs(obs)
        materialise_sdmx = _sdmx_with_rate_anchor(obs)
        materialise_graph._arcs = {
            "FertilityRate_Person_Female": dict(CONVERTIBLE_STAT_VAR_ARCS),
            **conversion_arcs(
                recipe_id=_RECIPE,
                provenance_id=_EUR_SOURCE_PROVENANCE,
                currencies=["CurrencyUSD", "CurrencyEUR"],
            ),
        }
        parts = [
            ParsedPart(
                variable_text="fertility rate",
                entities=[ParsedEntity(text="Kenya")],
                unit_text="US dollars",
            )
        ]
        result = offline_resolve(
            ResolveRequest(input=ParsedInput(parts=parts)),
            # The unit decision reads the facets the answer read, so both graphs hold them.
            graph=FakeGraph(obs={**_load_json("graph_obs.json"), **obs}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
        )
        assert result.status == "no_data"
        assert result.parts[0].no_data.reason == "rate_coverage_gap"
        assert result.parts[0].restatement == parts[0]
