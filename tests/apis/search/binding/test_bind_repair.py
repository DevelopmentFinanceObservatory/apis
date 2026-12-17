"""Tests for declared defaults, the label matching they share with bind, and a gendered
query on a family whose gendered members have no data at the place.

Synthetic properties isolate constraint matching.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from dfo_apis.search.binding.bind_repair import (
    FiredDefault,
    apply_declared_defaults,
    apply_named_exclusions,
    declared_default_slots_named,
    defaulted_slot_notes,
    defaulted_slots_named,
    label_named_in_text,
    label_negated_in_text,
)
from dfo_apis.search.families.shape import ShapeDraft, shape_draft_from
from dfo_apis.search.families.values.slot_drafts import (
    DraftBindingEvidence,
    DraftBindingKind,
    SlotBindingDraft,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, QualifierTie
from dfo_apis.search.reading.model_reads.exclusion_read import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    LeftOut,
    admit_exclusions,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.reading.words.negation import (
    occurrence_negated,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import _slot_defaults
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.tokens import tokenize
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _gender_arcs(gender: str | None) -> dict:
    """Arcs for a Person/count member: `gender` is a real constraint value
    when given, or the member is silent on the axis entirely (an ungendered
    aggregate) when None."""
    if gender is None:
        return {"constraintProperties": {"nodes": []}}
    return {
        "constraintProperties": {"nodes": [{"dcid": "gender"}]},
        "gender": {"nodes": [{"dcid": gender}]},
    }


class TestLabelNamedInTextCodeSystemValue:
    """Code-system labels omit suffixes so plain query wording can match (issue #866)."""

    def test_plain_code_system_label_matches_a_realistic_query(self):
        assert label_named_in_text("standard grant", "give me odf standard grant flows") is True

    def test_suffixed_graph_label_never_matches_the_same_query(self):
        """The code-system suffix blocks a match to the plain query phrase."""
        assert (
            label_named_in_text("standard grant (CRS Finance)", "give me standard grant flows")
            is False
        )


class TestGenderedQueryWhereOnlyTheAggregateHasData:
    """Only the ungendered aggregate has data in Togo. The bind menu still offers every
    gender value, since availability narrows no taxonomy, so a female-population query
    binds `Female` and the part refuses with the female member flagged."""

    _AGGREGATE_SV = "Count_Person"
    _FEMALE_SV = "Count_Person_Female"
    _MALE_SV = "Count_Person_Male"
    _RECIPIENT = "country/TGO"
    _DETECT_QUERY = "population"

    class _BindFemaleLLM:
        """Elects the sole shape and binds gender to the offered `Female` value; refuses a
        menu whose gender taxonomy does not offer it."""

        async def generate_structured(self, *, prompt, system, schema):
            if schema is QuantityOutput:
                return NO_QUANTITY
            assert schema.__name__ == "_UniversalBindOutput"
            assert "'Female'" in prompt, "the gender taxonomy must offer Female"
            return elected_reply(
                0,
                bindings=[
                    SlotBindingDraft(
                        axis="how",
                        property_dcid="gender",
                        kind="value",
                        value_dcids=["Female"],
                    ),
                ],
                also_plausible=None,
            ), None

    @staticmethod
    def _population_gender_arcs(gender: str | None) -> dict:
        """Build Person/count arcs with an optional gender constraint."""
        arcs = {
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        }
        arcs.update(_gender_arcs(gender))
        return arcs

    @classmethod
    def _graph(cls) -> FakeGraph:
        nodes = {
            "gender": {"label": "Gender"},
            "Female": {"label": "Female"},
            "Male": {"label": "Male"},
            cls._AGGREGATE_SV: {
                "label": "Population",
                "type": "StatisticalVariable",
                "arcs": cls._population_gender_arcs(None),
            },
            cls._FEMALE_SV: {
                "label": "Female population",
                "type": "StatisticalVariable",
                "arcs": cls._population_gender_arcs("Female"),
            },
            cls._MALE_SV: {
                "label": "Male population",
                "type": "StatisticalVariable",
                "arcs": cls._population_gender_arcs("Male"),
            },
            cls._RECIPIENT: {"label": "Togo", "type": "Country"},
        }
        obs = {f"{cls._AGGREGATE_SV}|{cls._RECIPIENT}": [{"obsCount": 137}]}
        return FakeGraph(
            nodes=nodes,
            obs=obs,
            detect={cls._DETECT_QUERY: {"svs": [cls._AGGREGATE_SV, cls._FEMALE_SV, cls._MALE_SV]}},
            resolve={"Togo": cls._RECIPIENT},
        )

    def test_female_query_flags_the_gendered_member_as_no_data(self):
        result = asyncio.run(
            resolve_variable(
                "female population of togo",
                entities=["Togo"],
                date_request=None,
                detect_query=self._DETECT_QUERY,
                role_query="female population of togo",
                pac=True,
                graph=self._graph(),
                resolver=make_resolver(self._graph()),
                llm=self._BindFemaleLLM(),
                base_timing={},
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
            )
        )

        assert result.status == "no_data"
        assert result.no_data_reason == "no_observations"
        assert result.gate == "no_member_has_data_at_place"
        assert result.flagged_match is not None
        assert len(result.flagged_match) == 1
        flagged = result.flagged_match[0]
        assert [sv.ref.ref for sv in flagged.resolved.members] == [self._FEMALE_SV], (
            "the flagged match must name the gendered member the binding points at, "
            "never the ungendered aggregate"
        )


# ---------------------------------------------------------------------------
# apply_declared_defaults
# ---------------------------------------------------------------------------


def _grants_shape(
    *,
    crs_type_of_flow_taxonomy: list[str] | None = ("CRSTypeOfFlow10", "CRSTypeOfFlow21"),
) -> ShapeDraft:
    """Build a CRS-flow shape with explicit slot taxonomies for default tests."""
    taxonomy: dict[str, list[str]] = {
        "how:crsTypeOfFinance": ["CRSTypeOfFinance110", "CRSTypeOfFinance421"],
    }
    if crs_type_of_flow_taxonomy is not None:
        taxonomy["how:crsTypeOfFlow"] = list(crs_type_of_flow_taxonomy)
    return shape_draft_from(
        shape_id="crs_flow_amount",
        label="CRS flow",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        constraint_props=["crsTypeOfFinance", "crsTypeOfFlow"],
        prop_labels={"crsTypeOfFinance": "instrument", "crsTypeOfFlow": "flow"},
        prop_observed_values={
            "crsTypeOfFinance": ["CRSTypeOfFinance110", "CRSTypeOfFinance421"],
            "crsTypeOfFlow": list(crs_type_of_flow_taxonomy or ()),
        },
        sv_arc_facts={},
        slot_taxonomy=taxonomy,
        place_available=True,
        value_labels=None,
        recalled=False,
    )


def _flow_unbound(evidence: DraftBindingEvidence = "mentioned") -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid="crsTypeOfFlow", kind="unbound", evidence=evidence
    )


def _finance(
    value: str = "CRSTypeOfFinance110",
    *,
    kind: DraftBindingKind = "value",
    evidence: DraftBindingEvidence = "mentioned",
) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how",
        property_dcid="crsTypeOfFinance",
        kind=kind,
        value_dcids=[value] if kind == "value" else [],
        evidence=evidence,
    )


def _imf_shape(*, labelled: bool = True) -> ShapeDraft:
    """An IDS shape whose `includesIMFCredit` slot holds one value, labelled in the graph."""
    return shape_draft_from(
        shape_id="ids_debt",
        label="External debt",
        pop_type_dcid="FinancialPosition",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        constraint_props=["includesIMFCredit"],
        prop_labels={"includesIMFCredit": "includes IMF credit"},
        prop_observed_values={"includesIMFCredit": ["WithoutIMFCredit"]},
        sv_arc_facts={},
        slot_taxonomy={"how:includesIMFCredit": ["WithoutIMFCredit"]},
        place_available=True,
        value_labels={"WithoutIMFCredit": "without IMF credit"} if labelled else None,
        recalled=False,
    )


def _imf_slot(**update: object) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid="includesIMFCredit", kind="unbound", evidence="mentioned"
    ).model_copy(update=update)


_WITHOUT_IMF = LeftOut(
    phrase="without IMF credit", things=("IMF credit",), at=(0,), shown="without IMF credit"
)


class TestApplyNamedExclusions:
    def test_a_stretch_that_is_a_values_own_label_binds_it(self):
        repaired, bound = apply_named_exclusions(
            [_imf_slot()], _imf_shape(), exclusions=[_WITHOUT_IMF]
        )

        assert [(b.kind, b.value_dcids) for b in repaired] == [("value", ["WithoutIMFCredit"])]
        assert bound == (("without IMF credit", "includesIMFCredit", "WithoutIMFCredit"),)

    def test_an_own_cue_after_the_provider_scope_binds_its_label(self):
        reading = admit_exclusions(
            "ODA to Kenya not including multilateral and without IMF credit",
            ExclusionRead(
                exclusions=[
                    Exclusion(
                        phrase="not including multilateral and without IMF credit",
                        items=[
                            ExcludedItem(span=w, text=w, kind="other", publisher=False)
                            for w in ("multilateral", "IMF credit")
                        ],
                    )
                ]
            ),
        )

        _, bound = apply_named_exclusions([_imf_slot()], _imf_shape(), exclusions=reading.left_out)

        assert bound == (("without IMF credit", "includesIMFCredit", "WithoutIMFCredit"),)

    @pytest.mark.parametrize(
        ("binding", "shape", "exclusion", "pinned"),
        [
            pytest.param(
                _imf_slot(evidence="requested_all"),
                _imf_shape(),
                _WITHOUT_IMF,
                frozenset(),
                id="slot-asked-in-full",
            ),
            pytest.param(
                _imf_slot(), _imf_shape(), _WITHOUT_IMF, {"includesIMFCredit"}, id="pinned"
            ),
            pytest.param(_imf_slot(), _imf_shape(labelled=False), _WITHOUT_IMF, (), id="no-label"),
            pytest.param(
                _imf_slot(),
                _imf_shape(),
                LeftOut(
                    phrase="excluding IMF credit",
                    things=("IMF credit",),
                    at=(0,),
                    shown="excluding IMF credit",
                ),
                (),
                id="another-wording",
            ),
            pytest.param(
                _imf_slot(),
                _imf_shape(),
                LeftOut(
                    phrase="without IMF credit",
                    things=("without IMF credit",),
                    at=(0,),
                    shown="without IMF credit",
                ),
                (),
                id="the-phrase-is-what-it-leaves-out",
            ),
            pytest.param(
                _imf_slot(),
                _imf_shape(),
                LeftOut(
                    phrase="without IMF credit",
                    things=("without", "IMF", "credit"),
                    at=(0,),
                    shown="without IMF credit",
                ),
                (),
                id="the-phrase-is-what-it-leaves-out-word-by-word",
            ),
        ],
    )
    def test_anything_but_an_open_slot_and_an_exact_label_binds_nothing(
        self, binding, shape, exclusion, pinned
    ):
        repaired, bound = apply_named_exclusions(
            [binding], shape, exclusions=[exclusion], pinned_properties=frozenset(pinned)
        )

        assert repaired == [binding]
        assert bound == ()


class TestApplyDeclaredDefaultsFires:
    def test_grants_with_no_flow_type_named_defaults_to_oda(self):
        shape = _grants_shape()
        bindings = [_finance(), _flow_unbound()]

        repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert len(defaulted) == 1
        assert defaulted[0].entry.property_dcid == "crsTypeOfFlow"
        assert defaulted[0].entry.kind == "unbound"
        assert defaulted[0].replaced == ()
        flow = next(b for b in repaired if b.property_dcid == "crsTypeOfFlow")
        assert flow.kind == "value"
        assert flow.value_dcids == ["CRSTypeOfFlow10"]
        # crsTypeOfFinance is untouched.
        finance = next(b for b in repaired if b.property_dcid == "crsTypeOfFinance")
        assert finance.value_dcids == ["CRSTypeOfFinance110"]

    @pytest.mark.parametrize(
        ("bindings", "shape", "variable", "trigger"),
        [
            pytest.param(
                [_finance(kind="unbound"), _flow_unbound()],
                _grants_shape(),
                "aid to Kenya",
                "when_named",
                id="a-word-names-it",
            ),
            pytest.param(
                [_finance(), _flow_unbound()],
                _grants_shape(),
                "aid to Kenya",
                "when_named",
                id="a-word-names-it-beside-a-binding-under-its-scope",
            ),
            pytest.param(
                [_finance(), _flow_unbound()],
                _grants_shape(),
                "grants to Kenya",
                "when_bound_under",
                id="a-binding-under-its-scope",
            ),
        ],
    )
    def test_each_fired_default_states_its_trigger(self, bindings, shape, variable, trigger):
        """A word that names the default fired it before a binding under its scope
        (`bind_repair.DefaultTrigger`); an open slot fires a `when_open` default
        (`TestOpenSlotDefault`)."""
        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), variable=variable
        )

        assert [fired.trigger for fired in defaulted] == [trigger]

    def test_fires_through_a_descendant_of_the_grant_row_not_only_the_row_itself(self):
        """The real descendant CRSTypeOfFinance210 triggers the grant default through the index."""
        shape = _grants_shape()
        bindings = [_finance("CRSTypeOfFinance210"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert len(defaulted) == 1


class TestApplyDeclaredDefaultsDoesNotFire:
    def test_shape_declares_no_crs_type_of_flow_slot(self):
        # The shape has no crsTypeOfFlow slot.
        shape = shape_draft_from(
            shape_id="crs_finance_only",
            label="CRS finance",
            pop_type_dcid="FinancialFlow",
            meas_prop_dcid="amount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid=None,
            meas_denom_dcid=None,
            constraint_props=["crsTypeOfFinance"],
            prop_labels={"crsTypeOfFinance": "instrument"},
            prop_observed_values={"crsTypeOfFinance": ["CRSTypeOfFinance110"]},
            sv_arc_facts={},
            slot_taxonomy={"how:crsTypeOfFinance": ["CRSTypeOfFinance110"]},
            place_available=True,
            value_labels=None,
            recalled=False,
        )
        bindings = [_finance()]

        repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []
        assert repaired == bindings

    def test_crs_type_of_flow_already_bound(self):
        shape = _grants_shape()
        bindings = [
            _finance(),
            SlotBindingDraft(
                axis="how",
                property_dcid="crsTypeOfFlow",
                kind="value",
                value_dcids=["CRSTypeOfFlow21"],
            ),
        ]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_evidence_requested_all_suppresses_the_default(self):
        """A requested-all flow slot stays open even when a grant instrument is bound."""
        shape = _grants_shape()
        bindings = [_finance(), _flow_unbound(evidence="requested_all")]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_a_flow_type_match_recognised_in_text_suppresses_the_default(self):
        """A recognised flow-type match suppresses the default even when its binding is unbound."""
        shape = _grants_shape()
        bindings = [_finance(), _flow_unbound()]
        match = QualifierMatch(
            code_system="crsTypeOfFlow",
            code_dcid="CRSTypeOfFlow21",
            label="non-export credit official flow",
            source="synonym",
            matched_text="other official flows",
        )

        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), query_qualifier_matches=(match,)
        )

        assert defaulted == []

    def test_a_flow_type_tie_recognised_in_text_suppresses_the_default(self):
        shape = _grants_shape()
        bindings = [_finance(), _flow_unbound()]
        tie = QualifierTie(
            matched_text="flows",
            rows=(get_index().codes_by_tokens(tokenize("official development assistance"))[0],),
        )

        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), query_qualifier_ties=(tie,)
        )

        assert defaulted == []

    def test_finance_bound_but_not_mentioned_does_not_fire(self):
        """The grants default requires a text-derived finance binding."""
        shape = _grants_shape()
        bindings = [_finance(evidence="sole_option"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_finance_bound_to_a_loan_value_does_not_fire(self):
        """The grants default applies to finance values in the grant subtree."""
        shape = _grants_shape()
        bindings = [_finance("CRSTypeOfFinance421"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_finance_itself_unbound_does_not_fire(self):
        shape = _grants_shape()
        bindings = [
            SlotBindingDraft(axis="how", property_dcid="crsTypeOfFinance", kind="unbound"),
            _flow_unbound(),
        ]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_shape_never_carries_the_oda_flow_type(self):
        """The default is skipped when CRSTypeOfFlow10 is absent from the shape taxonomy."""
        shape = _grants_shape(crs_type_of_flow_taxonomy=["CRSTypeOfFlow21", "CRSTypeOfFlow60"])
        bindings = [_finance(), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_finance_bound_as_a_set_does_not_fire(self):
        """A mixed set leaves the grants default inactive."""
        shape = _grants_shape()
        bindings = [
            SlotBindingDraft(
                axis="how",
                property_dcid="crsTypeOfFinance",
                kind="set",
                value_dcids=["CRSTypeOfFinance110", "CRSTypeOfFinance421"],
                evidence="mentioned",
            ),
            _flow_unbound(),
        ]

        _repaired, defaulted = apply_declared_defaults(bindings, shape, index=get_index())

        assert defaulted == []

    def test_finance_trigger_engine_authored_does_not_fire(self):
        """Query-derived defaults require text-authored finance bindings."""
        shape = _grants_shape()
        bindings = [_finance(), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(
            bindings,
            shape,
            index=get_index(),
            engine_authored_properties=frozenset({"crsTypeOfFinance"}),
        )

        assert defaulted == []


_ODA = "CRSTypeOfFlow10"
_OOF = "CRSTypeOfFlow21"


class TestApplyDeclaredDefaultsWhenNamed:
    """The whole-word term "aid" can trigger the default in the variable or raw query."""

    def test_aid_as_the_whole_variable_fires(self):
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

        repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), variable="aid to Kenya"
        )

        assert len(defaulted) == 1
        assert defaulted[0].entry.property_dcid == "crsTypeOfFlow"
        flow = next(b for b in repaired if b.property_dcid == "crsTypeOfFlow")
        assert flow.kind == "value"
        assert flow.value_dcids == ["CRSTypeOfFlow10"]

    def test_aid_in_query_text_alone_fires(self):
        """The raw query triggers the default when extraction omits "aid"."""
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(
            bindings,
            shape,
            index=get_index(),
            variable="funding to Kenya",
            query_text="How much aid did Kenya get?",
        )

        assert [fired.entry.property_dcid for fired in defaulted] == ["crsTypeOfFlow"]

    def test_negated_aid_in_query_text_does_not_fire(self):
        """The raw query uses the same negation check as the extracted variable."""
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(
            bindings,
            shape,
            index=get_index(),
            variable="funding to Kenya",
            query_text="non-aid funding to Kenya",
        )

        assert defaulted == []

    def test_aid_inside_another_word_does_not_fire(self):
        """Whole-word matching distinguishes "aid" from "paid" and "aided"."""
        shape = _grants_shape()
        for variable in ("who paid Kenya in 2020", "France aided Kenya in 2020"):
            bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

            _repaired, defaulted = apply_declared_defaults(
                bindings, shape, index=get_index(), variable=variable
            )

            assert defaulted == [], variable

    def test_a_named_flow_type_blocks_the_named_trigger(self):
        """A flow-type match suppresses the default even when the variable names "aid"."""
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]
        match = QualifierMatch(
            code_system="crsTypeOfFlow",
            code_dcid="CRSTypeOfFlow21",
            label="non-export credit official flow",
            source="synonym",
            matched_text="other official flows",
        )

        _repaired, defaulted = apply_declared_defaults(
            bindings,
            shape,
            index=get_index(),
            variable="aid",
            query_qualifier_matches=(match,),
        )

        assert defaulted == []

    def test_a_requested_all_flow_slot_blocks_the_named_trigger(self):
        """A requested-all flow slot stays open despite the "aid" trigger."""
        shape = _grants_shape()
        bindings = [
            _finance(kind="unbound", evidence="mentioned"),
            _flow_unbound(evidence="requested_all"),
        ]

        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), variable="aid to Kenya across all flows"
        )

        assert defaulted == []

    @pytest.mark.parametrize(
        "variable",
        [
            pytest.param("not aid financing to kenya", id="leading-negator"),
            pytest.param("financing to kenya excluding aid", id="exclusion-framing"),
            pytest.param("non-aid financing to kenya", id="fused-non-prefix"),
            pytest.param("non aid financing to kenya", id="spaced-non-prefix"),
            pytest.param("financing to kenya other than aid", id="other-than"),
            pytest.param("financing to kenya, exclude aid", id="exclude-verb"),
            pytest.param("financing to kenya, excludes aid", id="excludes-verb"),
            pytest.param("financing to kenya rather than aid", id="rather-than"),
        ],
    )
    def test_negated_or_excluded_aid_does_not_fire(self, variable: str):
        """Negated or excluded "aid" must not trigger the ODA default."""
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), variable=variable
        )

        assert defaulted == [], variable

    @pytest.mark.parametrize(
        ("variable", "flow"),
        [
            pytest.param(
                "private aid to Kenya",
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsTypeOfFlow",
                    kind="value",
                    value_dcids=["CRSTypeOfFlow30"],
                ),
                id="private-aid",
            ),
            pytest.param(
                "German aid to Kenya",
                SlotBindingDraft(
                    axis="how", property_dcid="crsTypeOfFlow", kind="value", value_dcids=[_OOF]
                ),
                id="unnamed-oof",
            ),
            pytest.param(
                "non-ODA aid to Kenya",
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsTypeOfFlow",
                    kind="value",
                    value_dcids=["CRSTypeOfFlow50"],
                ),
                id="non-oda-aid",
            ),
            pytest.param(
                "aid and private flows to Kenya",
                SlotBindingDraft(
                    axis="how",
                    property_dcid="crsTypeOfFlow",
                    kind="set",
                    value_dcids=[_ODA, "CRSTypeOfFlow37"],
                ),
                id="aid-and-private-flows",
            ),
        ],
    )
    def test_a_bound_flow_slot_blocks_the_named_trigger(
        self, variable: str, flow: SlotBindingDraft
    ):
        """ "aid" is a noun private and non-ODA flows take too, so a flow the reply bound
        stays whatever "aid" names. CRS flows qualify the measure, and only a system whose
        bound code names the measure lets its word replace the reply's value."""
        bindings = [_finance(kind="unbound", evidence="mentioned"), flow]

        repaired, defaulted = apply_declared_defaults(
            bindings, _grants_shape(), index=get_index(), variable=variable
        )

        assert (repaired, defaulted) == (bindings, [])

    @pytest.mark.parametrize(
        "variable",
        [
            pytest.param("aid-for-trade flows to Kenya", id="hyphenated-compound"),
            pytest.param("aid for trade to Kenya", id="spaced-compound"),
        ],
    )
    def test_aid_for_trade_fires_the_oda_default(self, variable: str):
        """Aid for Trade is an OECD/DAC category within ODA, with or without a hyphen."""
        shape = _grants_shape()
        bindings = [_finance(kind="unbound", evidence="mentioned"), _flow_unbound()]

        _repaired, defaulted = apply_declared_defaults(
            bindings, shape, index=get_index(), variable=variable
        )

        assert len(defaulted) == 1
        assert defaulted[0].entry.property_dcid == "crsTypeOfFlow"


class TestDefaultedSlotsNamed:
    """A fired default is reported only where a text names its slot's plain name."""

    @pytest.mark.parametrize(
        ("texts", "expected"),
        [
            pytest.param(
                ["aid flows"],
                [("flow", "official development assistance")],
                id="plural-in-variable",
            ),
            pytest.param(
                ["aid", "top 5 flow"], [("flow", "official development assistance")], id="singular"
            ),
            pytest.param(["aid", "Which sectors got the most aid"], [], id="no-flow-noun"),
            pytest.param(["aid", "cashflow"], [], id="not-a-whole-word"),
        ],
    )
    def test_reports_the_slot_and_its_default_label(self, texts, expected):
        _repaired, defaulted = apply_declared_defaults(
            [_finance(kind="unbound"), _flow_unbound()],
            _grants_shape(),
            index=get_index(),
            variable="aid",
        )

        assert defaulted_slots_named(defaulted, index=get_index(), texts=texts) == expected
        # The CRS default declares no note, so it speaks only where the query names its slot.
        assert defaulted_slot_notes(defaulted, index=get_index()) == []

    def test_declared_default_slots_named_reads_only_slots_with_a_default(self):
        """Every declared plain name appears, but only the flow slot has a default."""
        text = "aid flows by sector, instrument and modality"

        assert declared_default_slots_named(text, index=get_index()) == ("crsTypeOfFlow",)


def _dac1_shape() -> ShapeDraft:
    """A DAC1 gross-disbursement shape whose aid-type slot offers total ODA and bilateral ODA."""
    return shape_draft_from(
        shape_id="dac1_gross",
        label="DAC1 gross disbursements",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        constraint_props=["dac1AidType"],
        prop_labels={"dac1AidType": "aid type"},
        prop_observed_values={"dac1AidType": ["DAC1AidType1010", "DAC1AidType1015"]},
        sv_arc_facts={},
        slot_taxonomy={"how:dac1AidType": ["DAC1AidType1010", "DAC1AidType1015"]},
        place_available=True,
        value_labels=None,
        recalled=False,
    )


def _aid_type(kind: DraftBindingKind = "unbound", value: str | None = None) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how",
        property_dcid="dac1AidType",
        kind=kind,
        value_dcids=[value] if value else [],
        evidence="mentioned",
    )


class TestOpenSlotDefault:
    """`dac1AidType` declares total ODA as a default that fires on every open slot
    (`DeclaredDefault.when_open`) and states its note."""

    def test_fires_on_a_question_naming_no_aid_type(self):
        repaired, defaulted = apply_declared_defaults(
            [_aid_type()], _dac1_shape(), index=get_index(), variable="aid from Japan"
        )

        assert [b.value_dcids for b in repaired] == [["DAC1AidType1010"]]
        assert [fired.trigger for fired in defaulted] == ["when_open"]
        notes = defaulted_slot_notes(defaulted, index=get_index())
        assert notes == [get_index().declarations["dac1AidType"].defaults[0].note]
        assert defaulted_slots_named(defaulted, index=get_index(), texts=["aid type"]) == []

    @pytest.mark.parametrize(
        ("binding", "matches"),
        [
            pytest.param(
                _aid_type(),
                (
                    QualifierMatch(
                        code_system="dac1AidType",
                        code_dcid="DAC1AidType1015",
                        label="bilateral official development assistance",
                        source="label",
                        matched_text="bilateral ODA",
                    ),
                ),
                id="named-in-text",
            ),
            pytest.param(_aid_type("value", "DAC1AidType1015"), (), id="bound"),
            pytest.param(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac1AidType",
                    kind="unbound",
                    evidence="requested_all",
                ),
                (),
                id="requested-all",
            ),
        ],
    )
    def test_is_silent_where_the_query_names_an_aid_type(self, binding, matches):
        _repaired, defaulted = apply_declared_defaults(
            [binding],
            _dac1_shape(),
            index=get_index(),
            variable="bilateral ODA from Japan",
            query_qualifier_matches=matches,
        )

        assert defaulted == []

    def test_the_crs_flow_default_still_needs_its_trigger(self):
        """An open CRS flow slot with no grant bound and no "aid" in the text stays open."""
        _repaired, defaulted = apply_declared_defaults(
            [_finance(kind="unbound"), _flow_unbound()],
            _grants_shape(),
            index=get_index(),
            variable="official flows to Kenya",
        )

        assert defaulted == []


_TRANSACTION_TYPE = "iatiTransactionType"
_IATI_COMMITMENT = "IATITransactionType2"
_IATI_DISBURSEMENT = "IATITransactionType3"
_IATI_EXPENDITURE = "IATITransactionType4"
_IATI_EQUITY = "IATITransactionType8"
_IATI_DISBURSEMENTS_ALL = "IATITransactionTypeDisbursements"


def _iati_shape(*codes: str) -> ShapeDraft:
    """An IATI shape whose transaction-type slot holds `codes`, as the index's rows of one
    five-tuple do: types 3, 4 and 8 under the gross disbursement measure, type 2 alone under
    the commitment measure."""
    return shape_draft_from(
        shape_id="iati",
        label="IATI",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        constraint_props=[_TRANSACTION_TYPE],
        prop_labels={_TRANSACTION_TYPE: "transaction type"},
        prop_observed_values={_TRANSACTION_TYPE: list(codes)},
        sv_arc_facts={},
        slot_taxonomy={f"how:{_TRANSACTION_TYPE}": list(codes)},
        place_available=True,
        value_labels=None,
        recalled=False,
    )


def _transaction_type(value: str | None = None) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how",
        property_dcid=_TRANSACTION_TYPE,
        kind="value" if value else "unbound",
        value_dcids=[value] if value else [],
        evidence="mentioned",
    )


class TestIatiTransactionTypeDefaults:
    """IATI declares two defaults, tried in order: "disbursements" binds the disbursements
    parent of types 3, 4, 7 and 8 that no StatVar holds, and a part naming no transaction type
    binds the same parent and states the note naming the types."""

    @pytest.mark.parametrize(
        ("variable", "bound", "noted"),
        [
            pytest.param("funding", _IATI_DISBURSEMENTS_ALL, True, id="no-type-named-spending"),
            pytest.param(
                "disbursements", _IATI_DISBURSEMENTS_ALL, False, id="disbursements-parent"
            ),
            pytest.param(
                "amounts disbursed", _IATI_DISBURSEMENTS_ALL, False, id="disbursed-parent"
            ),
        ],
    )
    def test_an_open_slot_on_a_disbursement_shape_takes_the_first_default_to_fire(
        self, variable: str, bound: str, noted: bool
    ):
        index = get_index()
        shape = _iati_shape(_IATI_DISBURSEMENT, _IATI_EXPENDITURE, _IATI_EQUITY)

        repaired, defaulted = apply_declared_defaults(
            [_transaction_type()], shape, index=index, variable=variable
        )

        assert [b.value_dcids for b in repaired] == [[bound]]
        note = index.declarations[_TRANSACTION_TYPE].defaults[-1].note
        assert defaulted_slot_notes(defaulted, index=index) == ([note] if noted else [])

    def test_a_named_type_or_a_shape_holding_neither_child_takes_no_default(self):
        """Expenditure binds type 4 and keeps it, and a commitment shape, whose slot holds type
        2 alone, takes neither default, while the same open slot on a disbursement shape
        takes the disbursements parent."""
        index = get_index()
        disbursements = _iati_shape(_IATI_DISBURSEMENT, _IATI_EXPENDITURE, _IATI_EQUITY)
        expenditure = QualifierMatch(
            code_system=_TRANSACTION_TYPE,
            code_dcid=_IATI_EXPENDITURE,
            label="expenditure",
            source="synonym",
            matched_text="expenditure",
        )

        named, named_fired = apply_declared_defaults(
            [_transaction_type(_IATI_EXPENDITURE)],
            disbursements,
            index=index,
            variable="expenditure",
            query_qualifier_matches=(expenditure,),
        )
        commitments = apply_declared_defaults(
            [_transaction_type()],
            _iati_shape(_IATI_COMMITMENT),
            index=index,
            variable="commitments",
        )
        opened, _ = apply_declared_defaults(
            [_transaction_type()], disbursements, index=index, variable="commitments"
        )

        assert ([b.value_dcids for b in named], named_fired) == ([[_IATI_EXPENDITURE]], [])
        assert commitments == ([_transaction_type()], [])
        assert [b.value_dcids for b in opened] == [[_IATI_DISBURSEMENTS_ALL]]

    @pytest.mark.parametrize(
        ("variable", "bound"),
        [
            pytest.param(
                "disbursements and expenditure",
                [_IATI_EXPENDITURE, _IATI_DISBURSEMENTS_ALL],
                id="and-joins-parent",
            ),
            pytest.param(
                "expenditure & disbursements",
                [_IATI_EXPENDITURE, _IATI_DISBURSEMENTS_ALL],
                id="ampersand-joins-parent",
            ),
            pytest.param("expenditure on disbursements", [_IATI_EXPENDITURE], id="no-connective"),
            pytest.param("expenditure", [_IATI_EXPENDITURE], id="no-trigger-word"),
        ],
    )
    def test_a_default_word_joined_to_a_match_adds_its_code_to_the_slot(
        self, variable: str, bound: list[str]
    ):
        """ "expenditure" binds type 4, and "disbursements" joined to it by a union
        connective adds the disbursements parent, the code its default binds, beside it, as a
        named code and no fired default. A default word the match does not join adds nothing."""
        index = get_index()
        shape = _iati_shape(_IATI_DISBURSEMENT, _IATI_EXPENDITURE, _IATI_EQUITY)
        expenditure = QualifierMatch(
            code_system=_TRANSACTION_TYPE,
            code_dcid=_IATI_EXPENDITURE,
            label="expenditure",
            source="synonym",
            matched_text="expenditure",
        )

        repaired, defaulted = apply_declared_defaults(
            [_transaction_type(_IATI_EXPENDITURE)],
            shape,
            index=index,
            variable=variable,
            query_qualifier_matches=(expenditure,),
        )

        assert ([b.value_dcids for b in repaired], defaulted) == ([bound], [])

    @pytest.mark.parametrize(
        ("variable", "reply", "named", "bound"),
        [
            pytest.param(
                "disbursements",
                [_IATI_EXPENDITURE],
                (),
                [_IATI_DISBURSEMENTS_ALL],
                id="unnamed-expenditure",
            ),
            pytest.param(
                "disbursements",
                [_IATI_EXPENDITURE],
                (_IATI_EXPENDITURE,),
                [_IATI_EXPENDITURE],
                id="named-expenditure",
            ),
            pytest.param(
                "disbursements and commitments",
                [_IATI_DISBURSEMENT, _IATI_COMMITMENT],
                (),
                [_IATI_DISBURSEMENTS_ALL, _IATI_COMMITMENT],
                id="union-default-word-first",
            ),
            pytest.param(
                "commitments and disbursements",
                [_IATI_COMMITMENT, _IATI_DISBURSEMENT],
                (),
                [_IATI_COMMITMENT, _IATI_DISBURSEMENTS_ALL],
                id="union-default-word-last",
            ),
        ],
    )
    def test_disbursements_replace_a_type_under_or_beside_the_parent_the_question_does_not_name(
        self, variable: str, reply: list[str], named: tuple[str, ...], bound: list[str]
    ):
        """ "disbursements" names the disbursements parent, so a reply's expenditure (type 4),
        a type under it, gives way to the parent unless the question names expenditure. A
        reply's set is its reading of a union, so a leg beside the parent stays and a leg
        under it reads the parent, in either order."""
        index = get_index()
        shape = _iati_shape(_IATI_COMMITMENT, _IATI_DISBURSEMENT, _IATI_EXPENDITURE, _IATI_EQUITY)
        reply_binding = SlotBindingDraft(
            axis="how",
            property_dcid=_TRANSACTION_TYPE,
            kind="value" if len(reply) == 1 else "set",
            value_dcids=reply,
            evidence="mentioned",
        )

        repaired, defaulted = apply_declared_defaults(
            [reply_binding],
            shape,
            index=index,
            variable=variable,
            query_text=f"IATI {variable} to Kenya in 2024",
            named_codes=frozenset(named),
        )

        assert [b.value_dcids for b in repaired] == [bound]
        assert [(f.default.code, f.replaced, f.replaced_beside) for f in defaulted] == (
            [(_IATI_DISBURSEMENTS_ALL, (), tuple(v for v in reply if v not in bound))]
            if bound != reply
            else []
        )

    @pytest.mark.parametrize(
        ("variable", "value"),
        [
            pytest.param("disbursements", _IATI_DISBURSEMENTS_ALL, id="named-default"),
            pytest.param("funding", _IATI_DISBURSEMENTS_ALL, id="open-default"),
        ],
    )
    def test_the_frame_states_the_default_the_part_fires(self, variable: str, value: str):
        """The frame's slot default for the transaction type is the one the part's words
        fire, as `apply_declared_defaults` tries them."""
        shape = _iati_shape(_IATI_DISBURSEMENT, _IATI_EXPENDITURE, _IATI_EQUITY)

        defaults = _slot_defaults([shape], (variable, None))

        assert [d.value for d in defaults if d.property == _TRANSACTION_TYPE] == [value]


_ROOT_FLOWS = "DAC1AidType5"
_BILATERAL_ODA = QualifierMatch(
    code_system="dac1AidType",
    code_dcid="DAC1AidType1015",
    label="bilateral official development assistance",
    source="label",
    matched_text="bilateral ODA",
)


def _dac1_shape_holding(*codes: str) -> ShapeDraft:
    """`_dac1_shape` with an aid-type slot offering `codes`."""
    return dataclasses.replace(_dac1_shape(), slot_taxonomy={"how:dac1AidType": list(codes)})


def _dac1_tie(*codes: str) -> QualifierTie:
    index = get_index()
    return QualifierTie(
        matched_text="flows", rows=tuple(row for c in codes if (row := index.code_by_dcid(c)))
    )


_HOLDS_ROOT = (_ROOT_FLOWS, "DAC1AidType1010", "DAC1AidType1015", "DAC1AidType200")


class TestAReplyValueAboveTheDefault:
    """A reply binding a value above the declared default that the question does not name
    ("official and private flows" for "total aid") gives way to the default where the
    default fires, and keeps its value wherever it does not, so no slot is left with
    neither. In a set, the default replaces only such values and the reply's others stay."""

    @pytest.mark.parametrize(
        ("binding", "taxonomy", "default", "named", "matches", "ties", "binds"),
        [
            pytest.param(
                _aid_type("value", _ROOT_FLOWS),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                ["DAC1AidType1010"],
                id="root-named-by-nothing",
            ),
            pytest.param(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac1AidType",
                    kind="set",
                    value_dcids=[_ROOT_FLOWS, "DAC1AidType200"],
                ),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                ["DAC1AidType1010", "DAC1AidType200"],
                id="set-holding-the-root",
            ),
            pytest.param(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac1AidType",
                    kind="set",
                    value_dcids=[_ROOT_FLOWS, "DAC1AidType1010"],
                ),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                ["DAC1AidType1010"],
                id="set-holding-the-root-and-the-default",
            ),
            pytest.param(
                _aid_type("value", "DAC1AidType1010"),
                _HOLDS_ROOT,
                "DAC1AidType1015",
                (),
                (),
                (),
                ["DAC1AidType1015"],
                id="value-above-a-deeper-default",
            ),
            pytest.param(
                _aid_type("value", _ROOT_FLOWS),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (_ROOT_FLOWS,),
                (),
                (),
                None,
                id="root-the-question-names",
            ),
            pytest.param(
                _aid_type("value", "DAC1AidType1010"),
                _HOLDS_ROOT,
                "DAC1AidType1015",
                (_ROOT_FLOWS,),
                (),
                (),
                None,
                id="value-under-a-named-code",
            ),
            pytest.param(
                _aid_type("value", "DAC1AidType1015"),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                None,
                id="value-under-the-default",
            ),
            pytest.param(
                _aid_type("value", "DAC1AidType200"),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                None,
                id="value-beside-the-default",
            ),
            pytest.param(
                _aid_type("value", _ROOT_FLOWS),
                (_ROOT_FLOWS, "DAC1AidType200"),
                "DAC1AidType1010",
                (),
                (),
                (),
                None,
                id="slot-whose-taxonomy-lacks-the-default",
            ),
            pytest.param(
                _aid_type("value", _ROOT_FLOWS),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (_dac1_tie(_ROOT_FLOWS, "DAC1AidType200"),),
                None,
                id="a-tie-on-the-system-the-reply-settled-on-the-root",
            ),
            pytest.param(
                _aid_type("value", _ROOT_FLOWS),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (_BILATERAL_ODA,),
                (),
                None,
                id="an-unadmitted-match-on-the-system",
            ),
            pytest.param(
                SlotBindingDraft(
                    axis="how",
                    property_dcid="dac1AidType",
                    kind="value",
                    value_dcids=[_ROOT_FLOWS],
                    evidence="requested_all",
                ),
                _HOLDS_ROOT,
                "DAC1AidType1010",
                (),
                (),
                (),
                None,
                id="requested-all",
            ),
        ],
    )
    def test_the_default_replaces_it_exactly_where_it_fires(
        self,
        monkeypatch: pytest.MonkeyPatch,
        binding,
        taxonomy,
        default,
        named,
        matches,
        ties,
        binds,
    ):
        index = get_index()
        declaration = index.declarations["dac1AidType"]
        (declared,) = declaration.defaults
        fired = dataclasses.replace(declared, code=default)
        monkeypatch.setitem(
            index.declarations,
            "dac1AidType",
            dataclasses.replace(declaration, defaults=(fired,)),
        )

        repaired, defaulted = apply_declared_defaults(
            [binding],
            _dac1_shape_holding(*taxonomy),
            index=index,
            variable="total aid from Japan",
            query_qualifier_matches=matches,
            query_qualifier_ties=ties,
            named_codes=frozenset(named),
        )

        if binds is None:
            assert (repaired, defaulted) == ([binding], [])
        else:
            # The default replaces the values above it alone, which the note names.
            replaced = tuple(value for value in binding.value_dcids if value not in binds)
            assert defaulted == [FiredDefault(entry=binding, default=fired, replaced=replaced)]
            assert repaired == [
                binding.model_copy(
                    update={
                        "kind": "value" if len(binds) == 1 else "set",
                        "value_dcids": binds,
                        "evidence": "mentioned",
                        "drafted_by": "engine",
                    }
                )
            ]


@pytest.mark.parametrize(
    ("label", "text", "negated"),
    [
        ("women", "data without men. No, women", False),
        ("women", "no, women", False),
        ("women", "No - women", False),
        ("women", "no \u2014 women", False),
        ("women", "no\u2014women", False),
        ("women", "Hmm, no, women", False),
        ("women", "OK no, women", False),
        ("women", "No -- women", False),
        ("women", "No- women", False),
        ("women", "Not, as before, women", True),
        ("women", "no) women", False),
        ("women", "show data, not, as before, women", True),
        ("women", "data never, ever women", True),
        ("women", "no-women", True),
        ("women", "not women", True),
    ],
)
def test_a_negator_negates_unless_it_opens_a_sentence_a_mark_closes(label, text, negated):
    assert label_negated_in_text(label, text) is negated


def test_a_second_occurrence_stays_negated_by_a_not_before_the_first():
    text = "net, not gross, gross ODA"
    start = text.rindex("gross")

    assert occurrence_negated(text, start, start + len("gross")) is True
    assert occurrence_negated(text, text.index("gross"), text.index("gross") + 5) is True
