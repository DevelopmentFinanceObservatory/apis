"""The materialise quantity gate holds the elected shape to the leg's quantity.

An unresolved per-capita denominator target preserves a valid per-capita result; a missing
arc rejects it. Both cases run through derive_shapes, bind, and the guard. So does the
prune that leaves a per-capita query's menu for the shapes divided by a count of persons,
and the guard's refusal of a shape divided by anything else. Every named form is held,
not only per-person ones, and a denominator the question names is held by the two-case
rule (`quantity.check_denominator`), the refusal carrying the elected shape as its flagged
match, its level reading as nearest_real, and the denominators asked and found.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Collection, Sequence

import pytest

from dfo_apis.datasets.identities.adapter import (
    MemberReadBounds,
    check_reproducible,
    resolve_definition_members,
)
from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts
from dfo_apis.search.models.request import ParsedQuantity
from dfo_apis.search.models.response import NoDataPart, Resolution
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.quantity import QuantityOutput, posted_quantity_answer
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.v2.answer.projection import project_named
from dfo_apis.v2.edit_checks import unchecked
from dfo_apis.v2.naming import Named
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import RatingBinder, elected_reply
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._replies import NO_RATING
from tests.apis.v2.answer.conftest import CONTEXT
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, _load_json, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = "GDP per capita of Vietnam"
_SV = "Amount_EconomicActivity_GDP_Test_PerCapita"


def _gdp_arcs(*, denominator: dict | None) -> dict:
    # Modelled on the real dfo-dev arc for
    # Amount_EconomicActivity_GrossDomesticProduction_Nominal_PerCapita: its
    # measurementDenominator is a dcid-less ProvisionalNode.
    arcs: dict = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": "Nominal gross domestic product per capita"}]},
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if denominator is not None:
        arcs["measurementDenominator"] = denominator
    return arcs


class _ElectSingleShapeLLM:
    """Elects the sole candidate shape (index 0) with no constraint bindings
    and no also_plausible alternates -- the shape has no constraint slots, so
    an empty bindings list is a complete, valid bind() output for it."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(0, also_plausible=[]),
            None,
        )


def _run(*, denominator: dict | None, monkeypatch):
    nodes = {
        "country/VNM": {"label": "Vietnam", "type": "Country"},
        _SV: {
            "label": "Nominal gross domestic product per capita",
            "type": "StatisticalVariable",
            "arcs": _gdp_arcs(denominator=denominator),
        },
    }
    detect = {_QUERY: {"svs": [_SV], "cosine_scores": [0.9]}}
    graph = FakeGraph(nodes=nodes, detect=detect, resolve={"Vietnam": "country/VNM"}, obs={})

    # materialise itself is monkeypatched to a guaranteed-successful result --
    # these tests isolate the guard's own precedence decision from graph/sdmx
    # observation resolution, mirroring test_denominator_order.py's pattern.
    monkeypatch.setattr(
        "search.engine.region.materialise_step.materialise",
        lambda *args, **kwargs: Materialised(
            sv_dcids=[_SV],
            has_data=True,
            coverage=CoverageBare(has_data=True, window=None),
            # A real resolve path always populates this (Materialised's own
            # docstring); _assemble_definite_answer reads it unconditionally
            # to observe this Spec's own served measure partition.
            member_facts={_SV: ArcsMemberFacts(arcs=_gdp_arcs(denominator=denominator))},
        ),
    )

    return asyncio.run(
        resolve_variable(
            _QUERY,
            identity_version="spec1",
            entities=["Vietnam"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_ElectSingleShapeLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def test_unresolved_denominator_guard_does_not_fire(monkeypatch):
    """An unresolved denominator arc preserves the per-capita result."""
    result = _run(
        denominator={"nodes": [{"types": ["ProvisionalNode"], "provenanceId": "dc/base/Schema"}]},
        monkeypatch=monkeypatch,
    )
    assert result.status == "definite", (
        f"expected the guard to stand down for an unresolved-but-present denominator, "
        f"got status={result.status!r} reason={result.no_data_reason!r}"
    )
    assert len(result.specs) == 1
    assert result.specs[0].resolved.members[0].ref.ref == _SV


def test_genuinely_bare_denominator_guard_fires(monkeypatch):
    """A missing denominator rejects the base total for a per-capita query."""
    result = _run(denominator=None, monkeypatch=monkeypatch)
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"


# A per-person request read against the denominator each shape divides by.

_GNI = "Amount_EconomicActivity_GrossNationalIncome_Test"
_ODA_GNI_SHARE = "Amount_Oda_Test_AsFractionOf_" + _GNI
_ODA_AMOUNT = "Amount_Oda_Test"
_ADULTS = "Count_Person_15OrMoreYears"
_ALCOHOL_PER_ADULT = (
    "Amount_Consumption_Alcohol_15OrMoreYears_AsFractionOf_Count_Person_15OrMoreYears"
)
_ALCOHOL_TOTAL = "Amount_Consumption_Alcohol_Test"


def _sv_node(name: str, pop_type: str, meas_prop: str, denominator: str | None = None) -> dict:
    arcs: dict = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": name}]},
        "populationType": {"nodes": [{"dcid": pop_type}]},
        "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if denominator is not None:
        arcs["measurementDenominator"] = {"nodes": [{"dcid": denominator}]}
    return {"label": name, "type": "StatisticalVariable", "arcs": arcs}


_ODA_NODES = {
    "country/NOR": {"label": "Norway", "type": "Country"},
    _GNI: _sv_node("Gross national income", "EconomicActivity", "amount"),
    _ODA_GNI_SHARE: _sv_node("ODA as a share of GNI", "Oda", "amount", denominator=_GNI),
    _ODA_AMOUNT: _sv_node("ODA", "Oda", "amount"),
}

_TEACHERS = "Count_Teacher_Test"
_MURDER_PER_CAPITA = "Count_CriminalActivities_Murder_Test_AsFractionOf_Count_Person"
_TEACHER_NODES = {
    "country/KEN": {"label": "Kenya", "type": "Country"},
    _TEACHERS: _sv_node("Number of teachers", "Teacher", "count"),
    _MURDER_PER_CAPITA: _sv_node(
        "Murder cases per capita", "CriminalActivities", "count", denominator="Count_Person"
    ),
}

_FIXTURE_NODES = _load_json("graph_nodes.json")
_ALCOHOL_NODES = {
    "country/VNM": {"label": "Vietnam", "type": "Country"},
    _ADULTS: _FIXTURE_NODES[_ADULTS],
    _ALCOHOL_PER_ADULT: _FIXTURE_NODES[_ALCOHOL_PER_ADULT],
    _ALCOHOL_TOTAL: _sv_node("Alcohol consumption", "Consumption", "amount"),
}


class _ArcsSpyGraph(FakeGraph):
    """Records every `node_arcs_batch` request."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.arc_reads: list[list[str]] = []

    def node_arcs_batch(self, dcids, *, deadline=None):
        self.arc_reads.append(list(dcids))
        return super().node_arcs_batch(dcids, deadline=deadline)


class _MenuLLM(_ElectSingleShapeLLM):
    """Elects index 0 and keeps each bind prompt in `prompts`. It carries the quantity the
    part posts too (`posted`), which `_resolve` posts to the engine; `quantity_reads` keeps
    each list of denominators the engine reads that quantity over. It posts none, so the
    part reads as a plain amount."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.quantity_reads: list[list[GraphRef]] = []

    @property
    def posted(self) -> ParsedQuantity | None:
        return None

    async def generate_structured(self, *, prompt, system, schema):
        self.prompts.append(prompt)
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _resolve(
    query: str,
    *,
    nodes: dict,
    svs: list[str],
    place: tuple[str, str],
    monkeypatch,
    llm: _MenuLLM | None = None,
    obs: dict | None = None,
    without_data: frozenset[str] = frozenset(),
    graph_cls: type[_ArcsSpyGraph] = _ArcsSpyGraph,
    roles: list[DoorRole] | None = None,
    unstated: Collection[str] = (),
    coverage: CoverageSnapshot | None = None,
):
    """Resolve `query` over `svs`, ranked in that order, with bind electing the first shape
    on its menu, or as `llm` reads it, and the part's quantity as `llm` states it, and every shape materialising with data unless its
    members are in `without_data`. `roles` are the place's door roles. The binder rates
    each word of `unstated` not stated by the elected shape's series, and every other word
    stated."""
    name, dcid = place
    graph = graph_cls(
        nodes=nodes,
        detect={query: {"svs": svs, "cosine_scores": [0.9 - 0.01 * i for i in range(len(svs))]}},
        resolve={name: dcid},
        obs=obs or {},
    )

    def _materialise(shape, *args, **kwargs) -> Materialised:
        has_data = not set(shape.sv_arc_facts) <= without_data
        return Materialised(
            sv_dcids=list(shape.sv_arc_facts),
            has_data=has_data,
            coverage=CoverageBare(has_data=has_data, window=None),
            available_at_place=None if has_data else False,
            member_facts={sv: ArcsMemberFacts(arcs=nodes[sv]["arcs"]) for sv in shape.sv_arc_facts},
        )

    monkeypatch.setattr("search.engine.region.materialise_step.materialise", _materialise)
    llm = llm or _MenuLLM()

    def _listed(posted, denominators, *, variable) -> QuantityOutput:
        """The engine's own read of the posted quantity, keeping the denominators it read."""
        llm.quantity_reads.append(list(denominators))
        return posted_quantity_answer(posted, denominators, variable=variable)

    monkeypatch.setattr("search.engine.region.phase_rank_bind.posted_quantity_answer", _listed)
    result = asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            posted_quantity=llm.posted,
            entities=[name],
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=coverage or empty_coverage_snapshot(),
            entity_roles={name: roles} if roles else None,
            binder=RatingBinder(GeminiBinder(), dict.fromkeys(unstated, 0.0)),
        )
    )
    return result, graph, llm


@pytest.mark.parametrize(
    "svs",
    [[_ODA_GNI_SHARE, _ODA_AMOUNT], [_ODA_AMOUNT, _ODA_GNI_SHARE]],
    ids=["elects-gni-share", "elects-amount"],
)
def test_aid_per_capita_refuses_whichever_aid_shape_bind_elects(svs, monkeypatch):
    """dq-crs-048: aid as a share of GNI and an aid amount are both no per-capita series,
    so either election refuses `denominator_not_available`."""
    result, graph, _ = _resolve(
        "aid per capita from Norway",
        nodes=_ODA_NODES,
        svs=svs,
        place=("Norway", "country/NOR"),
        monkeypatch=monkeypatch,
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    # The denominator's kind is read once, in one batch.
    assert [read for read in graph.arc_reads if _GNI in read] == [[_GNI]]


def test_person_count_denominator_answers_a_per_capita_query(monkeypatch):
    """Alcohol consumption per adult divides by a count of persons, read from its
    denominator's arcs, so its election answers."""
    result, graph, _ = _resolve(
        "alcohol consumption per capita",
        nodes=_ALCOHOL_NODES,
        svs=[_ALCOHOL_PER_ADULT, _ALCOHOL_TOTAL],
        place=("Vietnam", "country/VNM"),
        monkeypatch=monkeypatch,
    )
    assert result.status == "definite", result.no_data_reason
    assert result.specs[0].resolved.members[0].ref.ref == _ALCOHOL_PER_ADULT
    assert [read for read in graph.arc_reads if _ADULTS in read] == [[_ADULTS]]


def test_off_topic_per_capita_series_stays_beside_the_named_shape(monkeypatch):
    """nd-07: the teacher count "teacher count per capita" names serves no per-person form,
    so it is listed as not electable beside the murder rate per capita, the menu's one
    admissible shape. Bind declines the murder rate and names the teacher count, which the
    refusal `denominator_not_available` flags."""
    result, _, llm = _resolve(
        "teacher count per capita in Kenya",
        nodes=_TEACHER_NODES,
        svs=[_TEACHERS, _MURDER_PER_CAPITA],
        place=("Kenya", "country/KEN"),
        monkeypatch=monkeypatch,
        llm=_ReadingLLM(None, nearest="Number of teachers"),
    )
    (prompt,) = llm.prompts
    menu, _, refused = prompt.partition("NOT ELECTABLE")
    assert _MURDER_PER_CAPITA in menu
    assert "Number of teachers (fails the form the query asks for)" in refused
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_TEACHERS]


def test_a_request_naming_no_form_lists_the_denominators_for_the_quantity_read(monkeypatch):
    """ "Germany's total ODA" names no form: the share of GNI's denominator is read once,
    for the name the quantity read lists it under, and bind sees the share beside the
    amount and no denominator list."""
    nodes = {**_ODA_NODES, "country/DEU": {"label": "Germany", "type": "Country"}}
    result, graph, llm = _resolve(
        "Germany's total ODA",
        nodes=nodes,
        svs=[_ODA_GNI_SHARE, _ODA_AMOUNT],
        place=("Germany", "country/DEU"),
        monkeypatch=monkeypatch,
    )
    assert result.status in ("definite", "candidates")
    assert [read for read in graph.arc_reads if _GNI in read] == [[_GNI]]
    (prompt,) = llm.prompts
    assert _ODA_GNI_SHARE in prompt
    assert _ODA_AMOUNT in prompt.replace(_ODA_GNI_SHARE, "")
    assert "DENOMINATORS" not in prompt
    (listed,) = llm.quantity_reads
    assert [(ref.ref, ref.label) for ref in listed] == [(_GNI, "Gross national income")]


class _DenominatorReadFailsGraph(_ArcsSpyGraph):
    """Fails every arcs read that names the GNI denominator, as a graph read that omits
    it from both the batch and its retry does."""

    def node_arcs_batch(self, dcids, *, deadline=None):
        if _GNI in dcids:
            raise GraphInfraError(f"graph /v2/node omitted {[_GNI]!r}")
        return super().node_arcs_batch(dcids, deadline=deadline)


def test_a_failed_denominator_read_leaves_a_formless_request_answering(monkeypatch):
    """ "Germany's total ODA" names no form, so a failed read of the share of GNI's
    denominator only leaves that denominator off the quantity read's list."""
    nodes = {**_ODA_NODES, "country/DEU": {"label": "Germany", "type": "Country"}}
    result, _, llm = _resolve(
        "Germany's total ODA",
        nodes=nodes,
        svs=[_ODA_GNI_SHARE, _ODA_AMOUNT],
        place=("Germany", "country/DEU"),
        monkeypatch=monkeypatch,
        graph_cls=_DenominatorReadFailsGraph,
    )
    assert result.status in ("definite", "candidates")
    (listed,) = llm.quantity_reads
    assert _GNI not in [ref.ref for ref in listed]


def test_a_failed_denominator_read_fails_a_request_naming_a_form(monkeypatch):
    """ "aid per capita" names a form, whose check needs the denominator's kind."""
    with pytest.raises(GraphInfraError):
        _resolve(
            "aid per capita from Norway",
            nodes=_ODA_NODES,
            svs=[_ODA_GNI_SHARE, _ODA_AMOUNT],
            place=("Norway", "country/NOR"),
            monkeypatch=monkeypatch,
            graph_cls=_DenominatorReadFailsGraph,
        )


@pytest.mark.parametrize("stated_form", ["rate", None], ids=["stated-form", "base-only"])
def test_a_failed_denominator_read_fails_a_request_the_model_reads_a_quantity_in(
    stated_form, monkeypatch
):
    """ "debt to national income" names no form a phrase reads, so a failed read of the GNI
    denominator leaves the quantity read listing only "none of these". A stated form or a denominator
    index would then be judged on reads that are missing, so the read's error is raised
    where a `denominator_not_available` refusal would blame the series."""
    llm = _ReadingLLM(
        "External debt (% of GNI)",
        base_words="national income",
        stated_form=stated_form,
    )
    with pytest.raises(GraphInfraError):
        _resolve(
            "debt to national income",
            nodes=_DEBT_NODES,
            svs=_DEBT_MENU,
            place=_GHANA,
            monkeypatch=monkeypatch,
            llm=llm,
            graph_cls=_DenominatorReadFailsGraph,
        )


# Debt menus: a dollar level, a share of GNI, a UN ratio whose name alone states its base,
# and a military share of GDP that puts GDP on the menu's denominator list.

_GHANA = ("Ghana", "country/GHA")
_GDP = "Amount_EconomicActivity_GDP_Test"
_DEBT_LEVEL = "Amount_Debt_Test_Nominal"
_DEBT_GNI = "Amount_Debt_Test_AsFractionOf_" + _GNI
_DEBT_UN = "undata/Debt_Test_GDP_Ratio"
_DEBT_GDP = "Amount_Debt_Test_AsFractionOf_" + _GDP
_MILITARY_GDP = "Amount_Military_Test_AsFractionOf_" + _GDP
_DEBT_PER_CAPITA = "Amount_Debt_Test_PerCapita"
# Debt service split by creditor type, its values named with the graph's code-system
# suffix. The debt nodes hold it; a menu lists it where a test offers it.
_CREDITOR_TYPE = "idsCreditorType"
_PRIVATE_CREDITORS = "IDSCreditorTypePRVT"
_OFFICIAL_CREDITORS = "IDSCreditorTypeOFFT"
_SERVICE_PRIVATE = "Amount_DebtService_Test_" + _PRIVATE_CREDITORS
_SERVICE_OFFICIAL = "Amount_DebtService_Test_" + _OFFICIAL_CREDITORS
_GDP_LINKED = "IDSCreditorTypeGDPL"
_SERVICE_GDP_LINKED = "Amount_DebtService_Test_" + _GDP_LINKED


def _unnamed_sv_node(dcid: str, pop_type: str, meas_prop: str) -> dict:
    """A StatVar node the graph gives no name, labelled by its dcid as a nameless read is."""
    node = _sv_node(dcid, pop_type, meas_prop)
    del node["arcs"]["name"]
    return node


def _creditor_node(name: str, creditor: str) -> dict:
    node = _sv_node(name, "DebtService", "amount")
    node["arcs"]["constraintProperties"] = {"nodes": [{"dcid": _CREDITOR_TYPE}]}
    node["arcs"][_CREDITOR_TYPE] = {"nodes": [{"dcid": creditor}]}
    return node


_DEBT_NODES = {
    "country/GHA": {"label": "Ghana", "type": "Country"},
    _GDP: _sv_node("Gross domestic product", "EconomicActivity", "amount"),
    _GNI: _sv_node("Gross national income", "EconomicActivity", "amount"),
    _DEBT_LEVEL: _sv_node("External debt (current US$)", "Debt", "amount"),
    _DEBT_GNI: _sv_node("External debt (% of GNI)", "Debt", "amount", denominator=_GNI),
    _DEBT_UN: _sv_node("External debt to GDP ratio", "Debt", "value"),
    _DEBT_GDP: _sv_node("External debt (% of GDP)", "Debt", "amount", denominator=_GDP),
    _MILITARY_GDP: _sv_node("Military spending (% of GDP)", "Military", "amount", denominator=_GDP),
    _DEBT_PER_CAPITA: _sv_node(
        "External debt per capita", "Debt", "amount", denominator="Count_Person"
    ),
    _CREDITOR_TYPE: {"label": "IDS creditor type", "type": "Property"},
    _PRIVATE_CREDITORS: {"label": "private creditors (IDS creditor type)", "type": "Enum"},
    _OFFICIAL_CREDITORS: {"label": "official creditors (IDS creditor type)", "type": "Enum"},
    _SERVICE_PRIVATE: _creditor_node("Debt service to private creditors", _PRIVATE_CREDITORS),
    _SERVICE_OFFICIAL: _creditor_node("Debt service to official creditors", _OFFICIAL_CREDITORS),
    _GDP_LINKED: {"label": "holders of GDP-linked bonds (IDS creditor type)", "type": "Enum"},
    _SERVICE_GDP_LINKED: _creditor_node("Debt service to GDP-linked bondholders", _GDP_LINKED),
}
_DEBT_MENU = [_DEBT_LEVEL, _DEBT_GNI, _DEBT_UN, _MILITARY_GDP]
_CREDITOR_MENU = [*_DEBT_MENU, _SERVICE_PRIVATE, _SERVICE_OFFICIAL]
_GDP_LINKED_MENU = [*_DEBT_MENU, _SERVICE_GDP_LINKED]
_OBS = {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}


_SHARE_OF_GNI = "External debt (% of GNI)"


class _ReadingLLM(_MenuLLM):
    """Elects the shape labelled `elect`, nominates the shapes labelled `also`, and posts
    the quantity with `stated_form` as its form and the phrase's words `base_words` as its
    base, with `unplaced` as the phrases it places nowhere. With no `elect` it asks, naming the NOT ELECTABLE entry
    labelled `nearest` as nearest, or none."""

    def __init__(
        self,
        elect: str | None,
        *,
        base_words: str | None = None,
        stated_form: str | None = None,
        also: tuple[str, ...] = (),
        unplaced: tuple[str, ...] = (),
        nearest: str | None = None,
    ) -> None:
        super().__init__()
        self.elect = elect
        self.base_words = base_words
        self.stated_form = stated_form
        self.also = also
        self.unplaced = unplaced
        self.nearest = nearest

    @property
    def posted(self) -> ParsedQuantity | None:
        """The quantity the part posts: its stated form, with the base on a rate or share.
        A base with no stated form posts as a rate, the form "X to Y" reads as."""
        form = self.stated_form or ("rate" if self.base_words is not None else None)
        if form is None:
            return None
        base = self.base_words if form in ("rate", "share") else None
        return ParsedQuantity(form=form, base=base)

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        self.prompts.append(prompt)
        menu, _, refused = prompt.partition("NOT ELECTABLE")
        labels = re.findall(r"^Shape (\d+):\n  label: (.+)$", menu, flags=re.MULTILINE)
        if self.elect is None:
            named = re.findall(r"^  (\d+): (.+) \(fails .+\)$", refused, flags=re.MULTILINE)
            output = _UniversalBindOutput(
                chosen_shape_index=0,
                ask="no shape on the menu measures this",
                nearest_refused_index=next(
                    (int(i) for i, label in named if label == self.nearest), None
                ),
                unplaced=list(self.unplaced),
            )
            return output, None
        chosen = next(int(i) for i, label in labels if label == self.elect)
        output = elected_reply(
            chosen,
            also_plausible=[int(i) for i, label in labels if label in self.also],
            unplaced=list(self.unplaced),
        )
        return output, None


def _resolve_debt(
    query: str,
    llm: _ReadingLLM,
    monkeypatch,
    *,
    obs: dict | None = None,
    menu: list[str] = _DEBT_MENU,
    without_data: frozenset[str] = frozenset(),
    nodes: dict = _DEBT_NODES,
    unstated: Collection[str] = (),
):
    result, _, _ = _resolve(
        query,
        nodes=nodes,
        svs=menu,
        place=_GHANA,
        monkeypatch=monkeypatch,
        llm=llm,
        obs=obs,
        without_data=without_data,
        unstated=unstated,
    )
    return result


def _members(spec) -> list[str]:
    return [sv.ref.ref for sv in spec.resolved.members]


def _assert_refuses_unread(result, words: Sequence[str], members: Sequence[str]) -> None:
    """`result` refuses `qualifier_not_bound` on each of `words`, a run of the variable the
    binder rated the elected series not stating, with that series, of `members`, as its
    flagged match."""
    assert (result.status, result.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert [(q.text, q.disposition, q.evidence) for q in result.unbound_qualifiers] == [
        (word, "no_vocabulary", "uncovered") for word in words
    ]
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == list(members)


@pytest.mark.parametrize(
    ("query", "unplaced", "unread", "asked"),
    [
        ("debt to GDP ratio", (), (), _GDP),
        ("debt service as a share of exports", (), ("service", "exports"), None),
        ("measles debt to GDP ratio", ("measles",), (), _GDP),
    ],
    ids=["rate", "share", "rate-unplaced-word"],
)
def test_a_level_refused_on_its_form_is_flagged_when_bind_declines_and_names_it(
    query, unplaced, unread, asked, monkeypatch
):
    """A rate or a share the dollar level does not serve leaves the level off the menu as
    not electable. Bind declines the shapes left and names the level as nearest, so the part
    refuses `denominator_not_available` flagging it, before any read
    (`phase_place_materialise._declined_refusal`). The flagged level's trace records the
    words bind leaves unplaced, and the words of the variable the binder rates the level
    not stating as ``uncovered``, which the refusal does not name, and each of them departs
    once. The GDP a rate's text names after "to" is its base (`quantity.measure_text_base`),
    which the refusal states as asked, and no uncovered word."""
    llm = _ReadingLLM(None, nearest="External debt (current US$)", unplaced=unplaced)
    result = _resolve_debt(query, llm, monkeypatch, unstated=[word.casefold() for word in unread])

    (prompt,) = llm.prompts
    menu, _, refused = prompt.partition("NOT ELECTABLE")
    assert "External debt (current US$)" not in menu
    assert "External debt (current US$) (fails the form the query asks for)" in refused
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_DEBT_LEVEL]
    assert [(q.text, q.evidence) for q in flagged.resolved.trace.query_qualifiers] == [
        *((word, None) for word in unplaced),
        *((word, "uncovered") for word in unread),
    ]
    assert result.unbound_qualifiers == ()
    assert [(f.code, f.asked) for f in result.departure_facts.values()] == [
        ("measure_not_applied", word) for word in (*unplaced, *unread)
    ]
    assert result.nearest_real is None
    assert result.denominator is not None
    named = result.denominator.asked
    assert (named.ref if named is not None else None, result.denominator.found) == (asked, None)
    assert "materialise" not in result.timing_by_step


@pytest.mark.parametrize("query", ["aid density", "aid per capita"])
@pytest.mark.parametrize(
    ("nearest", "flagged"), [("ODA", [_ODA_AMOUNT]), (None, [])], ids=["named", "none-named"]
)
def test_a_density_no_reading_serves_binds_over_an_empty_menu(
    query: str, nearest: str | None, flagged: list[str], monkeypatch
):
    """Neither the ODA amount nor its share of GNI is a density or a per-person series, so
    no reading of "aid density" or "aid per capita" is admissible. Bind runs over an empty
    menu with both readings not electable, and the part refuses on the form, flagging the
    reading the model names as nearest, or nothing when it names none, with no exception."""
    llm = _ReadingLLM(None, nearest=nearest)
    result, _, _ = _resolve(
        query,
        nodes=_ODA_NODES,
        svs=[_ODA_AMOUNT, _ODA_GNI_SHARE],
        place=("Norway", "country/NOR"),
        monkeypatch=monkeypatch,
        llm=llm,
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    assert [m for spec in result.flagged_match or () for m in _members(spec)] == flagged
    (prompt,) = llm.prompts
    assert "CANDIDATE SHAPES (0 total)" in prompt


def test_a_matching_denominator_answers(monkeypatch):
    """A posted base of "gross national income" names the denominator of that label, so
    the share of GNI answers with no unverified base."""
    result = _resolve_debt(
        "debt as a share of gross national income",
        _ReadingLLM("External debt (% of GNI)", base_words="gross national income"),
        monkeypatch,
    )
    assert result.status == "definite", result.no_data_reason
    assert _members(result.specs[0]) == [_DEBT_GNI]
    assert not [w for w in result.warnings if w.code == "denominator_unverified"]


@pytest.mark.parametrize(
    ("base_words", "unverified"),
    [("national income", True), (None, False), ("export earnings", False)],
    ids=["grounded", "no-words", "words-the-phrase-lacks"],
)
def test_a_base_no_listed_denominator_names_warns_only_when_grounded(
    base_words, unverified, monkeypatch
):
    """A posted base no listed denominator's name matches reads as "none of these"
    (`quantity.posted_quantity_answer`). Grounding decides: on words the phrase holds the
    share of GNI answers warning that its base is unverified, and on no words, or words the
    phrase lacks, the phrase names no base and it answers with no warning."""
    result = _resolve_debt(
        "debt as a share of national income",
        _ReadingLLM("External debt (% of GNI)", base_words=base_words),
        monkeypatch,
    )
    assert (result.status, result.no_data_reason) == ("definite", None)
    warned = any(w.code == "denominator_unverified" for w in result.warnings)
    assert warned is unverified


@pytest.mark.parametrize(
    ("query", "base_words"),
    [
        ("debt-to-GDP ratio", "GDP"),
        ("government debt-to-GDP", "GDP"),
        ("tax-to-GDP ratio", "GDP"),
        ("Debt-to-gdp", "gdp"),
    ],
    ids=["debt-to-GDP", "government-debt-to-GDP", "tax-to-GDP", "lowercase"],
)
def test_a_base_inside_a_hyphenated_ratio_grounds(query, base_words, monkeypatch):
    """The live quantity read quotes "GDP" for "debt-to-GDP ratio", inside what the
    tokeniser holds as one word. The quote grounds, so the share of GNI refuses as it
    does for "debt to GDP ratio"."""
    result = _resolve_debt(
        query,
        _ReadingLLM("External debt (% of GNI)", base_words=base_words),
        monkeypatch,
    )
    assert (result.status, result.no_data_reason) == ("no_data", "denominator_not_available")
    assert result.denominator is not None
    assert result.denominator.asked is not None and result.denominator.asked.ref == _GDP
    assert result.denominator.found is not None and result.denominator.found.ref == _GNI


@pytest.mark.parametrize(
    ("query", "base_words", "menu", "elect", "asked"),
    [
        ("debt as a share of GDP", "GDP", _DEBT_MENU, _SHARE_OF_GNI, _GDP),
        ("debt as a share of GDP", "share", _DEBT_MENU, _SHARE_OF_GNI, None),
        ("debt ratio", "ratio", _DEBT_MENU, _SHARE_OF_GNI, None),
        # A per-person phrase leaves the share of GNI not electable, so bind asks.
        ("debt per capita", "capita", _DEBT_MENU, None, None),
        ("debt to GDP", "GDP", _CREDITOR_MENU, _SHARE_OF_GNI, _GDP),
        ("debt to GDP", "GDP", _GDP_LINKED_MENU, _SHARE_OF_GNI, _GDP),
        (
            "debt to GDP of private creditors",
            "GDP",
            _CREDITOR_MENU,
            _SHARE_OF_GNI,
            _GDP,
        ),
    ],
    ids=[
        "share-of-GDP",
        "share",
        "ratio",
        "capita",
        "GDP-beside-creditor-types",
        "GDP-beside-a-label-holding-it",
        "quote-reaching-past-a-creditor-type",
    ],
)
def test_a_quote_of_form_words_alone_names_no_base(
    query, base_words, menu, elect, asked, monkeypatch
):
    """The live quantity read answers "poverty headcount ratio" with GDP quoted as
    "ratio". A quote names a base only when it holds a word beyond form wording, so
    "share of GDP" names GDP and the share of GNI refuses, while "share", "ratio" and
    "capita", per-head wording on its own, name no base. "GDP" grounds on a menu whose
    slots hold creditor types, since no value's label occurs in the phrase around it;
    "holders of GDP-linked bonds" holds the word but the phrase does not hold the label.
    A quote holding a value's span grounds on the words it leaves outside it: "GDP of
    private creditors" leaves "GDP of" beside the creditor type "private creditors", as
    "total government spending" leaves "total spending" beside the value "Government"."""
    result = _resolve_debt(
        query,
        _ReadingLLM(elect, base_words=base_words),
        monkeypatch,
        menu=menu,
    )
    named = result.denominator.asked if result.denominator is not None else None
    assert (named.ref if named is not None else None) == asked
    if asked is not None:
        assert result.no_data_reason == "denominator_not_available"


def test_a_mismatched_denominator_refuses_with_both_denominators(monkeypatch):
    """Ghana's debt to GDP ratio, elected on the share of GNI: the refusal flags the share,
    offers the debt level as nearest_real, and names GDP asked and GNI found."""
    obs = {
        f"{_DEBT_LEVEL}|country/GHA": [
            {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}
        ]
    }
    result = _resolve_debt(
        "debt to GDP ratio",
        _ReadingLLM("External debt (% of GNI)", base_words="GDP"),
        monkeypatch,
        obs=obs,
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_DEBT_GNI]
    assert result.denominator is not None
    assert result.denominator.asked is not None and result.denominator.asked.ref == _GDP
    assert result.denominator.found is not None and result.denominator.found.ref == _GNI
    (nearest,) = result.nearest_real or ()
    assert _members(nearest) == [_DEBT_LEVEL]
    assert nearest.relaxation.property_dcid == "measurementDenominator"
    assert nearest.relaxation.dropped_value_dcids == [_GNI]
    # The assembled part carries both on the wire.
    (part,) = assemble_region(
        result, extra_warnings=[], start_ms=0, engine_build="test", max_candidates=5
    ).parts
    assert isinstance(part, NoDataPart)
    wire = part.model_dump(mode="json", exclude_none=True)["no_data"]
    assert [s["spec_id"] for s in wire["nearest_real"]] == [nearest.spec_id]
    assert wire["denominator"] == {
        "asked": {"ref": _GDP, "label": "Gross domestic product"},
        "found": {"ref": _GNI, "label": "Gross national income"},
    }


# Ghana's recorded debt menu (design worked example "What is Ghana's debt to GDP ratio"),
# with the dev graph's dcids, names and arcs. The IDS share of GNI states no qualifier,
# since its denominator carries the price basis, while the stock is in current US dollars.
# Role arcs are left off so the series bind Ghana as their subject.

_IDS_STOCK = "Amount_FinancialPosition_AmountOutstanding_Nominal"
_IDS_SHARE_OF_GNI = (
    "Amount_FinancialPosition_AmountOutstanding_AsAFractionOf_"
    "PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal"
)
_GNI_REAL = "PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal"
_GDP_REAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_MILITARY_SHARE_OF_GDP = (
    "Amount_EconomicActivity_ExpenditureActivity_MilitaryExpenditure_Government_AsFractionOf_"
    + _GDP_REAL
)


def _ids_node(name: str, code: str, *, qualifier: str | None, denominator: str | None) -> dict:
    node = _sv_node(name, "FinancialPosition", "amount", denominator=denominator)
    arcs = node["arcs"]
    arcs["constraintProperties"] = {
        "nodes": [{"dcid": "financialPositionType"}, {"dcid": "sourceIndicatorCode"}]
    }
    arcs["financialPositionType"] = {"nodes": [{"dcid": "AmountOutstanding"}]}
    arcs["sourceIndicatorCode"] = {"nodes": [{"value": code}]}
    if qualifier is not None:
        arcs["measurementQualifier"] = {"nodes": [{"dcid": qualifier}]}
    return node


_GHANA_DEBT_NODES = {
    "country/GHA": {"label": "Ghana", "type": "Country"},
    _GDP_REAL: _sv_node("Nominal gross domestic product", "EconomicActivity", "amount"),
    _GNI_REAL: _sv_node("Gross national income", "EconomicUnit", "primaryIncome"),
    _IDS_STOCK: _ids_node(
        "Outstanding external debt (current US$)",
        "DT.DOD.DECT.CD",
        qualifier="Nominal",
        denominator=None,
    ),
    _IDS_SHARE_OF_GNI: _ids_node(
        "Outstanding external debt (% of GNI)",
        "DT.DOD.DECT.GN.ZS",
        qualifier=None,
        denominator=_GNI_REAL,
    ),
    _MILITARY_SHARE_OF_GDP: _sv_node(
        "Percent of nominal GDP spent on military activities",
        "EconomicActivity",
        "amount",
        denominator=_GDP_REAL,
    ),
}


def test_ghana_debt_to_gdp_flags_the_share_of_gni_with_the_debt_stock_nearest(monkeypatch):
    """The stock serves no ratio and is not electable. Bind elects the share of GNI and
    names GDP as the base, which the share does not divide by, so the part refuses
    `denominator_not_available`, flagging the share of GNI with the debt stock as its
    nearest real reading and naming GDP asked and GNI found."""
    obs = {
        f"{_IDS_STOCK}|country/GHA": [
            {"earliestDate": "1970", "latestDate": "2023", "obsCount": 54}
        ]
    }
    llm = _ReadingLLM(
        "Outstanding external debt (% of GNI)",
        base_words="GDP",
    )
    result, _, _ = _resolve(
        "debt to GDP ratio",
        nodes=_GHANA_DEBT_NODES,
        svs=[_IDS_STOCK, _IDS_SHARE_OF_GNI, _MILITARY_SHARE_OF_GDP],
        place=_GHANA,
        monkeypatch=monkeypatch,
        llm=llm,
        obs=obs,
    )

    (prompt,) = llm.prompts
    assert "Outstanding external debt (current US$) (fails the form" in prompt
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_IDS_SHARE_OF_GNI]
    (nearest,) = result.nearest_real or ()
    assert _members(nearest) == [_IDS_STOCK]
    assert nearest.relaxation.dropped_value_dcids == [_GNI_REAL]
    assert result.denominator is not None
    assert result.denominator.asked is not None and result.denominator.asked.ref == _GDP_REAL
    assert result.denominator.found is not None and result.denominator.found.ref == _GNI_REAL


_CREDITOR_AND_DEBTOR = RoleNames(donor="creditor", recipient="debtor")
_CREDITOR = RoleNames(donor="creditor", recipient=None)
_OWED_BY_GHANA = ("country/NOR", "country/GHA")
_OWED_TO_GHANA = ("country/GHA", ABSENT_ENTITY)


def _debt_share_question(words, side, roles, rows, monkeypatch):
    """The answer to "debt as a share of GDP" with `words` naming Ghana on `side`, the graph
    it read and its coverage. The share of GNI has no flow role. The stock has `roles`, and
    rows at the (creditor, debtor) pair `rows`."""
    stock = _GHANA_DEBT_NODES[_IDS_STOCK]
    declared = [{"dcid": role} for role in (roles.donor, roles.recipient) if role]
    flows = {"observationProperties": {"nodes": declared}}
    index = build_coverage_index(
        [(_IDS_STOCK, "f1", *rows, [2019, 2020, 2021])],
        role_names={_IDS_STOCK: roles},
    )
    coverage = FakeCoverageService(index).snapshot()
    result, graph, _ = _resolve(
        f"debt as a share of GDP {words}",
        nodes={
            **_GHANA_DEBT_NODES,
            "country/NOR": {"label": "Norway", "type": "Country"},
            _IDS_STOCK: {**stock, "arcs": {**stock["arcs"], **flows}},
        },
        svs=[_IDS_STOCK, _IDS_SHARE_OF_GNI, _MILITARY_SHARE_OF_GDP],
        place=_GHANA,
        monkeypatch=monkeypatch,
        llm=_ReadingLLM("Outstanding external debt (% of GNI)", base_words="GDP"),
        roles=None if side is None else [DoorRole(axis=side, span=words)],
        coverage=coverage,
    )
    return result, graph, coverage


@pytest.mark.parametrize(
    ("words", "side", "roles", "rows", "offered"),
    [
        pytest.param(
            "from Ghana", "origin", _CREDITOR_AND_DEBTOR, _OWED_BY_GHANA, None, id="from-debtor"
        ),
        pytest.param("from Ghana", "origin", _CREDITOR, _OWED_TO_GHANA, "origin", id="from"),
        pytest.param("to Ghana", "destination", _CREDITOR, _OWED_TO_GHANA, None, id="to-creditor"),
        pytest.param(
            "to Ghana",
            "destination",
            _CREDITOR_AND_DEBTOR,
            _OWED_BY_GHANA,
            "destination",
            id="to",
        ),
        pytest.param(
            "Ghana", None, _CREDITOR_AND_DEBTOR, _OWED_BY_GHANA, "destination", id="no-side"
        ),
    ],
)
def test_a_level_reads_the_place_on_the_side_the_question_states(
    words, side, roles, rows, offered, monkeypatch
):
    """The share of GNI has no flow role and reads Ghana as its subject. The stock has a
    creditor, a debtor or both, so it is offered with Ghana on the side the question states
    alone. Where the question states none it is offered for the debt Ghana owes, and names
    Ghana as the recipient."""
    result, _, _ = _debt_share_question(words, side, roles, rows, monkeypatch)
    assert result.no_data_reason == "denominator_not_available"
    assert [_members(spec) for spec in result.flagged_match or ()] == [[_IDS_SHARE_OF_GNI]]
    assert [
        (_members(spec), [(e.role, e.ref) for e in spec.resolved.entities])
        for spec in result.nearest_real or ()
    ] == ([] if offered is None else [([_IDS_STOCK], [(offered, "country/GHA")])])


@pytest.mark.parametrize(("words", "side"), [("of Ghana", None), ("to Ghana", "destination")])
def test_an_offered_level_answers_when_a_client_posts_it_back(words, side, monkeypatch):
    """`/api` clients post the offered identity, and `/v2` clients follow the offer's link, whose
    definition the dataset build resolves (`resolve_definition_members`). Both read the stock with
    Ghana as the debtor, as the offer's sentence says."""
    result, graph, coverage = _debt_share_question(
        words, side, _CREDITOR_AND_DEBTOR, _OWED_BY_GHANA, monkeypatch
    )
    response = assemble_region(
        result,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        query=f"debt as a share of GDP {words}",
    )
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    (level,) = part.no_data.nearest_real or ()
    assert level.resolved.rendered_sentence == (
        "Ghana's outstanding external debt owed to all creditors, 2019 to 2021."
    )
    reader = FakeGraphReader(
        arcs={
            sv: {
                name: tuple(node.get("dcid") or node["value"] for node in arc["nodes"])
                for name, arc in graph.node_arcs_batch([sv])[sv].items()
            }
            for sv in (_IDS_STOCK, _IDS_SHARE_OF_GNI)
        }
    )

    back = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=level.definition.identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=coverage,
        options=EngineOptions(materialise_graph=reader),
    )
    assert (back.status, back.no_data_reason) == ("definite", None)
    (answered,) = back.specs
    assert answered.resolved.entities == level.resolved.entities
    assert answered.spec_id == level.spec_id

    named = Named()
    with unchecked():
        (projected,) = project_named(response, context=CONTEXT, named=named).answer["parts"]
    (link,) = [a["dataset"] for a in projected["alternatives"] if a["relation"] == "nearest"]
    assert projected["refusal"]["next"] == [{"method": "GET", "href": link["href"]}]
    definition = named.unwritten(projected)[link["id"]].definition
    shapes = resolve_definition_members(
        MemberQuery(definition),
        spec_id=link["id"],
        graph=reader,
        enumerator=MemberEnumerator(),
        code_index=get_index(),
        bounds=MemberReadBounds(subject_ceiling=20_000, deadline=time.monotonic() + 60),
    ).shapes
    check_reproducible(MemberQuery(definition), spec_id=link["id"], shape=shapes[0])
    assert [shape.stat_var for shape in shapes] == [f"dcid:{_IDS_STOCK}"]


@pytest.mark.parametrize(
    ("elect", "base_words", "also", "status", "unverified"),
    [
        ("External debt (% of GNI)", "exports", (), "definite", ['"Gross national income"']),
        # With no quote of the base, "exports" is a word of the variable no reader reads
        # and the series does not state.
        ("External debt (% of GNI)", None, (), "no_data", []),
        ("External debt (% of GNI)", "export earnings", (), "no_data", []),
        # The quoted base leaves the level not electable, so bind asks, naming it nearest.
        (None, "exports", (), "no_data", []),
        (
            "External debt (% of GNI)",
            "exports",
            ("External debt (% of GDP)", "External debt per capita"),
            "candidates",
            ['"Gross national income"', '"Gross domestic product"', '"people"'],
        ),
        ("External debt per capita", "exports", (), "definite", ['"people"']),
    ],
    ids=[
        "quoted",
        "unquoted",
        "words-the-phrase-lacks",
        "quoted-refuses-a-level",
        "candidates-each-warn",
        "per-person-names-people",
    ],
)
def test_none_of_these_leaves_a_shape_with_a_denominator_arc_unverified(
    elect, base_words, also, status, unverified, monkeypatch
):
    """ "debt to exports ratio" names exports, and the read matches it to no DENOMINATORS
    entry. "None of these" is the absence of a match, so it decides nothing about the share
    of GNI's arc: the share answers, warning `denominator_unverified` with the question's
    words for the base beside the arc's graph name, or people for a per-person series. Each
    warning carries the spec_id of the spec it qualifies, a definite answer's one spec or
    each candidate in candidate order. The quoted base still refuses a level, which
    divides by nothing. A read naming "none of these" on no words of the phrase names no
    base, so "exports" is unread on the share of GNI, which the binder rates not stating
    it, and the part refuses `qualifier_not_bound` on it without the warning."""
    result = _resolve_debt(
        "debt to exports ratio",
        _ReadingLLM(
            elect,
            base_words=base_words,
            also=also,
            nearest="External debt (current US$)",
        ),
        monkeypatch,
        menu=[*_DEBT_MENU, _DEBT_GDP, _DEBT_PER_CAPITA],
        obs={f"{sv}|country/GHA": [_OBS] for sv in (_DEBT_GDP, _DEBT_PER_CAPITA)},
        unstated=["exports"],
    )
    assert result.status == status, result.no_data_reason
    warnings = [w for w in result.warnings if w.code == "denominator_unverified"]
    assert len(warnings) == len(unverified)
    for warning, found in zip(warnings, unverified, strict=True):
        assert '"exports"' in warning.message and found in warning.message
    if warnings:
        assert [w.spec_id for w in warnings] == [spec.spec_id for spec in result.specs]
    if status == "no_data" and elect is not None:
        _assert_refuses_unread(result, ["exports"], [_DEBT_GNI])
    elif status == "no_data":
        assert result.no_data_reason == "denominator_not_available"
        assert result.denominator is not None
        assert result.denominator.asked is None
        assert result.denominator.found is None


def test_a_provisional_per_capita_series_names_people_as_its_base(monkeypatch):
    """Base Data Commons holds `PerCapita` as a ProvisionalNode. A series dividing by it
    states people as its base, as one dividing by `Count_Person` does, so its
    `denominator_unverified` warning names people beside the question's words."""
    per_capita = _sv_node("External debt per capita", "Debt", "amount")
    per_capita["arcs"]["measurementDenominator"] = {
        "nodes": [{"dcid": "PerCapita", "types": ["ProvisionalNode"]}]
    }
    result = _resolve_debt(
        "debt to exports ratio",
        _ReadingLLM("External debt per capita", base_words="exports"),
        monkeypatch,
        menu=[*_DEBT_MENU, _DEBT_PER_CAPITA],
        obs={f"{_DEBT_PER_CAPITA}|country/GHA": [_OBS]},
        nodes={**_DEBT_NODES, _DEBT_PER_CAPITA: per_capita},
    )
    assert result.status == "definite", result.no_data_reason
    (warning,) = [w for w in result.warnings if w.code == "denominator_unverified"]
    assert '"exports"' in warning.message and '"people"' in warning.message


@pytest.mark.parametrize(
    "nodes",
    [
        _DEBT_NODES,
        {**_DEBT_NODES, _GDP: _unnamed_sv_node(_GDP, "EconomicActivity", "amount")},
    ],
    ids=["listed", "listed-unnamed"],
)
def test_a_series_stating_its_base_only_in_its_name_answers_unverified(nodes, monkeypatch):
    """The warning quotes the question's own words for the base, "GDP", whichever entry the
    read named, and so never the dcid a denominator the graph gives no name is listed
    under."""
    result = _resolve_debt(
        "debt to GDP ratio",
        _ReadingLLM("External debt to GDP ratio", base_words="GDP"),
        monkeypatch,
        nodes=nodes,
    )
    assert result.status == "definite", result.no_data_reason
    (warning,) = [w for w in result.warnings if w.code == "denominator_unverified"]
    assert '"GDP"' in warning.message
    assert _GDP not in warning.message


def test_a_form_only_the_part_posts_refuses_the_level_before_bind(monkeypatch):
    """ "debt to GDP" names no form a phrase pattern reads. The part posts a rate on GDP,
    read before admissibility, so the dollar level is not electable, the FRAME states the
    form and the base as the caller's, and the part refuses
    `denominator_not_available` flagging the level bind names as nearest."""
    llm = _ReadingLLM(
        None,
        nearest="External debt (current US$)",
        base_words="GDP",
        stated_form="rate",
    )
    result = _resolve_debt("debt to GDP", llm, monkeypatch)

    (prompt,) = llm.prompts
    frame, _, rest = prompt.partition("CANDIDATE SHAPES")
    menu, _, refused = rest.partition("NOT ELECTABLE")
    assert "  form: rate [caller]\n  base: Gross domestic product [caller]\n" in frame
    assert "External debt (current US$)" not in menu
    assert "External debt (current US$) (fails the form the query asks for)" in refused
    assert (result.status, result.no_data_reason) == ("no_data", "denominator_not_available")
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_DEBT_LEVEL]


@pytest.mark.parametrize(
    "query,elect,base_words,stated_form,status,traced,member",
    [
        # "debt to GDP" names no form a phrase pattern reads; a posted rate joins beside
        # its base. Posted with no quantity, the text names GDP as its base
        # (`quantity.measure_text_base`) and no form, so the dollar level, which divides
        # by no GDP, refuses on the base, its trace stating no form.
        ("debt to GDP", "External debt (current US$)", None, None, "no_data", None, _DEBT_LEVEL),
        (
            "debt to GDP",
            "External debt to GDP ratio",
            "GDP",
            "rate",
            "definite",
            "rate",
            _DEBT_UN,
        ),
        # "ratio" names a rate, so the model's form is not read, and the share of GNI
        # refuses on the GDP it does not state.
        (
            "debt to GDP ratio",
            "External debt (% of GNI)",
            None,
            "per_person",
            "no_data",
            None,
            _DEBT_GNI,
        ),
    ],
    ids=["none-stated", "stated-rate-traced", "phrase-form-wins"],
)
def test_a_stated_form_joins_only_when_no_phrase_names_one(
    query, elect, base_words, stated_form, status, traced, member, monkeypatch
):
    result = _resolve_debt(
        query,
        _ReadingLLM(elect, base_words=base_words, stated_form=stated_form),
        monkeypatch,
        unstated=["gdp"],
    )
    assert result.status == status, result.no_data_reason
    (spec,) = result.specs if status == "definite" else result.flagged_match or ()
    assert _members(spec) == [member]
    assert spec.resolved.trace.stated_form == traced
    if status == "no_data" and base_words is None and stated_form is None:
        assert result.no_data_reason == "denominator_not_available"
        named = result.denominator.asked if result.denominator is not None else None
        assert named is not None and named.ref == _GDP
    elif status == "no_data":
        _assert_refuses_unread(result, ["GDP"], [member])


def test_an_alternate_dividing_by_another_base_is_not_offered(monkeypatch):
    """Ghana's debt to GDP ratio elects the share of GDP, which holds no data there; the
    nominated share of GNI holds data but divides by another base than the GDP the question
    names, so the alternate guard refuses it as the gate would, and the answer offers no
    alternate."""
    result = _resolve_debt(
        "debt to GDP ratio",
        _ReadingLLM(
            "External debt (% of GDP)",
            base_words="GDP",
            also=("External debt (% of GNI)",),
        ),
        monkeypatch,
        menu=[_DEBT_GDP, _DEBT_GNI, _MILITARY_GDP],
        without_data=frozenset({_DEBT_GDP}),
        obs={f"{_DEBT_GNI}|country/GHA": [_OBS]},
    )
    assert result.status == "no_data"
    assert result.alternate_match is None
    assert result.gate != "only_alternate_has_data"


def test_an_elected_share_answers_nothing_when_the_alternate_that_serves_holds_no_data(
    monkeypatch,
):
    """The elected share of GNI divides by another base than the GDP bind names and holds
    data; the nominated share of GDP serves the rate and holds none. With no reading that
    serves the quantity left, the refusal the gate deferred to the fan-out stands,
    flagging the share of GNI."""
    result = _resolve_debt(
        "debt to GDP ratio",
        _ReadingLLM(
            "External debt (% of GNI)",
            base_words="GDP",
            also=("External debt (% of GDP)",),
        ),
        monkeypatch,
        menu=[_DEBT_GNI, _DEBT_GDP, _MILITARY_GDP],
        without_data=frozenset({_DEBT_GDP}),
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    (flagged,) = result.flagged_match or ()
    assert _members(flagged) == [_DEBT_GNI]


def test_an_unverified_series_without_data_raises_no_unverified_warning(monkeypatch):
    """The warning describes the series an answer serves: a UN ratio elected without data
    serves nothing, so the no-data answer carries no `denominator_unverified`."""
    result = _resolve_debt(
        "debt to GDP ratio",
        _ReadingLLM("External debt to GDP ratio", base_words="GDP"),
        monkeypatch,
        without_data=frozenset({_DEBT_UN}),
    )
    assert result.status == "no_data"
    assert not [w for w in result.warnings if w.code == "denominator_unverified"]


@pytest.mark.parametrize(
    ("base_words", "stated_form", "reason"),
    [
        (None, None, "qualifier_not_bound"),
        ("Ghana", None, "qualifier_not_bound"),
        ("private creditors", None, "qualifier_not_bound"),
        ("private creditors", "rate", "qualifier_not_bound"),
        ("private", None, "qualifier_not_bound"),
        ("to private creditors", None, "qualifier_not_bound"),
        ("to private creditors", "rate", "qualifier_not_bound"),
        ("to", "rate", "qualifier_not_bound"),
        ("Ghana", "rate", "qualifier_not_bound"),
        (None, "rate", "denominator_not_available"),
        (None, "share", "denominator_not_available"),
        (None, "per_head_base", "denominator_not_available"),
    ],
    ids=[
        "no-form",
        "base-on-the-place",
        "base-on-the-creditor-type",
        "rate-on-the-creditor-type",
        "base-on-part-of-the-creditor-type",
        "base-on-the-creditor-type-and-its-cue",
        "rate-on-the-creditor-type-and-its-cue",
        "rate-on-a-form-word",
        "rate-on-the-place",
        "unquoted-rate",
        "unquoted-share",
        "stated-per-head-base",
    ],
)
def test_the_quantity_read_reads_no_word_a_place_owns(base_words, stated_form, reason, monkeypatch):
    """dq-ids-008 with Ghana left in the variable phrase: Ghana's door role carries its own
    span, so a base quoted on "Ghana" names nothing of the phrase, and its role's cue "to"
    stays. A read naming "none of these" on "Ghana" names no base, and bind elects the
    debt level. Nor does one on "private creditors", on "private" or on "to private
    creditors": each leaves nothing or a function word outside the span of the phrase that
    the label of a value an admitted shape's slot holds occupies, "private creditors (IDS
    creditor type)" read without its property. The live read states a
    rate beside that quote, the form of a division by the creditor type it took for a
    base; a rate or share drops beside a quote that names no base, as it does beside a
    quote of form words alone ("to") or of the place ("Ghana"). An unquoted rate or share
    stands and refuses the level before bind, which names it as nearest: a share of people
    quotes no base by design, as dq-ext-005's read of "HIV prevalence among young women" (a
    share, no quote) does. A per-head form names its base in its own words, so a stated one
    stands too. The elected level states neither "service" nor "private creditors", so
    the binder rates them not stated and the part refuses `qualifier_not_bound` on each."""
    llm = _ReadingLLM(
        "External debt (current US$)" if reason == "qualifier_not_bound" else None,
        nearest="External debt (current US$)",
        base_words=base_words,
        stated_form=stated_form,
    )
    result, _graph, _llm = _resolve(
        "Ghana debt service to private creditors",
        nodes=_DEBT_NODES,
        svs=_CREDITOR_MENU,
        place=_GHANA,
        monkeypatch=monkeypatch,
        llm=llm,
        roles=[DoorRole(axis="destination", span="Ghana")],
        unstated=["service", "private", "creditors"],
    )
    assert (result.status, result.no_data_reason) == ("no_data", reason)
    if reason == "qualifier_not_bound":
        _assert_refuses_unread(result, ["service", "private creditors"], [_DEBT_LEVEL])
