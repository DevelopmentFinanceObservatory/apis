"""A same-shape merge of DAC2a parts that settle on the bilateral composite mints the
composite over the merged identity (`spec_build.build_spec(composite=)`), so it reads no
population a second time and answers as a resubmit of its merged definition does.

The fixture is France's DAC2a 206 gross and net disbursements to Ethiopia, the European
Commission and `DACAllRecipients`, and its imputed 106 to Ethiopia, every destination open:
the bilateral composite reads the country alone."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.spec import ResolvedSpec
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.v2.answer import projection
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from search.engine.region import composite_answer
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._harness import (
    ObsFacetFixture,
    build_materialise_double,
    offline_resolve,
)
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_dac2a_destination_populations import (
    AGENCY,
    BILATERAL,
    DAC2A,
    DAC2A_ATTRIBUTED,
    DAC2A_MEMBER,
    ETH,
    FRA,
    HELD,
    KEN,
    NAMES,
    VARIABLE,
    YEARS,
    answer,
    base_identity,
    counted,
    fake_sdmx,
    patched_coverage,
    ref,
    table_reads,
)
from tests.apis.search.test_whole_total_bind_e2e import ALL_RECIPIENTS, whole_total_graph
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DAC2A_NET = DAC2A_MEMBER.replace("_Gross_", "_Net_")
_NET_HELD = {
    **HELD,
    (_DAC2A_NET, FRA, ETH): 90,
    (_DAC2A_NET, FRA, AGENCY): 190,
    (_DAC2A_NET, FRA, ALL_RECIPIENTS): 450,
}


def _netting(identity: BaseIdentity, basis: str) -> BaseIdentity:
    """`identity` with its netting basis bound to `basis`."""
    slots = [
        slot.model_dump(mode="json")
        if slot.property != "nettingBasis"
        else {"property": "nettingBasis", "binding": ref(basis)}
        for slot in identity.slots
    ]
    return BaseIdentity.model_validate(
        {**identity.model_dump(mode="json", exclude_none=True), "slots": slots}
    )


def _graph_holding_net() -> FakeGraph:
    """The whole-total fixture graph finding DAC2a's gross and net members and the imputed
    one, holding the agency and the total spanning both sides, which a part's reads post."""
    graph = whole_total_graph(
        variable=VARIABLE, members=(DAC2A_MEMBER, DAC2A_ATTRIBUTED, _DAC2A_NET)
    )
    for dcid in (AGENCY, ALL_RECIPIENTS):
        graph._nodes.setdefault(dcid, {"label": dcid, "type": "Organization"})
    return graph


def _request(*identities: BaseIdentity, observations: bool = False) -> ResolveRequest:
    return ResolveRequest(
        input=DatasetResubmitInput(
            entries=[
                ResubmitIdentityEntry(variable_text=VARIABLE, identity=identity)
                for identity in identities
            ]
        ),
        response_options=ResolveOptions(include_observations=observations),
    )


def _resubmit(*identities: BaseIdentity) -> Any:
    return offline_resolve(
        _request(*identities),
        graph=_graph_holding_net(),
        llm=ScriptedLLM(VARIABLE),
        sdmx=fake_sdmx(_NET_HELD),
    )


def test_a_merged_bilateral_composite_answers_as_a_resubmit_of_its_definition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gross and a net part the merge folds answer the bilateral composite over both
    bases, minted over the merged identity from its members' facets, with no read of the
    population beyond each member's own: its scope, entities, headline, coverage and
    warnings are a resubmit's of its merged definition."""
    patched_coverage(monkeypatch, _NET_HELD)
    bilateral = base_identity(BILATERAL)
    reads = table_reads(monkeypatch)
    gross, net = _parts(_resubmit(_netting(bilateral, "Gross"), _netting(bilateral, "Net")))

    assert counted(reads) == [("resubmit", True), ("resubmit", True)]

    assert gross.spec == net.spec
    (again,) = _parts(_resubmit(gross.spec.definition.identity))
    assert again.spec.spec_id == gross.spec.spec_id
    assert answer(gross.spec, gross) == answer(again.spec, again)
    scope = gross.spec.resolved.scope
    assert scope is not None and [member.ref for member in scope.members] == [ETH]


@pytest.mark.parametrize("net_unit", ["USD", "EUR"], ids=["one-unit", "unit-per-series"])
def test_a_merged_composite_reads_a_preview_its_members_left_out_only_where_it_needs_one(
    monkeypatch: pytest.MonkeyPatch, net_unit: str
) -> None:
    """A gross and a net part, each of two recipients in one unit, read no preview. Their merge
    reads one, over both bases, only where their units differ: the `unit_per_series` warning
    takes the variables from it, and names those an answer showing every preview names."""
    units = {DAC2A_MEMBER: "USD", _DAC2A_NET: net_unit}
    held = {(sv, FRA, recipient): 100 for sv in units for recipient in (ETH, KEN)}
    patch_coverage(
        monkeypatch,
        [(sv, sv, donor, recipient, list(YEARS)) for sv, donor, recipient in held],
        role_names=dict.fromkeys((*units, DAC2A_ATTRIBUTED), NAMES),
        facet_metadata={
            sv: FacetMetadata(provenance_id=DAC2A, unit=unit) for sv, unit in units.items()
        },
    )
    graph, sdmx, _ = build_materialise_double(
        {
            (sv, (("financingProvider", donor), ("financingRecipient", recipient))): [
                ObsFacetFixture(
                    facet_id=sv,
                    points=tuple((str(year), float(value)) for year in YEARS),
                    provenance_id=DAC2A,
                    unit=units[sv],
                )
            ]
            for (sv, donor, recipient), value in held.items()
        }
    )
    real = composite_answer.resolve_spec_resubmit
    previewed: list[int] = []

    def resolve(**given: Any) -> Any:
        if given["options"].include_observations:
            slots = {slot.property: slot.binding for slot in given["inp"].identity.slots}
            previewed.append(len(getattr(slots["nettingBasis"], "refs", ("one",))))
        return real(**given)

    monkeypatch.setattr(composite_answer, "resolve_spec_resubmit", resolve)
    bilateral = base_identity(BILATERAL)

    def merged(profile: AnswerProfile) -> tuple[ResolvedSpec, list[dict[str, Any]]]:
        """The merged part and its `unit_per_series` warnings, answered under `profile`."""
        previewed.clear()
        request = _request(
            _netting(bilateral, "Gross"), _netting(bilateral, "Net"), observations=True
        )
        with answering(profile):
            part, _ = _parts(
                offline_resolve(
                    request,
                    graph=_graph_holding_net(),
                    llm=ScriptedLLM(VARIABLE),
                    sdmx=fake_sdmx(held),
                    materialise_graph=graph,
                    materialise_sdmx=sdmx,
                )
            )
        resolved = part.spec.resolved
        stated = projection._member_warnings(resolved.model_dump(mode="json"))
        return resolved, [w for w in stated if w["code"] == "unit_per_series"]

    differ = net_unit != "USD"
    resolved, warnings = merged(AnswerProfile(unshown_left_out=True))
    assert resolved.download is not None and resolved.download.series == 4
    assert previewed == ([2] if differ else [])
    assert (resolved.observations is not None) is differ
    assert bool(warnings) is differ

    _, shown = merged(AnswerProfile())
    assert previewed == [1, 1, 2]
    assert warnings == shown


def _parts(response: Any) -> list[DefinitePart]:
    assert isinstance(response, Resolution), response
    parts = [part for part in response.parts if isinstance(part, DefinitePart)]
    assert len(parts) == len(response.parts)
    return parts
