"""A definite part's `asked`: whether its request named each measure value its identity
holds or the measure election chose it, and what it asked of its years, and the `origin` a
dataset_resubmit identity entry carries back onto its part (`engine.asked.part_asked`).

"ODA to Kenya" answers from DAC2a's net ODA, which publishes net disbursements alone, so
its netting basis is the election's; "net ODA to Kenya" answers from the same series and
names it. DAC2a's ODA is a provider composite, so a latest answer's identity holds the one
year the composite elects (`scope.provider.elect_latest_window`) and `asked.window` is the
record that it asked for the latest year. The fixture index and coverage are
`test_iati_dataset`'s: DAC2a holds the UK's net ODA to Kenya through 2025.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    PartOrigin,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.doors.response import (
    DefinitePart,
)
from dfo_apis.search.models.parts.asked import (
    AskedMeasure,
)
from dfo_apis.search.reading.model_reads.extract import ExtractedDate
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.resolve.answer.asked import named_measure_values
from dfo_apis.search.scope.state import ScopeState
from tests.apis.search.scope._axes import carried
from tests.apis.search.service.test_iati_dataset import (
    DAC2A_NET_ODA,
    IATI_DISBURSEMENTS,
    DefaultSeatLLM,
    _coverage,  # noqa: F401  # autouse fixture
    _extender_release,  # noqa: F401  # autouse fixture
    iati_graph,
    listing,  # noqa: F401  # fixture
    resolve,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_extender_release",
    "listing",
)

_TO_KENYA = ExtractedEntity(text="Kenya", span="Kenya", role="recipient", cue="to")
_IN_2024 = ExtractedDate(kind="point", start="2024")
_LATEST = ExtractedDate(kind="latest")


def _answer(variable: str, date: ExtractedDate) -> DefinitePart:
    """The one part answering "`variable` to Kenya" over `date`."""
    llm = DefaultSeatLLM(variable, date=date, entities=(_TO_KENYA,))
    response = resolve(
        f"{variable} to Kenya", llm, iati_graph(variable, DAC2A_NET_ODA, IATI_DISBURSEMENTS)
    )
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


def _netting(part: DefinitePart) -> AskedMeasure:
    assert part.asked is not None
    (item,) = (item for item in part.asked.measure if item.axis == "nettingBasis")
    return item


@pytest.mark.parametrize(
    ("variable", "kind"),
    [("ODA", "elected"), ("net ODA", "named")],
    ids=["oda", "net-oda"],
)
@pytest.mark.parametrize(
    ("date", "window", "years"),
    [(_IN_2024, "named", (2024, 2024)), (_LATEST, "latest", (2025, 2025))],
    ids=["in-2024", "latest"],
)
def test_a_part_records_whether_its_measure_and_window_were_named(
    variable: str, kind: str, date: ExtractedDate, window: str, years: tuple[int, int]
):
    """Both questions answer DAC2a's net ODA with one identity. "net" names the netting
    basis; with no word for it the election chose it. A latest answer's identity holds the
    year the composite elects, as a named year's does, and only `asked.window` tells them
    apart."""
    part = _answer(variable, date)

    assert part.spec.spec_id == _answer("ODA", date).spec.spec_id
    assert (_netting(part).value, _netting(part).kind) == ("Net", kind)
    assert part.asked is not None
    assert part.asked.window == window
    held = part.spec.definition.identity.requested_window
    assert held.kind == "range"
    assert (held.start_year, held.end_year) == years
    assert part.origin is None


def _origin(part: DefinitePart) -> PartOrigin:
    """The origin the API writes for a part that is its own."""
    assert part.asked is not None
    return PartOrigin(
        identity=part.spec.definition.identity,
        entity_groups=part.spec.resolved.entity_groups,
        assumptions=part.assumptions,
        asked=part.asked,
    )


def _switched(entry: ResubmitIdentityEntry) -> DefinitePart:
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=[entry]), response_options=ResolveOptions()
        ),
        graph=iati_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM("ODA", date=_LATEST, entities=(_TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part


@pytest.mark.parametrize("with_origin", [True, False], ids=["origin", "no-origin"])
def test_an_identity_entry_echoes_its_origin_and_reads_asked_from_it(with_origin: bool):
    """The latest "ODA to Kenya" posted back as an identity entry. With the origin the API
    wrote, the part carries that origin, the netting basis stays elected and the window
    stays latest, though the posted identity holds 2025 alone. With none, the part is its
    own origin and every posted value and its one-year window read as named."""
    first = _answer("ODA", _LATEST)
    origin = _origin(first)

    part = _switched(
        ResubmitIdentityEntry(
            variable_text="ODA",
            identity=first.spec.definition.identity,
            entity_groups=first.spec.resolved.entity_groups,
            origin=origin if with_origin else None,
        )
    )

    assert part.spec.spec_id == first.spec.spec_id
    assert part.asked is not None
    if with_origin:
        assert part.origin == origin
        assert part.asked == first.asked
    else:
        assert part.origin is None
        assert {item.kind for item in part.asked.measure} == {"named"}
        assert part.asked.window == "named"


def test_an_origin_survives_the_wire():
    """A part's origin and asked are on its JSON, and an entry posting the origin back
    validates to the same origin."""
    first = _answer("ODA", _LATEST)
    origin = _origin(first)
    part = _switched(
        ResubmitIdentityEntry(
            variable_text="ODA",
            identity=first.spec.definition.identity,
            entity_groups=first.spec.resolved.entity_groups,
            origin=origin,
        )
    )

    wire = part.model_dump(mode="json")
    assert wire["asked"]["window"] == "latest"
    assert PartOrigin.model_validate(wire["origin"]) == origin
    assert "origin" not in first.model_dump(mode="json")


def test_a_carried_basis_names_every_value_it_binds():
    """A basis the conversation settled earlier names its values though no word of this
    question does: grant equivalents name the measured property and the disbursed flow."""
    scope = ScopeState(entries=(carried("measure_basis:grant_equivalent"),))

    assert named_measure_values((), scope) == {
        ("populationType", "FinancialFlow"),
        ("measuredProperty", "grantEquivalent"),
        ("financialFlowType", "Disbursement"),
    }
