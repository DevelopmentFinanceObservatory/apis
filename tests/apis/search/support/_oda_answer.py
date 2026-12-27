"""An offline answer with source rows shared by Search tests."""

from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.response_cache import ResponseCache
from search.engine.events import ResponseEvent
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_events
from tests.apis.search.test_iati_dataset import DAC2A_NET_ODA, IATI_DISBURSEMENTS, DefaultSeatLLM
from tests.apis.search.test_minted_sources import IN_2024, TO_KENYA, minted_graph


def oda_to_kenya(cache: ResponseCache | None = None) -> ResolveResponse:
    """Resolve an answer whose source rows offer other datasets."""
    events = offline_events(
        make_request("ODA to Kenya"),
        graph=minted_graph("ODA", DAC2A_NET_ODA, IATI_DISBURSEMENTS),
        llm=DefaultSeatLLM("ODA", date=IN_2024, entities=(TO_KENYA,)),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        response_cache=cache,
    )
    (event,) = [event for event in events if isinstance(event, ResponseEvent)]
    return event.response
