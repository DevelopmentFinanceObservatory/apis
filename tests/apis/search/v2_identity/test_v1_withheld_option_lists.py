"""Legacy option listing with version-2 withdrawal identities."""

from dfo_spec_kit.identity import mint_spec_id

from dfo_apis.search.families.dataset_content import stored_names
from dfo_apis.stores.specs import runtime
from tests.apis.search.test_v1_withheld_option_lists import api
from tests.apis.search.test_withheld_option_lists import _KENYA, _UGANDA, Doors, _place
from tests.apis.search.v2_identity.test_withheld_option_lists import (
    doors as v2_doors,
)
from tests.apis.search.v2_identity.test_withheld_option_lists import (
    pytestmark as pytestmark,
)

doors = v2_doors


def test_api_places_are_withdrawn_under_the_version_2_ids_too(doors: Doors) -> None:
    """`/api` lists the places beside Kenya, and Uganda's figures go with the dataset a pick of it
    reads."""
    before = api(doors)
    for place, left in ((_UGANDA, before.figures | {_UGANDA: {}}), (_KENYA, None)):
        _, identity = _place(place)
        document = identity.model_dump(mode="json", exclude_none=True)
        for totals in ("kept", "left_out"):
            query = runtime.import_search_query(document, sources=[])
            if "party_totals" in query:
                query["party_totals"] = totals
            canonical = runtime.registry_bytes(query)
            doors.reader.ids = frozenset({mint_spec_id(canonical), *stored_names(canonical, "2")})
            figures = api(doors).figures
            assert figures == left if left else not any(figures.values())
