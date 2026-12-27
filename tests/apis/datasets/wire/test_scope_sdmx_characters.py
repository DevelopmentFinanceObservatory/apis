"""The scope and SDMX validators reject the same reserved filter characters."""

from __future__ import annotations

import httpx
import pydantic
import pytest

from dfo_apis.datasets.models.options import Scope
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxQueryError
from tests.apis.datasets._single_statvar_doubles import (
    _BASE_URL,
)
from tests.apis.datasets._statvar_feed import (
    _CSV_HEADER as _CSV_HEADER,
)
from tests.apis.datasets._statvar_feed import (
    _FACET as _FACET,
)
from tests.apis.datasets._statvar_feed import (
    _STAT_VAR as _STAT_VAR,
)
from tests.apis.datasets._statvar_feed import (
    _STAT_VAR_REF as _STAT_VAR_REF,
)
from tests.apis.datasets._statvar_feed import (
    _csv_row as _csv_row,
)


@pytest.mark.parametrize("char", ["+", ","])
def test_the_wire_boundary_and_the_sdmx_client_refuse_the_same_reserved_characters(char):
    """Both the wire model and `SdmxClient.data()` reject `+` and `,` filter values.
    The test names these characters directly to compare the independent validators.
    """
    value = f"country/KEN{char}extra"

    with pytest.raises(SdmxQueryError):
        SdmxClient(
            base_url=_BASE_URL, transport=httpx.MockTransport(lambda r: httpx.Response(200))
        ).data(variables=["Count_Person"], entities={"recipient": [value]})

    with pytest.raises(pydantic.ValidationError):
        Scope.model_validate({"entities": {"recipient": [value]}})
