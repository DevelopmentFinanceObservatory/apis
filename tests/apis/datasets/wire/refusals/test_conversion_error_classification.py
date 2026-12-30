"""`RateTableInvalidError` states `capability_unavailable`, which Search serves, and a build
answers it with `request_invalid`."""

from __future__ import annotations

from dfo_apis.datasets.wire.refusals.conversion import classify_conversion_exception
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_data_tools.materialise.rates.rate_tables import RateTableInvalidError


def test_rate_table_invalid_error_classifies_as_an_invalid_request():
    exc = RateTableInvalidError("exchange-rate table for 'country/FRA' carries no USD anchor row")

    spec = classify_conversion_exception(exc)

    assert spec is not None
    assert (spec.status, spec.code) == (400, "request_invalid")
    assert spec.retryable == exc.retryable
    assert spec.detail == exc.detail


def test_rate_table_invalid_error_declares_capability_unavailable_501():
    # Pins the exception's own declaration, independent of the classifier,
    # so the two tests together catch either side silently drifting.
    exc = RateTableInvalidError("exemplar")

    assert exc.status == 501
    assert exc.code == "capability_unavailable"
    assert exc.retryable is False


def test_rate_table_invalid_error_reaches_the_wire_through_classify_mint_exception():
    # This route confirms that mint classification delegates to the conversion classifier.
    exc = RateTableInvalidError("provenance carries no lastDataRefreshDate")

    spec = classify_mint_exception(exc)

    assert spec is not None
    assert (spec.status, spec.code) == (400, "request_invalid")
    assert spec.retryable == exc.retryable
