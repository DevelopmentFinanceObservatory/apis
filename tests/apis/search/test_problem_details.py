"""Check RFC 9457 problem details, refusal codes, and trace-ID consistency."""

from __future__ import annotations

import json

import pytest

from dfo_apis.search.runtime.config import settings

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _identity(
    shape: dict,
    *,
    slots: list[dict] | None = None,
    entities: dict[str, list[str]] | None = None,
    facets: dict | None = None,
) -> dict:
    identity = {
        "shape": shape,
        "slots": slots or [],
        "entities": entities or {},
        "requested_window": {"kind": "all"},
    }
    if facets is not None:
        identity["facets"] = facets
    return identity


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into [(event_type, data_dict), ...], skipping `: ping` comments."""
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


def _assert_problem_shape(resp, *, status: int, code: str, retryable: bool) -> dict:
    assert resp.status_code == status
    assert resp.headers["content-type"].startswith("application/problem+json")
    # 501 is heuristically cacheable, so refusals use `no-store`.
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    assert body["type"] == f"/codes/{code}"
    assert body["status"] == status
    assert body["code"] == code
    assert body["retryable"] is retryable
    assert body["capability_version"] == settings().capability_version
    assert isinstance(body["trace_id"], str) and body["trace_id"]
    assert body.get("title")
    assert body.get("detail")
    return body


class TestIdentityFacetBindingUnion:
    """IdentityFacetBinding's callable discriminator (models._facet_binding_tag)
    resolves each of its three arms to the intended class -- pure model-level
    coverage, no HTTP involved. See test_malformed_identity_unbound_facet_binding_pointer_is_exact
    (above) for the malformed-input side of this same union.
    """

    def test_ref_form_resolves_to_identity_binding_value(self):
        from pydantic import TypeAdapter

        from dfo_apis.search.models.terms.identity import IdentityBindingValue, IdentityFacetBinding

        binding = TypeAdapter(IdentityFacetBinding).validate_python({"state": "value", "ref": "x"})
        assert isinstance(binding, IdentityBindingValue)
        assert binding.ref == "x"

    def test_set_form_resolves_to_identity_binding_set(self):
        from pydantic import TypeAdapter

        from dfo_apis.search.models.terms.identity import IdentityBindingSet, IdentityFacetBinding

        binding = TypeAdapter(IdentityFacetBinding).validate_python(
            {"state": "set", "refs": ["a", "b"]}
        )
        assert isinstance(binding, IdentityBindingSet)
        assert binding.refs == ["a", "b"]

    def test_request_form_resolves_to_identity_facet_value_request(self):
        from pydantic import TypeAdapter

        from dfo_apis.search.models.terms.identity import (
            IdentityFacetBinding,
            IdentityFacetValueRequest,
        )

        binding = TypeAdapter(IdentityFacetBinding).validate_python(
            {"state": "value", "request": {"currency": "USD", "prices": "current"}}
        )
        assert isinstance(binding, IdentityFacetValueRequest)
        assert binding.request.currency == "USD"

    def test_national_currency_form_resolves_to_identity_facet_value_national_currency(self):
        from pydantic import TypeAdapter

        from dfo_apis.search.models.terms.identity import (
            IdentityFacetBinding,
            IdentityFacetValueNationalCurrency,
        )

        binding = TypeAdapter(IdentityFacetBinding).validate_python(
            {"state": "value", "national_currency": {"role": "destination"}}
        )
        assert isinstance(binding, IdentityFacetValueNationalCurrency)
        assert binding.national_currency.role == "destination"

    @pytest.mark.parametrize("axis", ["provenance", "measurementMethod"])
    def test_national_currency_form_off_the_unit_axis_is_refused(self, axis):
        from pydantic import ValidationError

        from dfo_apis.search.models.terms.identity import BaseIdentity

        with pytest.raises(ValidationError, match="national-currency form is only valid"):
            BaseIdentity.model_validate(
                {
                    "shape": {"kind": "statvar_schema", "population_type": "some_shape"},
                    "slots": [],
                    "entities": {},
                    "requested_window": {"kind": "all"},
                    "facets": {axis: {"state": "value", "national_currency": {"role": "origin"}}},
                }
            )

    @pytest.mark.parametrize(
        "members",
        [
            pytest.param(
                {"ref": "x", "request": {"currency": "USD", "prices": "current"}},
                id="ref-and-request",
            ),
            pytest.param(
                {"ref": "x", "national_currency": {"role": "observationAbout"}},
                id="ref-and-national-currency",
            ),
            pytest.param(
                {
                    "request": {"currency": "USD", "prices": "current"},
                    "national_currency": {"role": "observationAbout"},
                },
                id="request-and-national-currency",
            ),
        ],
    )
    def test_two_value_members_present_reports_union_tag_not_found(self, members):
        """Two of `ref`, `request` and `national_currency` present report the same
        tag-not-found shape a completely unrecognised binding gets."""
        from pydantic import TypeAdapter, ValidationError

        from dfo_apis.search.models.terms.identity import IdentityFacetBinding

        with pytest.raises(ValidationError) as exc_info:
            TypeAdapter(IdentityFacetBinding).validate_python({"state": "value", **members})
        errors = exc_info.value.errors()
        assert len(errors) == 1
        assert errors[0]["type"] == "union_tag_not_found"


class TestIdentityUnitRequestBaseYearStrictness:
    """`IdentityUnitRequest.base_year` is `StrictInt`, matching
    `dfo_spec_kit.identity.core._require_integral_number`'s own exclusion
    of `bool` and numeric strings -- pure model-level coverage, then the
    wire-level door proving the resulting ValidationError reaches the same
    problem-details shape every other malformed identity gets."""

    def test_bool_base_year_is_rejected(self):
        from pydantic import ValidationError

        from dfo_apis.search.models.terms.identity import IdentityUnitRequest

        with pytest.raises(ValidationError):
            IdentityUnitRequest(currency="USD", prices="constant", base_year=True)

    def test_numeric_string_base_year_is_rejected(self):
        from pydantic import ValidationError

        from dfo_apis.search.models.terms.identity import IdentityUnitRequest

        with pytest.raises(ValidationError):
            IdentityUnitRequest(currency="USD", prices="constant", base_year="2023")

    def test_int_base_year_is_accepted_unchanged(self):
        from dfo_apis.search.models.terms.identity import IdentityUnitRequest

        request = IdentityUnitRequest(currency="USD", prices="constant", base_year=2023)
        assert request.base_year == 2023


class TestProblemDetailsTruncated:
    """ProblemDetails.truncated: present iff alternatives is present -- the
    contract a future caller populating alternatives will rely on (no
    caller does yet)."""

    def test_alternatives_and_truncated_round_trip(self):
        from dfo_data_tools.platform.wire.problem import Alternative, ProblemDetails

        problem = ProblemDetails(
            type="/codes/request_invalid",
            title="Bad Request",
            status=400,
            detail="Bad request",
            code="request_invalid",
            alternatives=[Alternative(ref="a", label="A"), Alternative(ref="b", label="B")],
            truncated=True,
            trace_id="a" * 32,
            capability_version=settings().capability_version,
            retryable=False,
        )
        body = problem.to_json()
        assert body["alternatives"] == [{"ref": "a", "label": "A"}, {"ref": "b", "label": "B"}]
        assert body["truncated"] is True

    def test_truncated_omitted_when_no_alternatives(self):
        from dfo_data_tools.platform.wire.problem import ProblemDetails

        problem = ProblemDetails(
            type="/codes/request_invalid",
            title="Bad Request",
            status=400,
            detail="Bad request",
            code="request_invalid",
            trace_id="a" * 32,
            capability_version=settings().capability_version,
            retryable=False,
        )
        body = problem.to_json()
        assert "alternatives" not in body
        assert "truncated" not in body
