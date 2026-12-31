"""`versions.version_facts`: the one body routes 8 and 10 serve, with the members rendered at
read from the version row, the version request's body (`datasets.version_request`), and the
citation links' refusals (`citation_links`)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.citations import cite_as
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    read_amounts,
    stored_amounts,
    version_prices,
)
from dfo_apis.stores.database.stored_facts import (
    SERVED_PERIODS,
    BuildFacts,
    CheckFacts,
    FindingFacts,
    FindingKind,
    StoredFactsError,
    VariableFacts,
    YearsReported,
    ZeroFacts,
    build_facts,
    stored_facts,
)
from dfo_apis.stores.database.v2_versions import AnsweredVersion, RecordedFile, VersionSource
from dfo_apis.v2.citation_links import CitedVersion, citation_router, landing_page, prefers_html
from dfo_apis.v2.datasets import version_request
from dfo_apis.v2.problems import ProblemError, include_routes, install_problem_handlers
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.versions import rebuild_request, version_facts, version_ref
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount
from tests.apis.v2.support import facts_of

_DATASET = "spec_" + "d" * 32
_CV = "cv_" + "c" * 32
_AT = datetime(2026, 12, 16, 12, tzinfo=UTC)
_SITE = "https://site.example"
_MANIFEST_TRACE = {
    "facets": [{"axis": "unit", "facet": "USD"}],
    "conversion": [{"from": "EUR", "to": "USD"}],
}


def _version(**changes: object) -> AnsweredVersion:
    fields: dict[str, object] = {
        "version_id": _CV,
        "dataset_id": _DATASET,
        "built_at": _AT,
        "read_at": _AT,
        "release": "rel_1",
        "release_read_at": _AT,
        "facts": facts_of(rows_sha256="0" * 64, series=[], series_total=0),
        "files": {"csv": RecordedFile(object_name="x/data.csv", bytes=3, sha256="a" * 64)},
        "manifest": {"trace": _MANIFEST_TRACE},
        "set_aside": False,
    }
    return AnsweredVersion(**{**fields, **changes})  # ty: ignore[invalid-argument-type]


def _body(version: AnsweredVersion) -> dict[str, object]:
    return version_facts(
        version,
        sources=[VersionSource(source="crs", revision="r9", known_by="release")],
        later={},
        data_built_at=None,
        site=_SITE,
    )


def test_each_warning_has_the_severity_of_the_contract():
    kept = [
        {"code": "deflator_projected", "severity": "info", "detail": "A projected rate."},
        {"code": "enrichment_unavailable", "severity": "warn", "detail": "Names not read."},
        {"code": "undeclared", "severity": "info", "detail": "A later code."},
    ]
    version = _version(facts=facts_of(warnings=kept))

    assert _body(version)["warnings"] == [
        kept[0] | {"severity": "warn"},
        kept[1] | {"severity": "info"},
        kept[2],
    ]
    assert kept[0]["severity"] == "info"


def test_the_body_renders_the_trace_from_the_row_with_the_stored_marker():
    body = _body(_version())

    assert body.keys().isdisjoint({"facts_format", "build"})
    assert body["trace"] == {
        "release": "rel_1",
        "sources": [{"source": "crs", "revision": "r9", "known_by": "release"}],
        "facets": _MANIFEST_TRACE["facets"],
        "conversions": _MANIFEST_TRACE["conversion"],
    }
    assert body["dataset"] == {"id": _DATASET, "href": f"/v2/datasets/{_DATASET}"}
    assert body["cite_as"] == f"{_SITE}/v/{_CV}" == cite_as(_CV, site=_SITE + "/")


_LOCAL, _DOLLARS = (
    SeriesAmount("local", "constant"),
    SeriesAmount("USD", "constant", base_year=2015),
)
_KNOWN = NativePrices(
    prices=frozenset({None, "constant"}),
    series=frozenset({"spec_a", ("SV_a", frozenset({"dataset/x"}))}),
    amounts=frozenset({None, _DOLLARS, _LOCAL}),
    in_dollars=frozenset({None, "SV_c"}),
    in_constant_dollars=frozenset({None}),
    places=frozenset({None, "country/KEN"}),
    unnamed=True,
    in_percent=True,
    unsaid=frozenset({"spec_b"}),
    rates=frozenset({(None, None), ("Person", "USD")}),
    by_variable=frozenset({("SV_a", _DOLLARS), ("SV_b", _DOLLARS), ("SV_d", _LOCAL)}),
    unsure_at=frozenset({"country/JAM"}),
    not_amounts=frozenset({"share"}),
    per=frozenset({(None, "person"), ("SV_a", "person"), ("ops_a", None)}),
    stated=("current", frozenset({("dcid:SV_a", None), ("dcid:SV_b", "constant")})),
)


def test_the_body_has_every_stored_member_but_what_the_build_keeps_for_itself():
    kept = BuildFacts(
        rules=1,
        declared="0123456789abcdef",
        check=CheckFacts(rules=1, tries=1, tried_under=2, tried_at=_AT),
        amounts=stored_amounts(_KNOWN),
        variables={
            "ops_a": VariableFacts(step="gap", kind="ratio"),
            "ops_b": VariableFacts(amount=SeriesAmount("local", "constant")),
        },
        years_reported={
            _CV: YearsReported(
                donors={"country/DEU": ((2016, 2017),)},
                codes={"CRSPurposeCode11220": ()},
                recipients={"country/KEN": (2010, 2020), "country/UGA": None},
            )
        },
        findings=(
            FindingFacts(kind=FindingKind.SERIES_FAULT, cause="series_counted_twice"),
            FindingFacts(kind=FindingKind.YEARS_LACKING, as_zero=ZeroFacts(step="mean")),
        ),
    )
    document = stored_facts(
        rows_sha256="0" * 64,
        coverage={},
        series=[],
        unit=None,
        files={},
        sentence="Aid",
        build=kept,
    )
    stored = json.loads(json.dumps(document))

    periods = {"period": "2022", "rule": "latest", "left_out": []}
    resolved = {"latest_years": [], SERVED_PERIODS: periods}
    body = _body(_version(facts=stored, resolved_periods=resolved))

    assert (body["sentence"], body.pop("resolved_periods")) == ("Aid", periods)
    assert stored.keys() - body.keys() == {"build", "facts_format"}
    assert build_facts(stored) == kept
    assert version_prices(_version(facts=stored, manifest=None, inputs={})).by_variable == {
        *_KNOWN.by_variable,
        ("ops_b", SeriesAmount("local", "constant")),
    }
    assert read_amounts(build_facts(stored).amounts, dataset_id=_DATASET) == _KNOWN


def test_a_derived_version_states_its_inputs_and_no_trace():
    inputs = {"aid": "cv_" + "a" * 32}

    body = _body(_version(manifest=None, inputs=inputs))

    assert body["inputs"] == inputs
    assert "trace" not in body


@pytest.mark.parametrize(
    "facts",
    [
        {"series": []},
        {"facts_format": 1, "series": []},
    ],
    ids=["unmarked", "other-format"],
)
def test_stored_facts_in_a_shape_no_writer_stores_fail_the_read(facts):
    with pytest.raises(StoredFactsError):
        _body(_version(facts=facts))
    with pytest.raises(StoredFactsError):
        build_facts(facts)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"expires_at": _AT}, {"retention": "temporary", "expires_at": "2026-12-16T12:00:00Z"}),
        ({"kept_at": _AT, "expires_at": _AT}, {"retention": "kept"}),
        (
            {"kept_at": _AT, "released_at": _AT, "expires_at": _AT},
            {"retention": "temporary", "expires_at": "2026-12-16T12:00:00Z"},
        ),
        ({"cited_at": _AT, "kept_at": _AT, "expires_at": _AT}, {"retention": "permanent"}),
    ],
    ids=["temporary", "kept", "released", "permanent"],
)
def test_expires_at_is_stated_exactly_when_the_version_is_temporary(changes, expected):
    version = _version(**changes)

    for body in (_body(version), version_ref(version, data_built_at=None, stale=None)):
        assert {k: body[k] for k in ("retention", "expires_at") if k in body} == expected
        assert not {"kept", "permanent"} & set(body)
    assert version_ref(version, data_built_at=None, stale=None)["id"] == _CV


def test_the_rebuild_request_names_the_version_in_its_body():
    assert rebuild_request(_DATASET, _CV) == {
        "method": "POST",
        "href": f"/v2/datasets/{_DATASET}/versions",
        "body": {"rebuild": _CV},
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({}, (None, False)),
        ({"rebuild": _CV}, (_CV, False)),
        ({"priority": "background"}, (None, True)),
    ],
)
def test_a_version_request_body_states_rebuild_and_priority(body, expected):
    assert version_request(body) == expected


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ([], ""),
        ({"format": "csv"}, "/format"),
        ({"rebuild": "cv_short"}, "/rebuild"),
        ({"priority": "foreground"}, "/priority"),
        ({"rebuild": None}, "/rebuild"),
        ({"priority": None}, "/priority"),
        ({"a/b~c": 1}, "/a~1b~0c"),
    ],
)
def test_any_other_version_request_body_is_refused_at_its_member(body, pointer):
    with pytest.raises(ProblemError) as raised:
        version_request(body)

    assert (raised.value.code, raised.value.pointer) == ("request_invalid", pointer)


@pytest.mark.parametrize(
    ("accept", "html"),
    [
        ("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8", True),
        ("application/json", False),
        ("*/*", False),
        (None, False),
        ("application/json, text/html;q=0.5", False),
        ("application/json, text/html", True),
    ],
)
def test_only_an_accept_preferring_html_gets_the_landing_page(accept, html):
    assert prefers_html(accept) is html


@pytest.mark.parametrize(
    ("path", "status", "code", "parameter"),
    [
        ("/v/cv_short", 404, "not_found", None),
        ("/v/cv_short/data", 404, "not_found", None),
        (f"/v/{_CV}/data?format=pdf", 400, "request_invalid", "format"),
    ],
    ids=["landing", "data", "format"],
)
def test_a_citation_link_refusal_is_a_problem_naming_its_parameter(path, status, code, parameter):
    app = FastAPI()
    install_problem_handlers(app)
    include_routes(app, citation_router(RuntimeCell(), site=_SITE))

    response = TestClient(app).get(path, headers={"Accept": "text/html"})

    assert (response.status_code, response.json()["code"]) == (status, code)
    assert response.json().get("parameter") == parameter
    assert "pointer" not in response.json()
    if status == 404:
        assert response.headers["vary"] == "Accept"


@pytest.mark.parametrize(
    ("kept_until", "expired", "says"),
    [
        (None, False, None),
        (datetime(2027, 1, 30, 9, tzinfo=UTC), False, "kept until"),
        (datetime(2027, 1, 30, 9, tzinfo=UTC), True, "expired on"),
    ],
)
def test_a_landing_page_says_what_its_figures_are_and_how_long_the_version_is_kept(
    kept_until, expired, says
):
    left_out = "The published total of this group also counts Africa, unallocated."
    facts = {
        "title": "ODA to Africa",
        "sentence": "ODA to Africa, 2022. Unit: Current US dollars per person.",
        "warnings": [
            {"code": "members_left_out", "severity": "warn", "detail": left_out},
            {"code": "origin_catalogue_stale", "severity": "warn", "detail": "An old catalogue."},
        ],
    }
    version = _version(facts=facts, expires_at=kept_until)

    page = landing_page(
        CitedVersion(version=version, data_built_at=None, expired=expired), site=_SITE
    )

    assert "<h1>ODA to Africa</h1>" in page
    assert facts["sentence"] in page and left_out in page and "An old catalogue." not in page
    for phrase in ("kept until", "expired on"):
        assert (f"{phrase} 2027-01-30T09:00:00Z" in page) == (phrase == says)
