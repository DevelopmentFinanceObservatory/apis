"""The dataset options a definite part offers and the requests they post
(`dataset_options.with_dataset_options`, called from `envelope.make_response`), and the
same offers on a `no_observations` refusal (`conjoin._options`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from origin_catalogue import DFO, Catalogue
from origin_catalogue.catalogue import DatasetRef
from search.engine import conjoin
from search.engine.envelope import make_diagnostics, make_query_echo, make_response
from search.engine.region.result import DatasetOffer, RegionResult
from search.models import (
    DatasetResubmitInput,
    DefinitePart,
    ParsedInput,
    ParsedPart,
    Part,
    Resolution,
    ResolveRequest,
)
from tests.conftest import base_response, minimal_spec
from tests.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row

_IATI = DatasetOffer(
    dataset="dataset/InternationalAidTransparencyInitiative",
    dataset_label="International Aid Transparency Initiative",
    measure_label="ODA disbursements",
    measure_differs=True,
    years=(2022,),
)
_CRS = DatasetOffer(
    dataset="dataset/CreditorReportingSystem",
    dataset_label="Creditor Reporting System",
    measure_label="ODA gross disbursements",
    measure_differs=True,
    years=(2022,),
)
_ODA_TO_KENYA = {
    "variable_text": "ODA",
    "entities": [{"text": "Kenya", "dcid": "country/KEN", "role_text": "to"}],
    "time_text": "2022",
}
_QUERY = "ODA to Kenya in 2022 and health aid to Kenya"
_EU = {"ref": "EuropeanUnion", "label": "European Union", "entity_type": "Organization"}
_RANK = {"verb": "rank", "phrase": "top 5", "over": "origin"}
_ASSUMED = {"kind": "open_role", "binding_ref": "origin:", "text": "every provider"}


def _definite(variable_text: str, *, restatement: dict | None, **extra: Any) -> dict:
    return {
        "status": "definite",
        "variable_text": variable_text,
        "spec": minimal_spec(f"s-{variable_text}"),
        "restatement": restatement,
        **extra,
    }


def _no_data(variable_text: str, *, restatement: dict | None) -> dict:
    return {
        "status": "no_data",
        "variable_text": variable_text,
        "no_data": {"reason": "no_observations", "message": "No data."},
        "restatement": restatement,
    }


def _parts(*payloads: dict) -> list[Part]:
    return Resolution.model_validate(base_response(parts=list(payloads))).parts


def _respond(parts: list[Part], offers: list[tuple[DatasetOffer, ...]]) -> Resolution:
    return make_response(
        make_query_echo(_QUERY, extract_skipped=False),
        make_diagnostics("test-build", [], {}, 0),
        parts,
        dataset_offers=offers,
    )


def _asked_within(restatement: dict, offer: DatasetOffer) -> dict:
    """The parsed entry the offering part posts, written out as the contract states it."""
    return {
        "entry_kind": "parsed",
        "part": ParsedPart.model_validate(
            {
                **restatement,
                "sources": [
                    {"text": offer.dataset_label, "ref": offer.dataset, "polarity": "include"}
                ],
            }
        ).model_dump(mode="json"),
    }


def test_a_single_part_posts_its_restatement_naming_each_offered_dataset():
    parts = _parts(_definite("ODA", restatement=_ODA_TO_KENYA))

    (part,) = _respond(parts, [(_IATI, _CRS)]).parts

    assert isinstance(part, DefinitePart)
    assert [
        option.model_dump(mode="json", exclude={"input"}) for option in part.dataset_options
    ] == [
        {
            "dataset": {"ref": _IATI.dataset, "label": _IATI.dataset_label},
            "measure_label": "ODA disbursements",
            "measure_differs": True,
            "years": [2022],
        },
        {
            "dataset": {"ref": _CRS.dataset, "label": _CRS.dataset_label},
            "measure_label": "ODA gross disbursements",
            "measure_differs": True,
            "years": [2022],
        },
    ]
    assert [option.input.model_dump(mode="json") for option in part.dataset_options] == [
        {
            "kind": "dataset_resubmit",
            "entries": [_asked_within(_ODA_TO_KENYA, offer)],
            "raw_query": _QUERY,
        }
        for offer in (_IATI, _CRS)
    ]


def test_every_other_part_posts_the_entry_that_keeps_its_answer():
    """The other parts' entries are those dfo-website's `buildDatasetEntries` posts: a
    definite part's identity with its groups, operations and assumptions, and a no_data
    part's placeholder with its operations, each with its `separate` flag."""
    health = {"variable_text": "health aid", "entities": [{"text": "Kenya"}]}
    spec = minimal_spec("s-health aid")
    spec["resolved"]["entity_groups"] = {"origin": _EU}
    parts = _parts(
        _definite("ODA", restatement=_ODA_TO_KENYA),
        {
            **_definite("health aid", restatement=None, operations=[_RANK]),
            "spec": spec,
            "assumptions": [_ASSUMED],
            "separate": True,
        },
        {**_no_data("debt", restatement=health), "operations": [_RANK]},
    )

    response = _respond(parts, [(_IATI,), (), ()])

    (option,) = response.parts[0].dataset_options
    assert option.input == DatasetResubmitInput.model_validate(
        {
            "entries": [
                _asked_within(_ODA_TO_KENYA, _IATI),
                {
                    "entry_kind": "identity",
                    "variable_text": "health aid",
                    "identity": minimal_spec()["definition"]["identity"],
                    "entity_groups": {"origin": _EU},
                    "separate": True,
                    "operations": [_RANK],
                    "assumptions": [_ASSUMED],
                },
                {
                    "entry_kind": "placeholder",
                    "variable_text": "debt",
                    "status": "no_data",
                    "reason": "no_observations",
                    "operations": [_RANK],
                },
            ],
            "raw_query": _QUERY,
        }
    )
    assert [part.model_dump(mode="json").get("dataset_options") for part in response.parts[1:]] == [
        None,
        None,
    ]


@pytest.mark.parametrize(
    "payloads",
    [
        pytest.param([_definite("ODA", restatement=None)], id="own-restatement-null"),
        pytest.param(
            [
                _definite("ODA", restatement=_ODA_TO_KENYA),
                _no_data("debt", restatement=None),
            ],
            id="sibling-neither-definite-nor-restated",
        ),
    ],
)
def test_a_part_offers_nothing_without_the_restatements_its_request_needs(payloads):
    parts = _parts(*payloads)

    response = _respond(parts, [(_IATI,), *[()] * (len(parts) - 1)])

    assert "dataset_options" not in response.model_dump(mode="json")["parts"][0]


def test_a_built_input_validates_as_a_resolve_request_and_round_trips():
    parts = _parts(
        _definite("ODA", restatement=_ODA_TO_KENYA),
        _definite("health aid", restatement=None),
    )
    response = _respond(parts, [(_IATI,), ()])

    dumped = response.model_dump(mode="json")
    assert Resolution.model_validate(dumped).model_dump(mode="json") == dumped
    posted = ResolveRequest.model_validate(
        {"input": dumped["parts"][0]["dataset_options"][0]["input"]}
    )
    assert isinstance(posted.input, DatasetResubmitInput)
    assert [entry.entry_kind for entry in posted.input.entries] == ["parsed", "identity"]


def test_a_no_observations_refusal_offers_each_dataset_as_an_option(
    bind_catalogue: Callable[[Catalogue], None],
):
    publisher = "provenance/IATIUKForeignCommonwealthAndDevelopmentOffice"
    dataset = DatasetRef(ref=_IATI.dataset, label="IATI data")
    bind_catalogue(
        FakeCatalogue(provenances={publisher: provenance_row(publisher, DFO, dataset=dataset)})
    )
    region = RegionResult(
        variable_text="ODA",
        status="no_data",
        specs=(),
        no_data_reason="no_observations",
        warnings=(),
        timing_by_step={},
        parsed_form=ParsedPart.model_validate(_ODA_TO_KENYA),
        dataset_offers=(_IATI,),
    )

    (option,) = conjoin._options(region, asked={})

    assert option.mentions == ["ODA"]
    assert option.label == "International Aid Transparency Initiative: ODA disbursements"
    assert option.data_query == ParsedInput.model_validate(
        {"parts": [_asked_within(_ODA_TO_KENYA, _IATI)["part"]]}
    )
