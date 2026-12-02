"""The dataset options a definite part or a `no_observations` refusal offers and the
requests they post (`dataset_options.with_dataset_options`, called from
`envelope.make_response`)."""

from __future__ import annotations

from typing import Any

import pytest

from search.engine.envelope import make_diagnostics, make_query_echo, make_response
from search.engine.region.result import DatasetOffer
from search.models import (
    DatasetResubmitInput,
    DefinitePart,
    NoDataPart,
    ParsedPart,
    Part,
    Resolution,
    ResolveRequest,
)
from tests.conftest import base_response, minimal_spec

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


def _summary(part: Part) -> list[dict]:
    """Each option of `part` less its input: the dataset's ref and label, the measure, whether
    it differs and the years."""
    return [option.model_dump(mode="json", exclude={"input"}) for option in part.dataset_options]


def _offered(*offers: DatasetOffer) -> list[dict]:
    return [
        {
            "dataset": {"ref": offer.dataset, "label": offer.dataset_label},
            "measure_label": offer.measure_label,
            "measure_differs": offer.measure_differs,
            "years": list(offer.years),
        }
        for offer in offers
    ]


def test_a_single_part_posts_its_restatement_naming_each_offered_dataset():
    parts = _parts(_definite("ODA", restatement=_ODA_TO_KENYA))

    (part,) = _respond(parts, [(_IATI, _CRS)]).parts

    assert isinstance(part, DefinitePart)
    assert _summary(part) == _offered(_IATI, _CRS)
    assert [option.input.model_dump(mode="json") for option in part.dataset_options] == [
        {
            "kind": "dataset_resubmit",
            "entries": [_asked_within(_ODA_TO_KENYA, offer)],
            "raw_query": _QUERY,
        }
        for offer in (_IATI, _CRS)
    ]


_HEALTH = {"variable_text": "health aid", "entities": [{"text": "Kenya"}]}


def test_every_other_part_posts_the_entry_that_keeps_or_restates_its_answer():
    """A definite part of another spec posts its identity with its groups, operations and
    assumptions; a no_data part posts its restatement as a parsed entry, and a placeholder
    with its operations when it has none, each non-parsed entry with its `separate` flag."""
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
        {**_no_data("debt", restatement=_HEALTH), "operations": [_RANK]},
        {**_no_data("grants", restatement=None), "operations": [_RANK]},
    )

    response = _respond(parts, [(_IATI,), (), (), ()])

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
                {"entry_kind": "parsed", "part": _HEALTH},
                {
                    "entry_kind": "placeholder",
                    "variable_text": "grants",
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
        None,
    ]


def test_a_folded_part_posts_its_own_restatement():
    """A part folded into the offering part shares its spec_id, so its identity answers for
    the offering part's places too. It posts its own restatement instead."""
    parts = _parts(
        _definite("ODA", restatement=_ODA_TO_KENYA),
        {**_definite("health aid", restatement=_HEALTH), "spec": minimal_spec("s-ODA")},
    )

    response = _respond(parts, [(_IATI,), ()])

    (option,) = response.parts[0].dataset_options
    assert [entry.model_dump(mode="json") for entry in option.input.entries] == [
        _asked_within(_ODA_TO_KENYA, _IATI),
        {
            "entry_kind": "parsed",
            "part": ParsedPart.model_validate(_HEALTH).model_dump(mode="json"),
        },
    ]


@pytest.mark.parametrize(
    "payloads",
    [
        pytest.param([_definite("ODA", restatement=None)], id="own-restatement-null"),
        pytest.param(
            [
                _definite("ODA", restatement=_ODA_TO_KENYA),
                {**_definite("health aid", restatement=None), "spec": minimal_spec("s-ODA")},
            ],
            id="folded-sibling-restatement-null",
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


def test_a_no_observations_part_carries_its_options_with_the_complete_input():
    """A no_observations refusal carries `dataset_options` as an answer does, each with the
    complete request, and a sibling answer posts its identity. Its no_data.options stay
    empty."""
    parts = _parts(
        _no_data("ODA", restatement=_ODA_TO_KENYA),
        _definite("health aid", restatement=None),
    )

    response = _respond(parts, [(_IATI,), ()])

    part = response.parts[0]
    assert isinstance(part, NoDataPart)
    assert part.no_data.options == []
    assert _summary(part) == _offered(_IATI)
    (option,) = part.dataset_options
    assert option.input == DatasetResubmitInput.model_validate(
        {
            "entries": [
                _asked_within(_ODA_TO_KENYA, _IATI),
                {
                    "entry_kind": "identity",
                    "variable_text": "health aid",
                    "identity": minimal_spec()["definition"]["identity"],
                    "assumptions": [],
                },
            ],
            "raw_query": _QUERY,
        }
    )
