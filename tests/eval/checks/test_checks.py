"""Each group A check passes, fails and stands aside (n/a) on recorded and minimal responses.

The table rows read `check, expect, response, verdict`. Recorded responses come from the
sentence panel; a hand-built response covers what the panel lacks (operations, unit
requests, declined and catalogue answers, unsupported parts, full no-data bodies).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import pytest

from scripts.sentence_golden import spec_dicts
from search.eval.cases import CheckName
from search.eval.checks import CHECKS, PART_CHECKS, ScoreContext, Verdict, WireSchema
from search.eval.gate import Observation, Outcome, judge
from tests.eval.checks.conftest import (
    IDS,
    make_case,
    no_members_door,
    panel,
    panel_members,
    refusing_members_door,
    response_schema,
    schema_listing_members,
    serve,
)

PASS, FAIL, NA, U = Verdict.PASS, Verdict.FAIL, Verdict.NA, Verdict.UNVERIFIABLE
UNREACHED = Verdict.UNREACHED

CRS_032_ENTITIES = [
    {"dcid": "country/DEU", "role": "origin"},
    {"dcid": "country/BRA", "role": "destination"},
]
CRS_032_TOTAL = {
    "group_id": "groups/X",
    "role": "destination",
    "expands": True,
    "or_total": "country/BRA",
}
OECD_CRS = "provenance/OECDCreditorReportingSystem"
CRS_032_FIRST_STAT_VAR = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance421"
    "_CRSPurposeCode23230_Nominal"
)


def answer(kind: str, **fields: Any) -> dict[str, Any]:
    return {"kind": kind, "scope": {}, "diagnostics": {"warnings": []}, **fields}


def with_spec_identity(row_id: str, **identity: Any) -> dict[str, Any]:
    """A recorded definite response with its first spec's identity fields replaced."""
    response = panel(row_id)
    response["parts"][0]["spec"]["definition"]["identity"].update(identity)
    return response


def with_group_total(
    row_id: str, role: str, total: str, bound: list[str], **group: Any
) -> dict[str, Any]:
    """A recorded response whose group on ``role`` is read as ``total``, with ``bound`` there
    and the group's fields replaced by ``group``."""
    response = panel(row_id)
    for part in response["parts"]:
        for spec in spec_dicts(part):
            spec["definition"]["identity"]["entities"][role] = bound
            spec["resolved"]["entity_groups"][role].update(group, total=total)
    return response


def with_operations(row_id: str, operations: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["operations"] = operations
    return response


def with_listing(
    row_id: str,
    *,
    open_roles: Sequence[str] = (),
    groups: Sequence[str] = (),
    whole: Sequence[str] = (),
    bound_slots: bool = False,
    operations: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """A recorded definite response that echoes `operations` and whose spec opens
    `open_roles` (dropping their entities), reads a group's members on each role of
    `groups` and a group whole on each role of `whole`, and, with `bound_slots`, binds
    every slot."""
    response = panel(row_id)
    part = response["parts"][0]
    part["operations"] = list(operations)
    identity = part["spec"]["definition"]["identity"]
    if open_roles:
        identity["open_roles"] = sorted(open_roles)
        for role in open_roles:
            identity["entities"].pop(role, None)
    if groups or whole:
        group = {"label": "Africa", "ref": "africa"}
        whole_group = {"total": "DACOfficialDonors", "whole_of": ["official"]}
        part["spec"]["resolved"]["entity_groups"] = {
            **dict.fromkeys(groups, group),
            **dict.fromkeys(whole, whole_group),
        }
    if bound_slots:
        for slot in identity["slots"]:
            slot["binding"] = {"state": "value", "ref": "X"}
    return response


def with_route(
    row_id: str,
    mode: str,
    *,
    open_slots: Sequence[str] | None = None,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A recorded response routed to Studio at `mode`, which, with `open_slots`, binds every
    slot but those, and, with `window`, reads that requested window."""
    response = panel(row_id)
    response["route"] = {"target": "studio", "mode": mode, "probability": 0.9}
    identity = response["parts"][0]["spec"]["definition"]["identity"]
    if open_slots is not None:
        for slot in identity["slots"]:
            if slot["property"] not in open_slots:
                slot["binding"] = {"state": "value", "ref": "X"}
    if window is not None:
        identity["requested_window"] = window
    return response


_EVERY_PROVIDER = {"kind": "open_role", "binding_ref": "origin:", "text": "every provider"}


def with_assumptions(row_id: str, assumptions: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["assumptions"] = assumptions
    return response


_CRS = "provenance/OECDCreditorReportingSystem"
_WORLD_BANK_WARNING = {
    "code": "query_qualifier_dropped",
    "severity": "degraded",
    "message": "m",
    "spec_id": "s",
    "params": {
        "exclusion": "excluding the World Bank",
        "organisations": ["World Bank"],
        "roles": ["provider"],
        "evidence": ["counted"],
    },
}


def with_exclusions(
    row_id: str,
    *,
    datasets: Sequence[str] = (),
    mentions: Sequence[dict[str, Any]] = (),
    warnings: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """A recorded response whose first part leaves out `datasets` and the excluding
    `mentions` of its restatement, and carries `warnings`."""
    response = panel(row_id)
    part = response["parts"][0]
    part["asked"] = {**(part.get("asked") or {}), "excluded_datasets": list(datasets)}
    part["restatement"] = {**(part.get("restatement") or {}), "sources": list(mentions)}
    part["warnings"] = [*part.get("warnings", []), *warnings]
    return response


def with_departures(row_id: str, departures: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["departures"] = departures
    return response


def with_swapped_provenance(row_id: str) -> dict[str, Any]:
    """A recorded candidates response with its two candidates' provenance facets swapped."""
    response = panel(row_id)
    first, second = (
        spec["resolved"]["facets"] for spec in response["parts"][0]["candidates"]["specs"]
    )
    first["provenance"], second["provenance"] = second["provenance"], first["provenance"]
    return response


def with_provenance_of(row_id: str, source_id: str) -> dict[str, Any]:
    """A recorded definite response carrying another response's first provenance facet."""
    response = panel(row_id)
    donor = panel(source_id)["parts"][0]["candidates"]["specs"][0]["resolved"]["facets"]
    response["parts"][0]["spec"]["resolved"]["facets"]["provenance"] = donor["provenance"]
    return response


def with_ids_provenance(row_id: str) -> dict[str, Any]:
    """A recorded definite response whose provenance facet names IDS."""
    response = panel(row_id)
    facet = response["parts"][0]["spec"]["resolved"]["facets"]["provenance"]
    facet["ref"] = IDS
    facet["data_commons"]["id"] = "dfo"
    return response


def with_bound_provenance(response: dict[str, Any]) -> dict[str, Any]:
    """``response`` with its first spec's identity binding the provenance its facets name."""
    spec = response["parts"][0]["spec"]
    ref = spec["resolved"]["facets"]["provenance"]["ref"]
    facets = spec["definition"]["identity"].setdefault("facets", {})
    facets["provenance"] = {"state": "value", "ref": ref}
    return response


def as_candidates(row_id: str, *, second_dataset: str | None = None) -> dict[str, Any]:
    """A recorded definite response recast as a candidates part: its spec, then a copy that
    serves only ``Other_StatVar``, carrying ``second_dataset`` as its provenance when given."""
    response = panel(row_id)
    part = response["parts"][0]
    spec = part.pop("spec")
    second = copy.deepcopy(spec)
    second["spec_id"] = second["definition"]["spec_id"] = f"{spec['spec_id']}_other"
    serve(second["spec_id"], ["Other_StatVar"])
    if second_dataset is not None:
        second["resolved"]["facets"]["provenance"]["ref"] = second_dataset
    part["status"] = response["status"] = "candidates"
    part["candidates"] = {"specs": [spec, second]}
    return response


def candidates_of(*readings: tuple[str, int]) -> dict[str, Any]:
    """A candidates response whose readings are recorded Specs. Each ``(row id, index)``
    names the Spec at ``index`` among the specs of that row's first part (`spec_dicts`)."""
    specs = [
        copy.deepcopy(spec_dicts(panel(row_id)["parts"][0])[index]) for row_id, index in readings
    ]
    part = {"status": "candidates", "candidates": {"specs": specs}, "warnings": []}
    return {"kind": "resolution", "status": "candidates", "parts": [part], "diagnostics": {}}


# A WDI GDP reading beside an IMF GDP and an IMF GDP per capita reading.
GDP_READINGS = candidates_of(("weo-002", 0), ("weo-004", 0), ("weo-034", 1))


def no_data(**body: Any) -> dict[str, Any]:
    part = {"status": "no_data", "no_data": body}
    return {"kind": "resolution", "status": "no_data", "parts": [part], "diagnostics": {}}


def unsupported(code: str) -> dict[str, Any]:
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "population_type": "FinancialFlow"},
        "slots": [{"property": "crsPurpose", "binding": {"state": "unbound"}}],
        "entities": {"origin": ["country/FRA"]},
        "requested_window": {"kind": "all"},
        "facets": {"unit": {"state": "value", "request": {"currency": "XDR", "prices": "current"}}},
    }
    part = {
        "status": "unsupported",
        "unsupported": {
            "code": code,
            "pointer": "/identity/facets/unit",
            "detail": "not supported",
            "definition": {"schema_version": 1, "identity": identity},
        },
    }
    return {"kind": "resolution", "status": "unsupported", "parts": [part], "diagnostics": {}}


WDI_GDP = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
WDI_GDP_PER_CAPITA = "Amount_EconomicActivity_GrossDomesticProduction_Nominal_PerCapita"
IMF_GDP_PER_CAPITA = (
    "ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_Nominal"
    "_AsAFractionOf_Count_Person"
)


def problem(code: str) -> dict[str, Any]:
    """An RFC 9457 problem document, as a door returns it with a non-2xx status."""
    return {
        "type": f"/errors/{code}",
        "title": "Not implemented",
        "status": 501,
        "detail": "The XDR unit cannot be bound on this deployment.",
        "code": code,
        "pointer": "/input/entries/0/identity/facets/unit",
    }


UNIT_EUR = {"currency": "EUR", "prices": "constant", "base_year": 2022}

ROWS = [
    # disposition: kind, status, scope place. Every case asserts it, so it is never n/a.
    ("disposition", {"definite": {}}, panel("crs-032"), PASS),
    ("disposition", {"no_data": {}, "unsupported": {}}, panel("crs-032"), FAIL),
    # A definite answer drawn from the candidate set meets a candidates-only expectation.
    ("disposition", {"no_data": {}, "candidates": {}}, panel("crs-032"), PASS),
    ("disposition", {"mixed": {}}, panel("weo-008"), PASS),
    ("disposition", {"kind": "catalogue", "scope_place": None}, answer("catalogue"), PASS),
    (
        "disposition",
        {"kind": "catalogue", "scope_place": "country/KEN"},
        answer("catalogue"),
        FAIL,
    ),
    ("disposition", {"kind": "catalogue"}, panel("crs-032"), FAIL),
    # A door that refuses the request answers with a problem document.
    (
        "disposition",
        {"kind": "problem", "problem": {"code": "facet_binding_unsupported"}},
        problem("facet_binding_unsupported"),
        PASS,
    ),
    (
        "disposition",
        {"kind": "problem", "problem": {"code": "facet_binding_unsupported"}},
        problem("unit_request_unsupported"),
        FAIL,
    ),
    ("disposition", {"definite": {}}, problem("facet_binding_unsupported"), FAIL),
    (
        "disposition",
        {"kind": ["resolution", "problem"], "definite": {}, "problem": {"code": "x"}},
        panel("crs-032"),
        PASS,
    ),
    ("disposition", {"kind": "problem", "problem": {"code": "x"}}, panel("crs-032"), FAIL),
    # measure: shape keys, bound and open slots, StatVars, families.
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "shape": {"population_type": "FinancialFlow", "measurement_denominator": None},
                    "bound": {
                        "financialFlowType": "Disbursement",
                        "crsTypeOfFlow": "CRSTypeOfFlow21",
                    },
                    "open": ["crsPurpose"],
                }
            }
        },
        panel("crs-032"),
        PASS,
    ),
    (
        "measure",
        {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-032"),
        PASS,
    ),
    ("measure", {"definite": {"measure": {"family": "crs.commitment"}}}, panel("crs-032"), FAIL),
    (
        "measure",
        {"definite": {"measure": {"family": ["crs.commitment", "crs.disbursement_gross"]}}},
        panel("crs-032"),
        PASS,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "shape": {"population_type": "FinancialFlow"},
                    "bound": {"crsPurpose": "CRSPurposeCode12220"},
                }
            }
        },
        panel("crs-032"),
        FAIL,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["nettingBasis"]}
            }
        },
        panel("crs-032"),
        FAIL,
    ),
    # A slot the identity leaves out excludes every member asserting it, so it is not open.
    (
        "measure",
        {"definite": {"measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["sex"]}}},
        panel("crs-001"),
        FAIL,
    ),
    # A set binding matches in any order.
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": ["CRSPurposeCode120", "CRSPurposeCode110"]},
                }
            }
        },
        panel("crs-048"),
        PASS,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": "CRSPurposeCode110"},
                }
            }
        },
        panel("crs-048"),
        FAIL,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "stat_vars": [
                        "Saving_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal_AsAFractionOf_ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_Nominal"
                    ]
                }
            }
        },
        panel("weo-033"),
        PASS,
    ),
    ("measure", {"definite": {"measure": {"stat_vars": ["Count_Person"]}}}, panel("weo-033"), FAIL),
    # weo-014's identity marks the PerCapita denominator unresolved, and the dcid is resolved.
    (
        "measure",
        {"definite": {"measure": {"shape": {"measurement_denominator": "PerCapita"}}}},
        panel("weo-014"),
        PASS,
    ),
    (
        "measure",
        {"definite": {"measure": {"shape": {"measurement_denominator": "Count_Person"}}}},
        panel("weo-014"),
        FAIL,
    ),
    (
        "measure",
        {"definite": {"measure": {"shape": {"measurement_denominator": None}}}},
        panel("weo-014"),
        FAIL,
    ),
    # A resolved denominator reads from the identity's ref.
    (
        "measure",
        {"candidates": {"measure": {"shape": {"measurement_denominator": "Count_Person"}}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"definite": {}}, panel("crs-032"), NA),
    # A status the expectation does not accept leaves the check unscored: unreached when a
    # block asserts it, n/a when none does.
    ("measure", {"definite": {"measure": {"family": "wdi.gdp"}}}, panel("weo-045"), UNREACHED),
    ("measure", {"definite": {}}, panel("weo-045"), NA),
    # An accepted kind other than resolution carries no parts to score.
    (
        "measure",
        {
            "kind": ["resolution", "catalogue"],
            "definite": {"measure": {"family": "crs.commitment"}},
        },
        answer("catalogue"),
        NA,
    ),
    # A candidates part passes when one candidate is the measure.
    (
        "measure",
        {"candidates": {"measure": {"family": "weo.gdp_per_capita"}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"candidates": {"measure": {"family": "crs.commitment"}}}, panel("weo-034"), FAIL),
    # Under candidates, each pinned StatVar is served by its own candidate; extras pass.
    (
        "measure",
        {"candidates": {"measure": {"stat_vars": [IMF_GDP_PER_CAPITA, WDI_GDP_PER_CAPITA]}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"candidates": {"measure": {"stat_vars": [WDI_GDP]}}}, GDP_READINGS, PASS),
    (
        "measure",
        {"candidates": {"measure": {"stat_vars": [WDI_GDP_PER_CAPITA, "Count_Person"]}}},
        panel("weo-034"),
        FAIL,
    ),
    (
        "measure",
        {
            "candidates": {
                "measure": {
                    "shape": {"population_type": "EconomicProduction"},
                    "stat_vars": [WDI_GDP],
                }
            }
        },
        GDP_READINGS,
        PASS,
    ),
    (
        "measure",
        {
            "candidates": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "stat_vars": [WDI_GDP]}
            }
        },
        GDP_READINGS,
        FAIL,
    ),
    # An unsupported part's definition carries the identity, without StatVars.
    (
        "measure",
        {
            "unsupported": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["crsPurpose"]}
            }
        },
        unsupported("unit_request_unsupported"),
        PASS,
    ),
    (
        "measure",
        {"unsupported": {"measure": {"stat_vars": ["X"]}}},
        unsupported("unit_request_unsupported"),
        FAIL,
    ),
    # A no-data part without a flagged match carries no measure.
    (
        "measure",
        {"no_data": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-013"),
        NA,
    ),
    # entities: the exact (dcid, role) set; a group read as members.
    ("entities", {"definite": {"entities": CRS_032_ENTITIES}}, panel("crs-032"), PASS),
    ("entities", {"definite": {"entities": CRS_032_ENTITIES[:1]}}, panel("crs-032"), FAIL),
    (
        "entities",
        {"definite": {"entities": [{"dcid": "country/BRA", "role": "observationAbout"}]}},
        panel("crs-032"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"dcid": "EuropeanUnion", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"dcid": "africa", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    # weo-036 records G20 with no graph node: a label names it, case and spaces aside.
    (
        "entities",
        {
            "definite": {
                "entities": [{"label": " g20 ", "role": "observationAbout", "expands": True}]
            }
        },
        panel("weo-036"),
        PASS,
    ),
    (
        "entities",
        {"definite": {"entities": [{"label": "G7", "role": "observationAbout", "expands": True}]}},
        panel("weo-036"),
        FAIL,
    ),
    (
        "entities",
        {"definite": {"entities": [{"dcid": "G20", "role": "observationAbout", "expands": True}]}},
        panel("weo-036"),
        FAIL,
    ),
    # weo-036 records G20's membership registry id: a group_id names it exactly.
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"group_id": "groups/G20", "role": "observationAbout", "expands": True}
                ]
            }
        },
        panel("weo-036"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [{"group_id": "groups/G7", "role": "observationAbout", "expands": True}]
            }
        },
        panel("weo-036"),
        FAIL,
    ),
    # crs-006 records the EU's graph node and no registry id.
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"group_id": "groups/EU", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    # or_total: the members still pass, the total alone passes, and any other place fails.
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {
                        "dcid": "EuropeanUnion",
                        "role": "origin",
                        "expands": True,
                        "or_total": "EUTotal",
                    },
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {
                        "dcid": "africa",
                        "role": "origin",
                        "expands": True,
                        "or_total": "EUTotal",
                    },
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    (
        "entities",
        {"definite": {"entities": [*CRS_032_ENTITIES[:1], CRS_032_TOTAL]}},
        panel("crs-032"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [*CRS_032_ENTITIES[:1], CRS_032_TOTAL | {"or_total": "country/FRA"}]
            }
        },
        panel("crs-032"),
        FAIL,
    ),
    # A group read as its total passes only when or_total names that total and it alone is bound.
    *(
        (
            "entities",
            {
                "definite": {
                    "entities": [
                        {"dcid": "EuropeanUnion", "role": "origin", "expands": True} | accepted,
                        {"dcid": "country/ETH", "role": "destination"},
                    ]
                }
            },
            with_group_total("crs-006", "origin", "EUTotal", bound),
            verdict,
        )
        for accepted, bound, verdict in (
            ({"or_total": "EUTotal"}, ["EUTotal"], PASS),
            ({}, ["EUTotal"], FAIL),
            ({"or_total": "OtherTotal"}, ["EUTotal"], FAIL),
            ({"or_total": "EUTotal"}, ["OtherTotal"], FAIL),
            ({"or_total": "EUTotal"}, ["EUTotal", "country/FRA"], FAIL),
        )
    ),
    # The same rule holds for a group named by group_id or label.
    *(
        (
            "entities",
            {
                "definite": {
                    "entities": [
                        {"role": "origin", "expands": True} | named | accepted,
                        {"dcid": "country/ETH", "role": "destination"},
                    ]
                }
            },
            with_group_total("crs-006", "origin", "XTotal", ["XTotal"], ref=None, **named),
            verdict,
        )
        for named in ({"group_id": "groups/X"}, {"label": "Group X"})
        for accepted, verdict in (
            ({"or_total": "XTotal"}, PASS),
            ({"or_total": "OtherTotal"}, FAIL),
            ({}, FAIL),
        )
    ),
    # A label never matches a group the graph holds a node for.
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"label": "European Union", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    (
        "entities",
        {"unsupported": {"entities": [{"dcid": "country/FRA", "role": "origin"}]}},
        unsupported("x"),
        PASS,
    ),
    # An unsupported answer records no group.
    (
        "entities",
        {"unsupported": {"entities": [{"dcid": "country/FRA", "role": "origin", "expands": True}]}},
        unsupported("x"),
        FAIL,
    ),
    ("entities", {"definite": {}}, panel("crs-032"), NA),
    # provenance: the family's, or an override.
    (
        "provenance",
        {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-032"),
        PASS,
    ),
    (
        "provenance",
        {"definite": {"provenance": {"origin": "dfo", "dataset": OECD_CRS}}},
        panel("crs-032"),
        PASS,
    ),
    ("provenance", {"definite": {"provenance": {"origin": "base"}}}, panel("crs-032"), FAIL),
    (
        "provenance",
        {"definite": {"provenance": {"dataset": "dc/base/UN_SDG"}}},
        panel("crs-032"),
        FAIL,
    ),
    ("provenance", {"candidates": {"provenance": {"origin": "dfo"}}}, panel("weo-034"), PASS),
    (
        "provenance",
        {"definite": {"measure": {"shape": {"population_type": "FinancialFlow"}}}},
        panel("crs-032"),
        NA,
    ),
    ("provenance", {"unsupported": {"provenance": {"origin": "dfo"}}}, unsupported("x"), NA),
    # With several families, the provenance is the one of the family the answer matches.
    (
        "provenance",
        {"candidates": {"measure": {"family": ["wdi.gdp_per_capita", "weo.gdp_per_capita"]}}},
        panel("weo-034"),
        PASS,
    ),
    (
        "provenance",
        {"candidates": {"measure": {"family": ["wdi.gdp_per_capita", "weo.gdp_per_capita"]}}},
        with_swapped_provenance("weo-034"),
        FAIL,
    ),
    (
        "provenance",
        {"definite": {"measure": {"family": ["crs.disbursement_gross", "wdi.gdp_per_capita"]}}},
        with_provenance_of("crs-032", "weo-034"),
        FAIL,
    ),
    # On a definite part a family pairs only when its StatVar pin matches too.
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": ["crs.disbursement_gross", "ids.disbursement_unserved"]}
            }
        },
        with_ids_provenance("crs-032"),
        FAIL,
    ),
    # Under candidates, measure passes through the IDS family's pin, and the OECD
    # provenance belongs to a family whose pin fails.
    (
        "provenance",
        {
            "candidates": {
                "measure": {"family": ["crs.disbursement_unserved", "ids.disbursement_served"]}
            }
        },
        as_candidates("crs-032"),
        FAIL,
    ),
    # The candidate serving the IDS family's pin carries OECD; the IDS candidate does not
    # serve it.
    (
        "provenance",
        {
            "candidates": {
                "measure": {"family": ["crs.disbursement_unserved", "ids.disbursement_served"]}
            }
        },
        as_candidates("crs-032", second_dataset=IDS),
        FAIL,
    ),
    (
        "provenance",
        {"candidates": {"measure": {"family": "crs.disbursement_pin_unconfirmed"}}},
        as_candidates("crs-032"),
        U,
    ),
    (
        "provenance",
        {"definite": {"measure": {"family": "crs.disbursement_gl_dataset"}}},
        panel("crs-032"),
        U,
    ),
    # A block's own provenance replaces the family's: the IDS candidate must be the measure.
    (
        "provenance",
        {
            "candidates": {
                "measure": {
                    "shape": {"population_type": "FinancialFlow"},
                    "stat_vars": [CRS_032_FIRST_STAT_VAR],
                },
                "provenance": {"dataset": IDS},
            }
        },
        as_candidates("crs-032", second_dataset=IDS),
        FAIL,
    ),
    (
        "provenance",
        {"unsupported": {"measure": {"family": "crs.flow"}}},
        unsupported("x"),
        NA,
    ),
    # bound reads the identity's provenance facet; a block naming only bound keeps the
    # family's origin and dataset.
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": False},
            }
        },
        panel("crs-032"),
        PASS,
    ),
    ("provenance", {"definite": {"provenance": {"bound": True}}}, panel("crs-032"), FAIL),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": True},
            }
        },
        with_bound_provenance(panel("crs-032")),
        PASS,
    ),
    (
        "provenance",
        {"definite": {"provenance": {"origin": "dfo", "bound": False}}},
        with_bound_provenance(panel("crs-032")),
        FAIL,
    ),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": True},
            }
        },
        with_bound_provenance(with_ids_provenance("crs-032")),
        FAIL,
    ),
    # A family whose slots are unconfirmed pairs as unverifiable.
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": ["crs.disbursement_gross", "ids.disbursement_unconfirmed"]}
            }
        },
        with_ids_provenance("crs-032"),
        U,
    ),
    # An answer matching no family is held to any family's provenance.
    (
        "provenance",
        {"definite": {"measure": {"family": ["crs.commitment", "wdi.gdp"]}}},
        panel("crs-032"),
        PASS,
    ),
    # request: window and unit.
    ("request", {"definite": {"window": {"kind": "all"}}}, panel("crs-032"), PASS),
    ("request", {"definite": {"window": {"kind": "latest"}}}, panel("crs-032"), FAIL),
    (
        "request",
        {"definite": {"window": {"kind": "range", "start": 2015, "end": 2026}}},
        panel("weo-033"),
        PASS,
    ),
    ("request", {"definite": {"window": {"kind": "range", "start": 2015}}}, panel("weo-033"), FAIL),
    (
        "request",
        {"definite": {"unit": UNIT_EUR}},
        with_spec_identity("crs-032", facets={"unit": {"state": "value", "request": UNIT_EUR}}),
        PASS,
    ),
    (
        "request",
        {"definite": {"unit": {**UNIT_EUR, "currency": "USD"}}},
        with_spec_identity("crs-032", facets={"unit": {"state": "value", "request": UNIT_EUR}}),
        FAIL,
    ),
    (
        "request",
        {"definite": {"unit": "none"}},
        with_spec_identity("crs-032", facets={"unit": {"state": "value", "request": UNIT_EUR}}),
        FAIL,
    ),
    ("request", {"definite": {"unit": UNIT_EUR}}, panel("crs-032"), FAIL),
    # An omitted unit field is not asserted.
    (
        "request",
        {"definite": {"unit": {"currency": "EUR"}}},
        with_spec_identity("crs-032", facets={"unit": {"state": "value", "request": UNIT_EUR}}),
        PASS,
    ),
    ("request", {"definite": {}}, panel("crs-032"), NA),
    # operations: verb and, where set, axis and target year, in order.
    ("operations", {"definite": {"operations": []}}, panel("crs-032"), PASS),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_operations("crs-032", [{"verb": "rank", "phrase": "top donors", "over": "origin"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_operations("crs-032", [{"verb": "rank", "phrase": "top", "over": "origin"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "destination"}]}},
        with_operations("crs-032", [{"verb": "rank", "phrase": "top", "over": "origin"}]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "forecast", "target_year": 2030}]}},
        with_operations(
            "crs-032", [{"verb": "forecast", "phrase": "in 2030", "target_year": 2031}]
        ),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": []}},
        with_operations("crs-032", [{"verb": "growth", "phrase": "change"}]),
        FAIL,
    ),
    # A reader that echoes none meets a rank by the axis the answer lists.
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", open_roles=["origin"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", groups=["origin"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "destination"}]}},
        with_listing("crs-032", open_roles=["origin"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "place"}]}},
        with_listing("crs-032", groups=["observationAbout"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "place"}]}},
        with_listing("crs-032", groups=["destination"]),
        FAIL,
    ),
    # A rank over category is met by a Studio route beside the open dimension the case
    # names: an open slot alone is an unranked listing, and another open slot lists
    # something else.
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        panel("crs-032"),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        with_route("crs-032", "offer", open_slots=["crsTypeOfFinance"]),
        FAIL,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_route("crs-032", "offer", open_slots=["crsTypeOfFinance"]),
        FAIL,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_route("crs-032", "offer", open_slots=["crsPurpose"]),
        PASS,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_operations("crs-032", [{"verb": "rank", "phrase": "top", "over": "category"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        with_listing("crs-032", bound_slots=True),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_listing("crs-032", open_roles=["destination"], bound_slots=True),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_listing("crs-032", bound_slots=True),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", open_roles=["origin"], operations=[{"verb": "growth"}]),
        FAIL,
    ),
    # A group read whole lists no member, so it meets no rank.
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", whole=["origin"], bound_slots=True),
        FAIL,
    ),
    # [] asserts no echoed operation; a breakdown or a group's members are none.
    (
        "operations",
        {"definite": {"operations": []}},
        with_listing("crs-032", open_roles=["origin"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": []}},
        with_listing("crs-032", groups=["destination"], whole=["origin"]),
        PASS,
    ),
    # open_roles: the sides every answer opens, as a set.
    (
        "operations",
        {"definite": {"operations": [], "open_roles": ["origin"]}},
        with_listing("crs-032", open_roles=["origin"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"open_roles": ["origin"]}},
        with_listing("crs-032", whole=["origin"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"open_roles": []}},
        with_listing("crs-032", open_roles=["origin"]),
        FAIL,
    ),
    # A Studio route meets growth beside a series of years, and explain and report when
    # the question moves to Studio; an offer beside one year, or beside data, is the
    # route any comparison gets.
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route("crs-032", "offer"),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route("crs-032", "offer", window={"kind": "range", "start_year": 2010}),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route(
            "crs-032", "offer", window={"kind": "range", "start_year": 2023, "end_year": 2023}
        ),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "explain"}]}},
        with_route("crs-032", "auto"),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "explain"}]}},
        with_route("crs-032", "offer"),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "report"}]}},
        with_route("crs-032", "offer"),
        FAIL,
    ),
    ("operations", {"definite": {"operations": [{"verb": "report"}]}}, panel("crs-032"), FAIL),
    (
        "operations",
        {"definite": {"operations": [{"verb": "forecast"}]}},
        with_route("crs-032", "auto"),
        FAIL,
    ),
    ("operations", {"definite": {}}, panel("crs-032"), NA),
    # assumptions: kind and, where set, binding ref and text, in clause order.
    ("assumptions", {"definite": {"assumptions": []}}, panel("crs-032"), PASS),
    (
        "assumptions",
        {"definite": {"assumptions": [{"kind": "open_role", "text": "every provider"}]}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        PASS,
    ),
    (
        "assumptions",
        {"definite": {"assumptions": [{"kind": "open_role", "binding_ref": "where:"}]}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        FAIL,
    ),
    (
        "assumptions",
        {"definite": {"assumptions": []}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        FAIL,
    ),
    ("assumptions", {"definite": {}}, panel("crs-032"), NA),
    # exclusions: the exact references left out and the organisation warnings' params.
    (
        "exclusions",
        {"definite": {"exclusions": {"sources": [_CRS], "organisation_warnings": []}}},
        with_exclusions(
            "crs-032",
            datasets=[_CRS],
            mentions=[{"text": "CRS", "ref": _CRS, "polarity": "exclude"}],
        ),
        PASS,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"sources": ["dc/s/WorldBank"]}}},
        with_exclusions(
            "crs-032",
            mentions=[
                {"text": "the World Bank", "ref": "dc/s/WorldBank", "polarity": "exclude"},
                {"text": "CRS", "ref": _CRS, "polarity": "include"},
            ],
        ),
        PASS,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"sources": [_CRS]}}},
        with_exclusions("crs-032", datasets=[_CRS, "provenance/OECDDAC2A"]),
        FAIL,
    ),
    (
        "exclusions",
        {
            "definite": {
                "exclusions": {
                    "organisation_warnings": [
                        {
                            "organisations": ["World Bank"],
                            "roles": ["provider"],
                            "evidence": ["counted"],
                        }
                    ]
                }
            }
        },
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        PASS,
    ),
    (
        "exclusions",
        {
            "definite": {
                "exclusions": {
                    "organisation_warnings": [
                        {
                            "organisations": ["World Bank"],
                            "roles": ["provider"],
                            "evidence": ["eligible"],
                        }
                    ]
                }
            }
        },
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"organisation_warnings": []}}},
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"not_applied": []}}},
        with_departures("crs-032", [{"code": "measure_not_applied", "asked": "sans le SNPC"}]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"not_applied": ["sans le SNPC"]}}},
        with_departures("crs-032", [{"code": "measure_not_applied", "asked": "sans le SNPC"}]),
        PASS,
    ),
    ("exclusions", {"definite": {"exclusions": {"not_applied": []}}}, panel("crs-032"), PASS),
    ("exclusions", {"definite": {}}, panel("crs-032"), NA),
    # warnings: required codes on the part or the request; extras pass.
    ("warnings", {"definite": {"warnings": ["role_scope_defaulted"]}}, panel("crs-002"), PASS),
    ("warnings", {"definite": {"warnings": ["binding_folded"]}}, panel("crs-002"), FAIL),
    (
        "warnings",
        {"no_data": {"warnings": ["un_system_unavailable"]}},
        {
            **no_data(reason="no_observations"),
            "diagnostics": {
                "warnings": [{"code": "un_system_unavailable", "severity": "warn", "message": "m"}]
            },
        },
        PASS,
    ),
    ("warnings", {"definite": {}}, panel("crs-002"), NA),
    # refusal: no-data reason, category and gate; unsupported code; declined reason.
    ("refusal", {"no_data": {"reason": "no_observations"}}, panel("crs-013"), PASS),
    (
        "refusal",
        {"no_data": {"reason": ["entity_not_resolved", "no_observations"]}},
        panel("crs-013"),
        PASS,
    ),
    ("refusal", {"no_data": {"reason": "entity_not_resolved"}}, panel("crs-013"), FAIL),
    (
        "refusal",
        {"no_data": {"reason": "no_observations", "category": "absent"}},
        no_data(reason="no_observations", category="absent"),
        PASS,
    ),
    (
        "refusal",
        {"no_data": {"category": "unresolved"}},
        no_data(reason="no_observations", category="absent"),
        FAIL,
    ),
    (
        "refusal",
        {"no_data": {"gate": "no_member_has_data_at_place"}},
        no_data(reason="no_observations", category="absent"),
        FAIL,
    ),
    (
        "refusal",
        {"unsupported": {"code": "unit_request_unsupported"}},
        unsupported("unit_request_unsupported"),
        PASS,
    ),
    (
        "refusal",
        {"unsupported": {"code": "unit_request_unsupported"}},
        unsupported("facet_binding_unsupported"),
        FAIL,
    ),
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        answer("declined", reason="out_of_scope"),
        PASS,
    ),
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        answer("declined", reason="requires_analysis"),
        FAIL,
    ),
    (
        "refusal",
        {"kind": ["catalogue", "declined"], "declined": {"reason": "out_of_scope"}},
        answer("catalogue"),
        NA,
    ),
    ("refusal", {"definite": {}, "no_data": {"reason": "no_observations"}}, panel("crs-032"), NA),
    # A declined-only case answered with a resolution never reads the reason.
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        panel("crs-032"),
        UNREACHED,
    ),
    # A resolution in a status the case does not accept reaches no block, so the declined
    # reason reads unreached, as for dq-ext-042 and dq-ids-054; one in an accepted status
    # reached the resolution block instead.
    (
        "refusal",
        {
            "kind": ["declined", "resolution"],
            "declined": {"reason": "out_of_scope"},
            "definite": {},
        },
        panel("weo-034"),
        UNREACHED,
    ),
    (
        "refusal",
        {
            "kind": ["declined", "resolution"],
            "declined": {"reason": "out_of_scope"},
            "definite": {},
        },
        panel("crs-032"),
        NA,
    ),
    # A problem document returns no part for the asserted no-data block to score.
    (
        "refusal",
        {"no_data": {"reason": "no_observations"}},
        problem("facet_binding_unsupported"),
        UNREACHED,
    ),
    # candidates: every family pairs with its own candidate.
    (
        "candidates",
        {"candidates": {"include_families": ["wdi.gdp_per_capita", "weo.gdp_per_capita"]}},
        panel("weo-034"),
        PASS,
    ),
    (
        "candidates",
        {"candidates": {"include_families": ["wdi.gdp_per_capita", "crs.commitment"]}},
        panel("weo-034"),
        FAIL,
    ),
    # Both IMF families match only the one IMF candidate, so they cannot both be included.
    (
        "candidates",
        {"candidates": {"include_families": ["weo.gdp_per_capita", "weo.gdp_any"]}},
        panel("weo-034"),
        FAIL,
    ),
    # GDP_READINGS offers two IMF readings, so both IMF families pair.
    (
        "candidates",
        {"candidates": {"include_families": ["weo.gdp_per_capita", "weo.gdp_any"]}},
        GDP_READINGS,
        PASS,
    ),
    (
        "candidates",
        {"definite": {}, "candidates": {"include_families": ["wdi.gdp"]}},
        panel("crs-032"),
        NA,
    ),
    # parts: each expected part in order, with every part check.
    (
        "parts",
        {
            "parts": [
                {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
                {"definite": {"warnings": ["binding_folded"]}},
            ]
        },
        panel("crs-048"),
        PASS,
    ),
    (
        "parts",
        {"parts": [{"definite": {}}, {"definite": {"warnings": ["role_scope_defaulted"]}}]},
        panel("crs-048"),
        FAIL,
    ),
    (
        "parts",
        {"parts": [{"no_data": {"reason": "no_observations"}}, {"definite": {}}]},
        panel("weo-008"),
        PASS,
    ),
    ("parts", {"parts": [{"definite": {}}, {"definite": {}}]}, panel("weo-008"), FAIL),
    (
        "parts",
        {"parts": [{"definite": {}}, {"definite": {}}, {"definite": {}}]},
        panel("crs-048"),
        FAIL,
    ),
    ("parts", {"definite": {}}, panel("crs-048"), NA),
    # Another kind the case accepts carries no parts to expect.
    (
        "parts",
        {
            "kind": ["resolution", "declined"],
            "declined": {"reason": "out_of_scope"},
            "parts": [{"definite": {}}, {"definite": {}}],
        },
        answer("declined", reason="out_of_scope"),
        NA,
    ),
]


@pytest.mark.parametrize(
    ("check", "expect", "response", "verdict"),
    ROWS,
    ids=[f"{row[0]}-{i}-{row[3]}" for i, row in enumerate(ROWS)],
)
def test_check_verdicts(check, expect, response, verdict, ctx: ScoreContext):
    result = CHECKS[check](make_case(expect), response, ctx)
    assert result.verdict == verdict, result.detail


@pytest.mark.parametrize(("listed", "verdict"), [(True, PASS), (False, FAIL)])
def test_an_app_listing_its_members_on_the_wire_is_scored_from_them(listed: bool, verdict):
    """An app with no members door is scored from the StatVars its own wire lists, so the
    base side of a paired run reads no door it lacks."""
    response = panel("weo-033")
    spec = response["parts"][0]["spec"]
    served = panel_members(spec["spec_id"], spec["definition"])
    spec["resolved"]["stat_vars"]["items"] = [
        {"ref": stat_var} for stat_var in (served if listed else ["Count_Person"])
    ]
    ctx = ScoreContext(schema=schema_listing_members(), members=no_members_door)

    result = CHECKS["measure"](
        make_case({"definite": {"measure": {"stat_vars": served}}}), response, ctx
    )

    assert result.verdict == verdict, result.detail


@pytest.mark.parametrize(
    ("door", "verdict", "infra"),
    [(no_members_door, U, True), (refusing_members_door, FAIL, False)],
    ids=["failed_read", "refused_definition"],
)
@pytest.mark.parametrize(
    ("check", "expect", "response"),
    [
        (
            "candidates",
            {"candidates": {"include_families": ["crs.disbursement_unserved"]}},
            as_candidates("crs-032"),
        ),
        ("measure", {"definite": {"measure": {"stat_vars": ["Count_Person"]}}}, panel("weo-033")),
    ],
    ids=["candidates", "measure"],
)
def test_a_members_read_that_fails_is_infrastructure_and_one_refused_fails_the_answer(
    check: CheckName, expect: dict, response: dict, door, verdict, infra: bool
):
    """StatVars pair only through the members door here. A door that answers 404 makes the
    check an infrastructure loss, and one refusing the definition fails the answer."""
    ctx = ScoreContext(
        schema=WireSchema.from_document({"response": response_schema()}), members=door
    )

    result = CHECKS[check](make_case(expect), response, ctx)

    assert (result.verdict, result.infra) == (verdict, infra), result.detail


GROUP_A = (
    "disposition",
    "measure",
    "entities",
    "provenance",
    "request",
    "operations",
    "refusal",
    "warnings",
    "candidates",
    "parts",
)


def test_every_check_has_pass_fail_and_na_rows():
    """Group A's rows; ``test_group_b.py`` and ``test_materialisation.py`` cover group B."""
    covered = {(row[0], row[3]) for row in ROWS}
    for check in GROUP_A:
        verdicts = {PASS, FAIL} if check == "disposition" else {PASS, FAIL, NA}
        assert verdicts <= {v for c, v in covered if c == check}, check


def test_unit_none_passes_when_the_wire_omits_the_unit_facet(ctx: ScoreContext):
    """`exclude_none` drops the identity's facets map; the schema still declares it, so the
    read is None and `unit: none` holds."""
    response = panel("crs-032")
    assert "facets" not in response["parts"][0]["spec"]["definition"]["identity"]
    case = make_case({"definite": {"unit": "none"}})
    assert CHECKS["request"](case, response, ctx).verdict == PASS


def test_an_unconfirmed_value_is_unverifiable(ctx: ScoreContext):
    case = make_case(
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": {"gl": "the health purpose codes"}},
                }
            }
        }
    )
    assert CHECKS["measure"](case, panel("crs-032"), ctx).verdict == U


def test_a_failure_names_the_part_and_the_field(ctx: ScoreContext):
    case = make_case({"definite": {"measure": {"family": "crs.commitment"}}})
    result = CHECKS["measure"](case, panel("crs-032"), ctx)
    assert result.detail.startswith("parts[0]: shape population_type")


def test_a_shared_field_applies_under_each_accepted_status(ctx: ScoreContext):
    case = make_case({"entities": CRS_032_ENTITIES, "definite": {}, "no_data": {}})
    assert CHECKS["entities"](case, panel("crs-032"), ctx).verdict == PASS
    assert CHECKS["entities"](case, panel("crs-013"), ctx).verdict == NA


COMMITMENT = {"measure": {"family": "crs.commitment"}}
DISBURSEMENT = {"measure": {"family": "crs.disbursement_gross"}}


def with_part_status(row_id: str, index: int, status: str) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][index]["status"] = status
    return response


def with_part_from(row_id: str, index: int, source_id: str) -> dict[str, Any]:
    """A recorded response with the part at ``index`` replaced by ``source_id``'s first part."""
    response = panel(row_id)
    response["parts"][index] = panel(source_id)["parts"][0]
    return response


@pytest.mark.parametrize(
    ("expect", "head", "base", "outcome"),
    [
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            panel("weo-034"),
            Outcome.PRE_EXISTING,
            id="other-status",
        ),
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            answer("catalogue"),
            Outcome.PRE_EXISTING,
            id="other-kind",
        ),
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            problem("x"),
            Outcome.PRE_EXISTING,
            id="problem",
        ),
        pytest.param(
            {"parts": [{"definite": {}}, {"definite": COMMITMENT}]},
            panel("crs-048"),
            panel("crs-032"),
            Outcome.PRE_EXISTING,
            id="missing-part",
        ),
        # The head fails part 0, which the base reached and passed; the base left only
        # part 1 unscored, so the failure is the head's own.
        pytest.param(
            {"parts": [{"definite": DISBURSEMENT}, {"definite": DISBURSEMENT}]},
            with_part_from("crs-048", 0, "weo-001"),
            with_part_status("crs-048", 1, "no_data"),
            Outcome.REGRESSION,
            id="other-part-reached",
        ),
    ],
)
def test_a_head_that_fixes_the_disposition_and_fails_the_measure(
    expect, head, base, outcome, ctx: ScoreContext
):
    """dq-ext-005's shape: the base's answer never reaches the expected block, so its
    measure never runs, and the head reaches it with the wrong measure. The failure is
    pre-existing unless the head failed on a part the base reached."""
    case = make_case(expect)
    head_result = CHECKS["measure"](case, head, ctx)
    base_result = CHECKS["measure"](case, base, ctx)
    assert (head_result.verdict, base_result.verdict) == (FAIL, UNREACHED)
    head_sample = Observation(head_result.verdict, parts=head_result.parts)
    base_sample = Observation(base_result.verdict, parts=base_result.parts)

    judgement = judge(
        check="measure",
        head=[head_sample] * 3,
        base=[base_sample] * 3,
        confirm=(head_sample, base_sample),
    )

    assert judgement.outcome == outcome


# A status block asserting each part check, answered by ASSERTED_UNPAIRED's response,
# whose status the block's expectation does not accept.
ASSERTING = {
    "measure": {"definite": COMMITMENT},
    "provenance": {"definite": {"provenance": {"origin": "dfo"}}},
    "entities": {"definite": {"entities": CRS_032_ENTITIES}},
    "request": {"definite": {"window": {"kind": "all"}}},
    "operations": {"definite": {"operations": []}},
    "warnings": {"definite": {"warnings": ["role_scope_defaulted"]}},
    "assumptions": {"definite": {"assumptions": []}},
    "exclusions": {"definite": {"exclusions": {"organisation_warnings": []}}},
    "departures": {"definite": {"departures": {"absent": ["closest_match"]}}},
    "skills": {"definite": {"skills": {"present": True}}},
    "total": {"definite": {"total": True}},
    "candidates": {"candidates": {"include_families": ["crs.flow"]}},
    "refusal": {"no_data": {"reason": "no_observations"}},
}


def test_every_part_check_has_an_asserting_block():
    assert set(ASSERTING) == set(PART_CHECKS)


@pytest.mark.parametrize("check", sorted(ASSERTING))
def test_an_unpaired_part_is_unreached_only_for_a_check_its_blocks_assert(check, ctx: ScoreContext):
    """The asserting block reads unreached; a block under the same status asserting another
    check alone, on the same unpaired answer, reads n/a."""
    status = next(iter(ASSERTING[check]))
    # A definite answer meets a candidates-only expectation, so a no-data one is unpaired.
    unpaired = {"definite": panel("weo-034"), "candidates": no_data()}.get(status, panel("crs-032"))
    other = {"entities": CRS_032_ENTITIES} if check == "warnings" else {"warnings": []}
    assert CHECKS[check](make_case(ASSERTING[check]), unpaired, ctx).verdict == UNREACHED
    assert CHECKS[check](make_case({status: other}), unpaired, ctx).verdict == NA


@pytest.mark.parametrize("check", ["disposition", "parts", "measure"])
def test_every_check_names_a_problem_document_by_its_kind(check, ctx: ScoreContext):
    case = make_case({"parts": [{"definite": COMMITMENT}, {"definite": {}}]})
    result = CHECKS[check](case, problem("facet_binding_unsupported"), ctx)
    assert result.detail.startswith("kind: got 'problem'"), result.detail
