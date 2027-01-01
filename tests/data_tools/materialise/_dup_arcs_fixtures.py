"""The India life-expectancy and Schema provenances return duplicate arc values; these are recorded
StatVar arcs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

DUAL_PROVENANCES = ("dc/base/India_LifeExpectancy", "dc/base/Schema")


def doubled_wire_arcs(
    values_by_property: Mapping[str, Sequence[str]],
    *,
    provenances: tuple[str, str] = DUAL_PROVENANCES,
) -> dict[str, dict]:
    return {
        prop: {
            "nodes": [
                {"dcid": value, "provenanceId": provenance}
                for value in values
                for provenance in provenances
            ]
        }
        for prop, values in values_by_property.items()
    }


LIFE_EXPECTANCY_FEMALE_VALUES: dict[str, tuple[str, ...]] = {
    "typeOf": ("StatisticalVariable",),
    "measuredProperty": ("lifeExpectancy",),
    "populationType": ("Person",),
    "statType": ("measuredValue",),
    "measurementQualifier": (),
    "measurementDenominator": (),
    "constraintProperties": ("gender",),
    "observationProperties": (),
    "gender": ("Female",),
}

LIFE_EXPECTANCY_MALE_VALUES: dict[str, tuple[str, ...]] = {
    **LIFE_EXPECTANCY_FEMALE_VALUES,
    "gender": ("Male",),
}

MORTALITY_INFANT_VALUES: dict[str, tuple[str, ...]] = {
    "typeOf": ("StatisticalVariable",),
    "measuredProperty": ("count",),
    "populationType": ("MortalityEvent",),
    "statType": ("measuredValue",),
    "measurementQualifier": (),
    "constraintProperties": ("ageGroupClassification",),
    "observationProperties": (),
    "ageGroupClassification": ("Infant",),
    "measurementDenominator": ("Count_BirthEvent_LiveBirth",),
}

# Single-provenance control: no property is doubled.
HEALTH_SPENDING_CONTROL_VALUES: dict[str, tuple[str, ...]] = {
    "typeOf": ("StatisticalVariable",),
    "measuredProperty": ("amount",),
    "populationType": ("EconomicActivity",),
    "statType": ("measuredValue",),
    "measurementQualifier": (),
    "constraintProperties": ("activitySource", "expenditureType"),
    "observationProperties": (),
    "activitySource": ("ExpenditureActivity",),
    "expenditureType": ("HealthcareExpenditure",),
    "measurementDenominator": ("Count_Person",),
}
