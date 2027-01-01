"""Fixture frames in development-finance shapes, built through `Frame.build` so they include the
grammar's guarantees.

A frame cannot state a missing value: every `value` is finite and `status` is refused. A gap is an
absent row, so coverage language says "skips absent grid cells", not "skips nulls".
"""

from __future__ import annotations

from dfo_frame_grammar import Frame

_UNIT_USD = "dcid:USDollar"
_UNIT_PERCENT = "dcid:Percent"

_STAT_VAR_ODA_DISBURSED = "dcid:OfficialDevelopmentAssistanceNet_Disbursement"
_STAT_VAR_ODA_RECEIVED = "dcid:OfficialDevelopmentAssistanceNet_Received"
_STAT_VAR_GNI = "dcid:GrossNationalIncome"
_STAT_VAR_ODA_BILATERAL = "dcid:OdaBilateralGrossDisbursement"
_STAT_VAR_ODA_IMPUTED_MULTILATERAL = "dcid:OdaImputedMultilateralGrossDisbursement"

# Synthetic USD amounts.
_ODA_DISBURSED_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2021"): 47_805_000_000.0,
    ("dcid:USA", "2022"): 55_303_000_000.0,
    ("dcid:USA", "2023"): 63_575_000_000.0,
    ("dcid:GBR", "2021"): 15_688_000_000.0,
    ("dcid:GBR", "2022"): 15_694_000_000.0,
    ("dcid:GBR", "2023"): 19_073_000_000.0,
    ("dcid:FRA", "2021"): 15_476_000_000.0,
    ("dcid:FRA", "2022"): 15_942_000_000.0,
    ("dcid:FRA", "2023"): 15_366_000_000.0,
    ("dcid:DEU", "2021"): 33_269_000_000.0,
    ("dcid:DEU", "2022"): 35_037_000_000.0,
    ("dcid:DEU", "2023"): 36_680_000_000.0,
    ("dcid:JPN", "2021"): 17_631_000_000.0,
    ("dcid:JPN", "2022"): 17_463_000_000.0,
    ("dcid:JPN", "2023"): 19_640_000_000.0,
}

_ODA_SHARE_OF_GNI_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2022"): 0.0022,
    ("dcid:USA", "2023"): 0.0024,
    ("dcid:GBR", "2022"): 0.0051,
    ("dcid:GBR", "2023"): 0.0058,
    ("dcid:FRA", "2022"): 0.0056,
    ("dcid:FRA", "2023"): 0.0050,
}

_ODA_RECEIVED_BY_RECIPIENT_YEAR: dict[tuple[str, str], float] = {
    ("dcid:KEN", "2021"): 3_115_000_000.0,
    ("dcid:KEN", "2022"): 2_939_000_000.0,
    ("dcid:KEN", "2023"): 3_302_000_000.0,
    ("dcid:ETH", "2021"): 5_223_000_000.0,
    ("dcid:ETH", "2023"): 4_871_000_000.0,
    ("dcid:BGD", "2022"): 3_886_000_000.0,
    ("dcid:BGD", "2023"): 4_015_000_000.0,
    ("dcid:HTI", "2021"): 1_207_000_000.0,
    ("dcid:HTI", "2022"): 1_344_000_000.0,
}

_GNI_BY_DONOR_YEAR: dict[tuple[str, str], float] = {
    ("dcid:USA", "2022"): 25_130_000_000_000.0,
    ("dcid:USA", "2023"): 26_486_000_000_000.0,
    ("dcid:GBR", "2022"): 3_076_000_000_000.0,
    ("dcid:GBR", "2023"): 3_290_000_000_000.0,
    ("dcid:FRA", "2022"): 2_846_000_000_000.0,
    ("dcid:FRA", "2023"): 3_030_000_000_000.0,
}

_ODA_SINGLE_REPORTER_TIME_SERIES: dict[str, float] = {
    "2017": 34_990_000_000.0,
    "2018": 34_728_000_000.0,
    "2019": 34_620_000_000.0,
    "2020": 35_575_000_000.0,
    # 2021 is deliberately absent, an interior gap `growth` computes across.
    "2022": 55_303_000_000.0,
    "2023": 63_575_000_000.0,
    "2024": 65_000_000_000.0,
}


def plain_single_unit_frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": donor,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (donor, year), value in _ODA_DISBURSED_BY_DONOR_YEAR.items()
        ],
    )


def multi_unit_frame() -> Frame:
    """ODA in USD beside ODA as a share of GNI, which every verb refuses unless the unit is
    resolved.
    """
    rows = [
        {
            "stat_var": _STAT_VAR_ODA_DISBURSED,
            "reporter": donor,
            "time_period": year,
            "value": value,
            "unit": _UNIT_USD,
        }
        for (donor, year), value in _ODA_DISBURSED_BY_DONOR_YEAR.items()
        if year in ("2022", "2023") and donor in ("dcid:USA", "dcid:GBR", "dcid:FRA")
    ]
    rows += [
        {
            "stat_var": _STAT_VAR_ODA_DISBURSED,
            "reporter": donor,
            "time_period": year,
            "value": value,
            "unit": _UNIT_PERCENT,
        }
        for (donor, year), value in _ODA_SHARE_OF_GNI_BY_DONOR_YEAR.items()
    ]
    return Frame.build(role_keys=["reporter"], rows=rows)


def sparse_coverage_frame() -> Frame:
    return Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_RECEIVED,
                "recipient": recipient,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (recipient, year), value in _ODA_RECEIVED_BY_RECIPIENT_YEAR.items()
        ],
    )


def unit_partially_declared_frame() -> Frame:
    """One row leaves `unit` unbound, to exercise `filter`'s `category_match` narrowing exemption
    against a real `None` cell.
    """
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": donor,
                "time_period": "2022",
                "value": _ODA_DISBURSED_BY_DONOR_YEAR[donor, "2022"],
                **({"unit": _UNIT_USD} if donor != "dcid:FRA" else {}),
            }
            for donor in ("dcid:USA", "dcid:GBR", "dcid:FRA")
        ],
    )


def join_compatible_frame_pair() -> tuple[Frame, Frame]:
    donors_years = tuple(_GNI_BY_DONOR_YEAR)
    oda = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": donor,
                "time_period": year,
                "value": _ODA_DISBURSED_BY_DONOR_YEAR[donor, year],
                "unit": _UNIT_USD,
            }
            for donor, year in donors_years
        ],
    )
    gni = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_GNI,
                "reporter": donor,
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for (donor, year), value in _GNI_BY_DONOR_YEAR.items()
        ],
    )
    return oda, gni


# USD for both. Reported bilateral flows run over 2010 to 2024 and modelled imputed multilateral
# shares over 2011 to 2023.
_ODA_BILATERAL_FRA_GTM_BY_YEAR: dict[str, float] = {
    str(year): 4_000_000.0 + 250_000.0 * (year - 2010) for year in range(2010, 2025)
}
_ODA_IMPUTED_MULTILATERAL_FRA_GTM_BY_YEAR: dict[str, float] = {
    str(year): 1_500_000.0 + 100_000.0 * (year - 2011) for year in range(2011, 2024)
}


def two_source_sum_frame_pair() -> tuple[Frame, Frame]:
    bilateral = Frame.build(
        role_keys=["donor", "recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_BILATERAL,
                "donor": "dcid:FRA",
                "recipient": "dcid:GTM",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:OECD_CRS",
                "measurementMethod": "dcid:Reported",
            }
            for year, value in _ODA_BILATERAL_FRA_GTM_BY_YEAR.items()
        ],
    )
    imputed = Frame.build(
        role_keys=["donor", "recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_IMPUTED_MULTILATERAL,
                "donor": "dcid:FRA",
                "recipient": "dcid:GTM",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:ONE_ImputedMultilateral",
                "measurementMethod": "dcid:Modelled",
            }
            for year, value in _ODA_IMPUTED_MULTILATERAL_FRA_GTM_BY_YEAR.items()
        ],
    )
    return bilateral, imputed


def time_series_with_gap_year_frame() -> Frame:
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for year, value in _ODA_SINGLE_REPORTER_TIME_SERIES.items()
        ],
    )


def unit_disjoint_by_reporter_frame() -> Frame:
    """Each reporter is unit-homogeneous, so narrowing to one resolves although the frame is
    heterogeneous.
    """
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
            }
            for year, value in (("2020", 44_170_000_000.0), ("2021", 47_805_000_000.0))
        ]
        + [
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:GBR",
                "time_period": year,
                "value": value,
                "unit": _UNIT_PERCENT,
            }
            for year, value in (("2020", 0.0070), ("2021", 0.0050))
        ],
    )


def unit_disjoint_facet_leak_frame() -> Frame:
    """Like `unit_disjoint_by_reporter_frame`, with `measurementMethod` differing too. Pinning the
    unit must exclude GBR before any facet selection sees M2.
    """
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "measurementMethod": "dcid:M1",
            }
            for year, value in (("2021", 47_805_000_000.0), ("2022", 55_303_000_000.0))
        ]
        + [
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:GBR",
                "time_period": year,
                "value": value,
                "unit": _UNIT_PERCENT,
                "measurementMethod": "dcid:M2",
            }
            for year, value in (("2021", 0.0055), ("2022", 0.0051))
        ],
    )


def facet_disjoint_by_reporter_frame() -> Frame:
    """Same `unit`, different `provenance` per reporter. Each side resolves alone, so a two-sided
    verb must refuse the pairing itself.
    """
    return Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:P1",
            }
            for year, value in (("2021", 47_805_000_000.0), ("2022", 55_303_000_000.0))
        ]
        + [
            {
                "stat_var": _STAT_VAR_ODA_DISBURSED,
                "reporter": "dcid:GBR",
                "time_period": year,
                "value": value,
                "unit": _UNIT_USD,
                "provenance": "dcid:P2",
            }
            for year, value in (("2021", 15_688_000_000.0), ("2022", 15_694_000_000.0))
        ],
    )


def unit_and_unitless_row_frame() -> Frame:
    """One row leaves `unit` unbound, which an unpinned computation excludes as a pinned one does."""
    return Frame.build(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": _STAT_VAR_ODA_RECEIVED,
                "recipient": "dcid:KEN",
                "time_period": "2023",
                "value": 100.0,
                "unit": _UNIT_USD,
            },
            {
                "stat_var": _STAT_VAR_ODA_RECEIVED,
                "recipient": "dcid:ETH",
                "time_period": "2023",
                "value": 5.0,
            },
        ],
    )
