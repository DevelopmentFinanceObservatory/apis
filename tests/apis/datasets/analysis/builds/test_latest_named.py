"""The latest period a build counts from where a reader names the places, and where one side of a
step alone states a relative period."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.definition.lines import tree_lines
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.run.anchor import Newer, ResolvedPeriods
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.base_definitions import base_lines
from dfo_apis.datasets.analysis.builds.findings import (
    keys_left_out,
)
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from tests.apis.datasets.analysis.builds._inputs import no_store, warnings_of
from tests.apis.datasets.analysis.builds.test_tree import _A, _B, _Stored
from tests.apis.v2.support import schema_errors
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_VERSIONS = {"a": _A, "b": _B}
_TOP = {
    "as": "top",
    "op": "rank",
    "input": "a",
    "by": "value",
    "period": "latest",
    "order": "desc",
    "limit": 10,
}
_JOIN = {"as": "both", "op": "join", "input": "top", "of": "b", "by": ["place"]}
_KEEP = {
    "as": "kept",
    "op": "filter",
    "input": "a",
    "where": {"column": "place", "in": ["country/DEU", "country/FRA"]},
}

type _Years = Mapping[str, Sequence[int]]


def _frame(name: str, years: _Years | Frame) -> Frame:
    if isinstance(years, Frame):
        return years
    return Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": f"dcid:{name}",
                "observationAbout": f"country/{place}",
                "time_period": str(year),
                "value": float(year),
                "unit": "dcid:USDollar",
                "measurementMethod": None,
                "provenance": "dcid:dc/base/WorldDevelopmentIndicators",
            }
            for place, held in years.items()
            for year in held
        ],
    )


def _definition(name: str, places: Sequence[str] | None, *, role: str = "place") -> dict:
    stated = {"identity_version": 2, "measure": [name]}
    if places is None:
        return {**stated, "open_roles": [role]}
    if role == "provider":
        stated["open_roles"] = ["recipient"]
    return {**stated, "roles": {role: [f"country/{place}" for place in places]}}


def _evaluated(
    frames: Mapping[str, _Years | Frame],
    steps: Sequence[dict],
    *,
    listed: Mapping[str, Sequence[str] | None],
    asks: bool,
) -> tuple[dict, Evaluation]:
    """The definition and the evaluation of `steps` over the years each place has in each input of `frames`, whose
    definitions list the places `listed`, `None` for a role left open. `asks` is false for a recipe
    that says nothing of how a reader asked."""
    stored = {_VERSIONS[name].version_id: _frame(f"Value_{name}", frames[name]) for name in frames}
    definition = {
        "identity_version": 2,
        "inputs": {name: _VERSIONS[name].dataset_id for name in frames},
        "steps": list(steps),
    }
    lines = {
        name: base_lines(
            _definition(
                f"Value_{name}",
                listed[name],
                role="provider" if isinstance(frames[name], Frame) else "place",
            ),
            between_parties=lambda _: False,
        )
        for name in frames
    }
    source = _Stored(stored, load_index(INDEX_FIXTURE))
    if asks:
        reading = StoredVersions(
            stored_inputs=no_store(),
            reads={},
            enrichment=None,  # ty: ignore[invalid-argument-type]
            groupby_index=None,
        ).reading(definition, lines=lines)
        source.latest_asked = reading.latest_asked
    request = derived_request(definition, versions=_VERSIONS, lines=lines, counts_pairs=asks)
    return definition, compute_analysis(request, source=source).evaluation


def _latest(*frames_and_steps, **asked) -> ResolvedPeriods:
    """The latest period `_evaluated` finds."""
    resolved = _evaluated(*frames_and_steps, **asked)[1].resolved_periods
    assert resolved is not None
    return resolved


_LAPSED = {"KEN": (2015, 2023), "CHL": (1999, 2015), "KOR": (1999,)}


_TWO = {"FRA": (2021, 2022, 2023), "DEU": (2021, 2022)}
# Every other place of a group has 2023, and one stops in 2021.
_GROUP = {f"P{at:02}": (2021, 2023) for at in range(16)} | {"P16": (2021,)}


@pytest.mark.parametrize(
    ("frames", "listed", "steps", "before", "after", "left_out", "newer"),
    [
        pytest.param(
            {"a": _TWO},
            {"a": [*_TWO]},
            [_TOP],
            "2023",
            ("2022", "named1"),
            0,
            ("2023", "DEU"),
            id="two",
        ),
        pytest.param(
            {"a": _TWO}, {"a": None}, [_TOP], "2023", ("2023", "half1"), 1, None, id="open-role"
        ),
        pytest.param(
            {"a": {"KEN": (2021, 2022, 2024), "UGA": (2021, 2022), "TZA": (2022,)}},
            {"a": ["KEN", "UGA", "TZA"]},
            [_TOP],
            "2022",
            ("2022", "half1"),
            0,
            ("2024", "TZA", "UGA"),
            id="a-minority-has-a-newer-year",
        ),
        pytest.param(
            {
                "a": {"KEN": (2016, 2020, 2024), "UGA": (2016, 2020), "TZA": (2016, 2020)},
                "b": dict.fromkeys(("KEN", "UGA", "TZA"), (2016,)),
            },
            {"a": ["KEN", "UGA", "TZA"], "b": None},
            [_TOP, _JOIN],
            "2020",
            ("2016", "half1"),
            0,
            ("2020", "KEN", "TZA", "UGA"),
            id="years-back-count-from-the-year-of-half",
        ),
        pytest.param(
            {"a": _TWO},
            {"a": None},
            [_KEEP, {**_TOP, "input": "kept"}],
            "2023",
            ("2022", "named1"),
            0,
            ("2023", "DEU"),
            id="named-by-a-filter",
        ),
        pytest.param(
            {"a": _GROUP},
            {"a": [*_GROUP]},
            [_TOP],
            "2023",
            ("2023", "half1"),
            1,
            None,
            id="long-list",
        ),
        pytest.param(
            {"a": {"FRA": (2022, 2023), "ITA": (2022, 2023), "DEU": (2015,)}},
            {"a": ["FRA", "ITA", "DEU"]},
            [_TOP],
            "2023",
            ("2023", "half1"),
            1,
            None,
            id="no-year-in-common",
        ),
        pytest.param(
            {"a": {"FRA": (2017, 2018, 2023), "DEU": (2017, 2018)}},
            {"a": ["FRA", "DEU"]},
            [_TOP],
            "2023",
            ("2018", "named1"),
            0,
            ("2023", "DEU"),
            id="five-years-back",
        ),
        pytest.param(
            {"a": {"FRA": (2017, 2023), "DEU": (2017,)}},
            {"a": ["FRA", "DEU"]},
            [_TOP],
            "2023",
            ("2023", "half1"),
            1,
            None,
            id="six-years-back",
        ),
        pytest.param(
            {"a": _LAPSED},
            {"a": [*_LAPSED]},
            [_TOP],
            "2015",
            ("2023", "named1"),
            2,
            None,
            id="half-stopped-long-ago",
        ),
        pytest.param(
            {"a": {**_LAPSED, "UGA": (2022,), "TZA": (2022, 1999), "GHA": (1999,)}},
            {"a": [*_LAPSED, "UGA", "TZA", "GHA"]},
            [_TOP],
            "1999",
            ("1999", "half1"),
            2,
            None,
            id="no-recent-year-in-common",
        ),
        pytest.param(
            {
                "a": dict.fromkeys(("FRA", "DEU"), (2010, 2023)),
                "b": dict.fromkeys(("FRA", "DEU"), (2010,)),
            },
            {"a": None, "b": None},
            [_TOP, _JOIN],
            "2023",
            ("2023", "half1"),
            0,
            None,
            id="pairs-too-far-back",
        ),
        pytest.param(
            {
                "a": dict.fromkeys(("FRA", "DEU", "ITA"), (2021, 2022, 2023)),
                "b": {"FRA": (2021, 2022, 2023), "DEU": (2021, 2022), "ITA": (2021, 2022)},
            },
            {"a": None, "b": None},
            [_TOP, _JOIN],
            "2023",
            ("2022", "half1"),
            0,
            None,
            id="one-side-latest-counts-pairs",
        ),
        pytest.param(
            {
                "a": dict.fromkeys(("FRA", "DEU", "ITA"), (2021, 2022, 2023)),
                "b": {"FRA": (2021, 2022), "DEU": (2021, 2022), "ITA": (2021,)},
            },
            {"a": None, "b": ["FRA", "DEU", "ITA"]},
            [_TOP, _JOIN],
            "2023",
            ("2021", "named1"),
            0,
            ("2023", "DEU", "FRA", "ITA"),
            id="named-on-both-sides",
        ),
        pytest.param(
            {
                "a": dict.fromkeys(("FRA", "DEU"), (2022, 2023)),
                "b": {"FRA": (2010,), "DEU": (2011,)},
            },
            {"a": None, "b": None},
            [_TOP, _JOIN],
            "2023",
            ("2023", "half1"),
            0,
            None,
            id="no-pair-in-any-year",
        ),
    ],
)
def test_named_places_share_the_latest_year_and_a_group_keeps_the_year_half_have(
    frames, listed, steps, before, after, left_out, newer
):
    recipe = _latest(frames, steps, listed=listed, asks=False)
    build = _latest(frames, steps, listed=listed, asks=True)

    assert (recipe.period, recipe.rule) == (before, "half1")
    assert (build.period, build.rule) == after
    assert len(build.left_out) == left_out
    assert recipe.newer is None
    found = build.newer
    assert newer == (
        found and (found.period, *(key.removeprefix("country/") for (key,) in found.without))
    )


def test_steps_keep_the_places_a_definition_names():
    """A calculation stored over another reads the names through its lines."""
    lines = {
        "a": base_lines(_definition("Value_a", ["FRA", "DEU"]), between_parties=lambda _: False),
        "b": base_lines(_definition("Value_b", None), between_parties=lambda _: False),
    }

    found = tree_lines([_TOP, _JOIN, {**_JOIN, "as": "back", "input": "b", "of": "top"}], lines)

    assert {name: found[name].named for name in ("b", "top", "both", "back")} == {
        "b": frozenset(),
        "top": {"place"},
        "both": {"place"},
        "back": {"place"},
    }


def test_named_places_have_a_latest_year_where_no_year_is_held_by_half():
    thin = {"FRA": (2022, 2020), "DEU": (2020,), "KOR": (2005,), "ITA": (2004,), "ESP": (2003,)}

    with pytest.raises(AnalysisRefused):
        _latest({"a": thin}, [_TOP], listed={"a": [*thin]}, asks=False)
    build = _latest({"a": thin}, [_TOP], listed={"a": [*thin]}, asks=True)

    assert (build.period, build.rule) == ("2020", "named1")
    assert {each.coordinates["observationAbout"] for each in build.left_out} == {
        "country/KOR",
        "country/ITA",
        "country/ESP",
    }
    assert build.newer == Newer(period="2022", without=(("country/DEU",),))
    with pytest.raises(AnalysisRefused):
        _latest({"a": thin}, [_TOP], listed={"a": None}, asks=True)


@pytest.mark.parametrize(
    "step",
    [
        _TOP,
        {
            "as": "kept",
            "op": "filter",
            "input": "a",
            "where": {"column": "period", "comparison": "=", "value": "latest"},
        },
    ],
    ids=["rank", "filter"],
)
def test_a_step_over_the_latest_year_names_who_it_leaves_out(step):
    definition, evaluation = _evaluated({"a": _LAPSED}, [step], listed={"a": [*_LAPSED]}, asks=True)

    [warning] = warnings_of(
        keys_left_out(evaluation, definition=definition),
        sides=Sides(definition["steps"], {}),
        fields={},
    )

    assert not schema_errors("Warning", warning)
    params = warning["params"]
    assert (params["kind"], params["count"]) == ("no_figure_in_period", 2)
    assert {each["id"] for each in params["members"]} == {"country/CHL", "country/KOR"}


@pytest.mark.parametrize(
    ("lacking", "words", "who"),
    [
        pytest.param(
            {"FRA": 7},
            "France, for 7 of 9 series, is left out",
            "those series have",
            id="many-of-one-donor",
        ),
        pytest.param({"FRA": 2}, "France with ", "they have", id="few-are-listed"),
        pytest.param({"FRA": 9}, "France is left out", "it has", id="all-of-one-donor"),
        pytest.param(
            {"FRA": 9, "HUN": 9}, "France and Hungary are left out", "they have", id="all-of-two"
        ),
        pytest.param(
            {"FRA": 7, "HUN": 9, "KOR": 1},
            "France, for 7 of 9 series, Hungary, for all 9 series, and Korea, for 1 of 9 series, "
            "are left out",
            "those series have",
            id="three-donors",
        ),
    ],
)
def test_who_had_no_aid_figure_in_the_latest_year_is_told_by_donor(lacking, words, who):
    """Which of the aid from France, Hungary and Korea to African countries was largest in
    the latest year? Each gives to nine countries, and an amount to no one country, which no ranking
    of countries counts."""
    roles = ("financingProvider", "financingRecipient")
    kinds = [f"{role}_party_kind" for role in roles]
    donors = {"FRA": "France", "HUN": "Hungary", "KOR": "Korea"}
    rows = [
        {
            "stat_var": "dcid:Value_a",
            "financingProvider": f"country/{donor}",
            "financingRecipient": f"country/R{at}",
            **dict(zip(kinds, ("party", "party" if at < 9 else "residual"), strict=True)),
            "time_period": "2015" if at < lacking.get(donor, 0) else "2023",
            "value": 1.0 + at,
            "unit": "dcid:USDollar",
            "measurementMethod": None,
            "provenance": "dcid:dc/base/WorldDevelopmentIndicators",
        }
        for donor in donors
        for at in range(10)
    ]
    frame = Frame.build(role_keys=[*roles, *kinds], rows=rows)
    definition, evaluation = _evaluated({"a": frame}, [_TOP], listed={"a": [*donors]}, asks=True)

    [warning] = warnings_of(
        keys_left_out(evaluation, definition=definition),
        sides=Sides(definition["steps"], {}),
        fields={f"country/{code}": {"label": name} for code, name in donors.items()},
    )

    assert warning["detail"].startswith(words)
    assert f"because {who} no figure for the years ranked" in warning["detail"]
    assert warning["params"]["count"] == sum(lacking.values())
