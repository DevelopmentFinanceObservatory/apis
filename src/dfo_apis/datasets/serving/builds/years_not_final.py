"""The years of a version whose figures are not final.

A source can have reported a year in part, or project years after its newest actual one. The mint
judges both as the `held_back` runs of the version's coverage. A version states each run
(`stated_run`, `run_entry`), and one whose rows have years of a served run warns of those years
(`not_final_caution`). Figures converted with a projected exchange rate or deflator have a warning
of their own (`projected_prices_caution`). A calculation passes either on for the years it reads
(`of_years`).
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, cast

YEARS_NOT_FINAL = "years_not_final"
"""The warning of a version whose rows have partly reported or projected years."""

DEFLATOR_PROJECTED = "deflator_projected"
"""The warning of a version with figures converted at a projected exchange rate or deflator."""

_KINDS = {"partial": "partial_years", "projected": "projected_years"}
"""The param that has the years of each kind of run."""


def stated_run(run: Mapping[str, Any]) -> str:
    """A `held_back` run in the words of the contract: "2026 to 2033 (projected, served)"."""
    span = _span(run["start_year"], run["end_year"])
    return f"{span} ({run['kind']}{', served' if run.get('served') else ''})"


def stated_missing(*, series: int, start_year: int, end_year: int) -> str:
    """The series a latest year leaves out in the words of the contract: "1992 to 2023 (latest year
    of 675 series)"."""
    return f"{_span(start_year, end_year)} (latest year of {series} series)"


def _span(first: object, last: object) -> str:
    return str(first) if first == last else f"{first} to {last}"


def run_entry(run: Mapping[str, Any]) -> dict[str, Any]:
    """The `held_back_runs` entry of a `held_back` run."""
    return {
        "start_year": run["start_year"],
        "end_year": run["end_year"],
        "partial": run["kind"] == "partial",
        "served": run["served"],
        "source": run["source"],
        **{name: run[name] for name in ("source_name", "reported_share") if run.get(name)},
    }


def not_final_caution(
    runs: Iterable[Mapping[str, Any]], *, first: int | None, last: int | None
) -> dict[str, Any] | None:
    """The warning of a version whose rows go from the year `first` to `last`, for the years among
    them of the served `runs`. `None` where they have none."""
    if first is None or last is None:
        return None
    years: dict[str, set[int]] = {}
    for run in runs:
        if run["served"]:
            years.setdefault(_KINDS[run["kind"]], set()).update(
                range(max(first, run["start_year"]), min(last, run["end_year"]) + 1)
            )
    params = {name: sorted(years[name]) for name in _KINDS.values() if years.get(name)}
    return _caution(YEARS_NOT_FINAL, params) if params else None


def projected_prices_caution(
    trace: Mapping[str, object], *, years: Collection[int]
) -> dict[str, Any] | None:
    """The warning of a version some of whose figures a conversion of its `trace` priced at a
    projected rate or deflator, those of `years`. `None` where the trace counts none."""
    entries = cast("Sequence[Mapping[str, Any]]", trace.get("conversion") or ())
    projected = [entry["projected"] for entry in entries if entry["projected"]["count"]]
    if not projected:
        return None
    examples = sorted({each for entry in projected for each in entry["examples"]})[:10]
    counted = {"count": sum(entry["count"] for entry in projected), "examples": examples}
    caution = _caution(DEFLATOR_PROJECTED, {"years": sorted(years)})
    return {**caution, "params": counted | caution["params"]}


def of_years(caution: Mapping[str, Any], years: Collection[int]) -> Mapping[str, Any] | None:
    """`caution` of figures that are not final, for those of `years` alone, `None` where it has
    none of them. What it counts and quotes of the rows of the input is left out. Any other caution
    stays as it is, and so does one that states no years, as that of a version kept from `/api`."""
    if caution["code"] not in (YEARS_NOT_FINAL, DEFLATOR_PROJECTED):
        return caution
    names = (*_KINDS.values(), "years")
    params = caution.get("params", {})
    stated = {name: params[name] for name in names if name in params}
    if not stated:
        return caution
    kept = {
        name: found
        for name, held in stated.items()
        if (found := [year for year in held if year in years])
    }
    if not kept:
        return None
    # An input that is a calculation can say before the sentence which of its own inputs it is of.
    detail = caution["detail"].replace(_sentence(stated), _sentence(kept))
    return {**caution, "params": kept, "detail": detail}


def year_words(years: Iterable[int]) -> str:
    """`years`, in order, three or more in a row as a span: "2008, 2021 to 2023"."""
    words: list[str] = []
    for _, run in itertools.groupby(enumerate(years), key=lambda item: item[1] - item[0]):
        every = [year for _, year in run]
        words += [f"{every[0]} to {every[-1]}"] if len(every) > 2 else map(str, every)
    return ", ".join(words)


def _caution(code: str, params: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    return {"code": code, "severity": "warn", "detail": _sentence(params), "params": dict(params)}


def _sentence(params: Mapping[str, Sequence[int]]) -> str:
    """The sentence of a caution with the years `params`."""
    if "years" in params:
        return (
            "Some figures are converted with a projected exchange rate or price deflator: those "
            f"for {year_words(params['years'])}."
        )
    words = {"partial_years": "are partly reported", "projected_years": "are projections"}
    said = [f"those for {year_words(params[name])} {words[name]}" for name in params]
    return f"Some figures are not final: {', and '.join(said)}."


__all__ = [
    "DEFLATOR_PROJECTED",
    "YEARS_NOT_FINAL",
    "not_final_caution",
    "of_years",
    "projected_prices_caution",
    "run_entry",
    "stated_missing",
    "stated_run",
    "year_words",
]
