"""The cautions a derived version passes on from the versions it reads.

A caution of an input's facts holds for a calculation over that input as well, so the
calculation's facts state it with the names of the inputs it comes from (`passed_on`). The facts of
an input that is itself a calculation already state what it passed on, so a caution reaches every
calculation above it.

A caution about members holds for the rows a calculation reads. A `filter` that names members, or
keeps a level of place, before any step reads the others leaves the rest out (`readings`), so a caution about only those is
left out too. A caution of wrong figures, or of figures that are not final, passes on with the years
that the calculation reads.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import PARTY_WORDS, Lines
from dfo_apis.datasets.analysis.builds.measure_changes import MEASURES_MIXED
from dfo_apis.datasets.analysis.builds.reader_words import DATA, Sides, listed, sentence
from dfo_apis.datasets.analysis.builds.tree import place_level_columns
from dfo_apis.datasets.serving.builds import wrong_figures, years_not_final
from dfo_apis.datasets.serving.builds.facts import (
    CODES_WITHOUT_DATA,
    COUNTRIES_WITH_DATA,
    FIGURES_KNOWN_WRONG,
    PLACES_WITHOUT_DATA,
    SERIES_WITHOUT_DATA,
    YEARS_WITHOUT_DATA,
)
from dfo_apis.datasets.serving.builds.wrong_figures import FIGURES_DIFFER
from dfo_apis.datasets.shared_amounts import AMOUNTS_OVERLAP
from dfo_apis.datasets.wire.warnings import (
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_COMBINED,
    REPORTERS_SUMMED,
)
from dfo_apis.stores.database.stored_facts import Caution, FindingFacts

type Warned = Mapping[str, Any]
"""A warning. Its `code`, `params` and `inputs` say what holds, and its `detail` is quoted alone."""
type Named = Mapping[str, frozenset[str]]
"""The members a reading is of, by column. A column it lacks is read whole."""

_BELOW_SCOPE = "coverage_below_scope"
_OF_PLACES = (PLACES_WITHOUT_DATA, FIGURES_KNOWN_WRONG)
"""The reasons whose caution names places."""
_LABELS_UNREAD = "enrichment_unavailable"
"""The one caution about a version's files alone: some of its labels are missing."""


def readings(
    definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> dict[str, list[dict[str, frozenset[str]]]]:
    """How the canonical `definition` reads each of its inputs, whose lines are `lines`: for every
    path from an input to the last step, the members its filters leave of each column. A filter
    counts where no step under it reads the other members, as a rank or a sum of them does."""
    steps = {step["as"]: step for step in definition["steps"]}
    over = line_rules.tree_lines(definition["steps"], lines)
    found: dict[str, list[dict[str, frozenset[str]]]] = {name: [] for name in definition["inputs"]}

    def read(name: str, named: dict[str, frozenset[str]]) -> None:
        if name not in steps:
            found[name].append(named)
            return
        step = steps[name]
        match step["op"]:
            case "filter":
                where = step["where"]
                if "in" in where:
                    column, members = where["column"], frozenset(where["in"])
                    named = {**named, column: members & named.get(column, members)}
            case "rank":
                named = _only(named, step.get("partition_by", ()))
            case "aggregate":
                words = [item for item in line_rules.by_items(step) if isinstance(item, str)]
                named = _only(named, words)
            case "share" | "compare" | "join":
                pairs = (
                    line_rules.compare_pairs(step, over)
                    if step["op"] == "compare"
                    else line_rules.pairs_of(step.get("by"))
                )
                named = _only(named, pairs)
                pooled = step["op"] == "share" and step.get("match") != "keyed"
                read(step["of"], {} if pooled else {pairs[word]: named[word] for word in named})
        read(step["input"], named)

    read(definition["steps"][-1]["as"], {})
    return found


def _only(named: Named, words: Collection[str]) -> dict[str, frozenset[str]]:
    return {word: members for word, members in named.items() if word in words}


def passed_on(
    definition: Mapping[str, Any],
    *,
    lines: Mapping[str, Lines],
    cautions: Mapping[str, Sequence[Caution]],
    own: Sequence[Caution],
    steps_of: Callable[[str], Sequence[Mapping[str, Any]]],
    sides: Sides,
    several: Mapping[str, Collection[str]],
    at_level: Callable[[Collection[str], str], frozenset[str]],
    years: Mapping[str, Collection[int]],
) -> list[Caution]:
    """The `cautions` of each input of the canonical `definition` that hold for the rows it reads,
    each sentence once, with `inputs`, the names of the inputs that have it. `lines` are those of each input,
    `own` the cautions of the calculation itself, which none here repeats, and `steps_of` gives
    the steps of an input that is a calculation, and none for any other. `sides` words the inputs,
    `several` are the party columns each has several members of, and `at_level` gives those of some
    places that sit at a level of place. `years` are those read of each input (`years_read`), every
    year for one whose rows do not tell the years they come from."""
    read = readings(definition, lines)
    of_members = readings(_naming_members(definition, cautions, at_level=at_level), lines)
    found: dict[tuple[str, str | None], tuple[dict[str, Any], FindingFacts]] = {}
    noun = _noun(definition["steps"][-1])
    # The inputs of each caution, by the sentence it has, `None` for one worded from its reason,
    # and by whether the input passed it on and whether it is a calculation of two sides.
    of: dict[tuple[str, str | None, bool, bool], list[str]] = {}
    for name in sorted(cautions):
        steps = steps_of(name) if cautions[name] else ()
        paired = any("of" in step for step in steps)
        for caution in cautions[name]:
            for stated_there in _apart(caution.warning):
                if (each := _of_years(stated_there, years[name])) is None:
                    continue
                # A level of place names no members, so the data of all countries stays all of them.
                countries = each.get("params", {}).get("reasons") == [COUNTRIES_WITH_DATA]
                if not _holds(
                    each,
                    lines=lines[name],
                    read=(read if countries else of_members)[name],
                    steps=steps,
                    several=several.get(name, ()),
                ):
                    continue
                entry = {key: each[key] for key in each if key not in ("inputs", "detail")}
                if entry["code"] == AMOUNTS_OVERLAP and "params" in entry:
                    entry["params"] = _without_inputs(entry["params"])
                key = json.dumps(entry, sort_keys=True)
                stated = "inputs" in each
                worded = _worded(entry) and (not stated or sides.has_measure(name))
                detail = None if worded else each.get("detail")
                found.setdefault((key, detail), (entry, caution.finding))
                of.setdefault((key, detail, stated and not worded, paired), []).append(name)
    merged: dict[tuple[str, str], tuple[dict[str, Any], FindingFacts, list[str]]] = {}
    for (key, detail, stated, paired), names in of.items():
        entry, finding = found[key, detail]
        text = _detail(
            entry, names, detail=detail, noun=noun, sides=sides, stated=stated, paired=paired
        )
        merged.setdefault((key, text), (entry, finding, []))[-1].extend(names)
    codes = {each.warning["code"] for each in own} | {entry["code"] for entry, _ in found.values()}
    repeated = {what for each in own if (what := _what(each.warning)) is not None}
    return [
        Caution(
            {**entry, "detail": text, "inputs": sorted(set(names))},
            finding.model_copy(update={"passed_on": True}),
        )
        for (_, text), (entry, finding, names) in merged.items()
        if _what(entry) not in repeated
        # A value that adds reporters says already that the rows have several.
        and not (entry["code"] == REPORTERS_COMBINED and REPORTERS_SUMMED in codes)
    ]


def _of_years(caution: Warned, years: Collection[int]) -> Warned | None:
    """`caution` for the figures of `years` alone, `None` where it is about none of them."""
    kept = wrong_figures.of_years(caution, years)
    return None if kept is None else years_not_final.of_years(kept, years)


def _naming_members(
    definition: Mapping[str, Any],
    cautions: Mapping[str, Sequence[Caution]],
    *,
    at_level: Callable[[Collection[str], str], frozenset[str]],
) -> Mapping[str, Any]:
    """`definition` with each `filter` on a level of place as one that names, of the members that
    `cautions` are about, those at that level, and those whose level is not known."""
    if not place_level_columns(definition):
        return definition
    members = {
        member["id"]
        for each in cautions.values()
        for caution in each
        for listed_as in ("members", "places")
        for member in caution.warning.get("params", {}).get(listed_as, ())
    }

    unknown = {
        member["id"]
        for each in cautions.values()
        for caution in each
        if caution.warning.get("params", {}).get("kind") == "level_unknown"
        for member in caution.warning["params"].get("members", ())
    }

    def naming(step: Mapping[str, Any]) -> Mapping[str, Any]:
        where = step.get("where", {})
        if "place_level" not in where:
            return step
        kept = sorted(at_level(members, where["place_level"]) | unknown)
        return {**step, "where": {"column": where["column"], "in": kept}}

    return {**definition, "steps": [naming(step) for step in definition["steps"]]}


def _apart(caution: Warned) -> list[Warned]:
    """`caution`, or for a `coverage_below_scope` that states its reasons, one for each: a filter
    can clear one of them, and two inputs can have different ones."""
    reasons = caution.get("params", {}).get("reasons", ())
    # A sum that lacks codes states that alone, in a sentence of its own.
    if caution["code"] != _BELOW_SCOPE or not reasons or lacks_codes(caution):
        return [caution]
    named = {key: value for key, value in caution["params"].items() if key != "reasons"}
    return [
        {
            **caution,
            "params": {"reasons": [reason], **(named if reason in _OF_PLACES else {})},
        }
        for reason in reasons
    ]


def _holds(
    caution: Warned,
    *,
    lines: Lines,
    read: Sequence[Named],
    steps: Sequence[Mapping[str, Any]],
    several: Collection[str],
) -> bool:
    """Whether `caution`, of an input with `lines` and `steps`, holds for a calculation that reads
    it as `read`. `several` are the party columns the input has several members of."""
    if caution["code"] == _LABELS_UNREAD:
        return False
    if "inputs" in caution:
        # The steps of the input may have read the other members, or kept no column that names them.
        return True
    params = caution.get("params", {})
    if lacks_codes(caution) and not _by_party(steps, lines=lines, several=several):
        return True
    if params.get("reasons") == [COUNTRIES_WITH_DATA]:
        places = lines.names & {"place"} or lines.names & PARTY_WORDS
        if len(places) != 1:
            return True
        [column] = places
        return any(column not in named for named in read)
    unserved = caution["code"] in (_BELOW_SCOPE, FIGURES_DIFFER)
    members = {member["id"] for member in params.get("places" if unserved else "members", ())}
    # A role bound to one member has rows of it, so only a key column can lack a place.
    columns = lines.keys & PARTY_WORDS if unserved else lines.keys
    if not members or len(members) != params.get("count") or len(columns) != 1:
        return True
    if params.get("years") != params.get("years_present"):
        return True
    [column] = columns
    if any(named.get(column, members) & members for named in read):
        return True
    if unserved:
        return False
    last = steps[-1] if steps else None
    # The members a step before the last names can stand in a column the rows no longer have, and a
    # position or a share of a total was taken among the others.
    return last is None or params.get("step") != last["as"] or reads_others(last)


def lacks_codes(caution: Warned) -> bool:
    """Whether `caution` says that a sum lacks codes (`absent_codes`)."""
    return caution.get("params", {}).get("reasons") == [CODES_WITHOUT_DATA]


def _by_party(
    steps: Sequence[Mapping[str, Any]], *, lines: Lines, several: Collection[str]
) -> bool:
    """Whether the parties for which a calculation of `steps` lacks codes are those of its rows. One
    sum over rows of several parties names each of them, and two sums can name those of two
    columns. A position, or a place among the first, rests on the parties it was taken among."""
    sums = [step for step in steps if step["op"] == "aggregate"]
    if len(sums) > 1 or any("of" in step or reads_others(step) for step in steps):
        return False
    return lines.keys & PARTY_WORDS <= frozenset(several)


def reads_others(step: Mapping[str, Any]) -> bool:
    """Whether a row of `step` depends on the rows of other members."""
    return step["op"] == "rank" or (step["op"] == "share" and step.get("match") != "keyed")


def _what(warning: Warned) -> tuple[str, str] | None:
    """What `warning` is about, where a calculation and its input can state one and the same: that a
    value adds reporters, counts two places twice, mixes two measures, or lacks a code. Any other
    names steps of one definition."""
    match warning["code"]:
        case code if code == REPORTERS_SUMMED:
            return code, ""
        case code if code in (AMOUNTS_OVERLAP, PLACES_OR_DONORS_OVERLAP):
            # The two that overlap are the same in another year and under another name. A check that
            # could not be made names none, and each is stated with the input it is of. One series
            # pair can have a fault in the figures, the years and the share.
            params = warning.get("params", {})
            members = sorted({each["id"] for each in params.get("members", ())})
            return (code, json.dumps([params.get("check"), members])) if members else None
        case code if code == MEASURES_MIXED or lacks_codes(warning):
            return code, json.dumps(warning.get("params"), sort_keys=True)
    return None


def _without_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    """`params` less the names that only the definition they were written for has."""
    return {key: value for key, value in params.items() if key != "inputs"}


def _noun(step: Mapping[str, Any]) -> str:
    if step["op"] == "rank":
        return "ranking"
    return "total" if step.get("operation") == "sum" else "result"


def _worded(entry: Mapping[str, Any]) -> bool:
    """Whether `_detail` words `entry` from its one reason. The codes a sum lacks and the figures left
    out as wrong have a sentence of their own."""
    reasons = entry.get("params", {}).get("reasons")
    own = reasons in ([CODES_WITHOUT_DATA], [FIGURES_KNOWN_WRONG])
    return entry["code"] == _BELOW_SCOPE and bool(reasons) and not own


def _detail(
    entry: Mapping[str, Any],
    names: Sequence[str],
    *,
    detail: str | None,
    noun: str,
    sides: Sides,
    stated: bool,
    paired: bool,
) -> str:
    """The sentence of the caution `entry` of the inputs `names`: worded from its reason where it
    has no `detail` of its own. A `detail` that an input passed on in turn (`stated`), or that is of
    two measures, says which figures it is about, so it follows the input's place alone.
    The sides that the `detail` of a calculation of two sides (`paired`) names are its own."""
    data, one = sides.all_of(names)
    if detail is not None:
        if paired:
            behind = "the data used here" if data == DATA else data
            return f"In the calculation behind {behind}: {detail}"
        measured = all(map(sides.has_measure, names))
        if (stated and (data == DATA or measured)) or (
            entry["code"] == MEASURES_MIXED and measured
        ):
            return detail
        return f"In {'the data used here' if data == DATA else f'the figures of {data}'}: {detail}"
    has = "has" if one else "have"
    match entry.get("params", {}).get("reasons"):
        case [reason] if reason == COUNTRIES_WITH_DATA:
            return (
                f"The {noun} covers the countries with data, not all countries, because {data} "
                f"{has} no others."
            )
        case [reason] if reason == YEARS_WITHOUT_DATA:
            return sentence(f"{data} {has} figures for fewer years than were asked for.")
        case [reason] if reason == PLACES_WITHOUT_DATA:
            return sentence(f"{data} {has} no figures for {_places(entry['params'])}.")
        case [reason] if reason == SERIES_WITHOUT_DATA:
            return sentence(f"{data} {has} no figures for some of the series asked for.")
    return f"A caution applies to {data} ({entry['code']})."


def _places(params: Mapping[str, Any]) -> str:
    """The places of `params` in words, with their number where not all are listed."""
    labels = [place["label"] for place in params.get("places", ())]
    return listed(labels, total=params["count"]) if labels else "some of the places asked for"


__all__ = ["passed_on", "readings"]
