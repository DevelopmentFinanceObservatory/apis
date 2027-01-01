"""Departure text: one or two short sentences per way a part's answer differs from its
request, in the form "You asked for X. This shows Y." Every text but `modelled_values`,
which states a fact about the values, and `entity_unavailable` on a group, whose
`group_read_as_members` departure states the ask, is in the second person.

`departures_from_facts` turns a part's `DepartureFact`s into its `Departure`s. A part that
does not show any data (a no-data answer) gets text that claims nothing is shown: "This checked
..." or "This check left it out." in place of "This shows ...".

Use the query's wording (`DepartureFact.asked`), with these
exceptions. An operation is named by its verb ("a share") and a breakdown by the role noun
of the answer's flow family ("a breakdown by creditor"), since their recorded wording is a
fragment of the question ("share of ODA going to Kenya out of"). A price basis is stated
without its leading preposition ("constant 2022 dollars" for "in constant 2022 dollars").
A measure phrase the answer does not apply is the user's words and is quoted
("You asked for "gross"."). `Departure.asked` keeps the recorded wording in every case.

A fact missing a value its code's text states raises `ValueError`. Every constructor in
`dfo_apis.search.retrieval.units.departures` sets them.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypedDict

from dfo_apis.search.models.parts.departure import (
    UNIT_REF,
    Departure,
    SideTotal,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    SentenceToken,
)
from dfo_apis.search.models.terms.vocab import (
    DepartureCode,
    OperationVerb,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact, ordered_facts
from dfo_apis.search.render.phrases.labels import group_members_text, group_text, join_labels
from dfo_data_tools.indexes.code_index.model.types import PartyClass
from dfo_data_tools.indexes.code_index.views.donor_classes import private_donors_left_out
from dfo_data_tools.indexes.code_index.views.labels import HOW_PHRASE_LEADS_WITH_PREPOSITION
from dfo_data_tools.platform.vocabulary.columns import UNKNOWN_ROLE_NOUN, plural_noun
from dfo_data_tools.platform.vocabulary.roles import (
    GENERIC_ROLE_WORDING,
    FlowFamily,
    RoleAxis,
    role_wording,
)

_OPERATION_NOUNS: Final[Mapping[OperationVerb, tuple[str, str]]] = MappingProxyType(
    {
        "rank": ("a ranking", "rankings"),
        "aggregate": ("a total", "totals"),
        "growth": ("a growth rate", "growth rates"),
        "share_of": ("a share", "shares"),
        "explain": ("an explanation", "explanations"),
        "forecast": ("a forecast", "forecasts"),
        "report": ("a report", "reports"),
    }
)
"""Each operation verb as an article noun and its plural."""

type _TextWriter = Callable[[DepartureFact, FlowFamily | None, bool], str]
"""A departure code's text writer: the fact, the flow family of the part's answer, and
whether the part shows data."""


def departures_from_facts(
    facts: Iterable[DepartureFact], *, family: FlowFamily | None, shows_data: bool
) -> list[Departure]:
    """The part's `departures`: one per distinct fact, in `DEPARTURE_ORDER`, each with its
    text. `family` is the flow family of the part's answer, which names the roles a
    breakdown is over. `shows_data` is whether the part shows data, false on a no-data
    part."""
    return [
        Departure(
            code=fact.code,
            binding_ref=fact.binding_ref,
            asked=fact.asked,
            shown=fact.shown,
            text=departure_text(fact, family=family, shows_data=shows_data),
            by_conversion=True if fact.converted_years is not None else None,
            **_other_dataset(fact, shows_data=shows_data),
        )
        for fact in ordered_facts(facts)
    ]


def departure_text(fact: DepartureFact, *, family: FlowFamily | None, shows_data: bool) -> str:
    """The text a person reads for `fact` on a part that shows data (`shows_data`) or on
    one that shows none."""
    return _TEXT_BY_CODE[fact.code](fact, family, shows_data)


def no_data_limit_text(limits: Sequence[str]) -> str:
    """The departure of a no-data answer whose check covered only `limits`, the values
    the engine bound without the request naming them ("the education sector", "ODA"):
    "This check covered only the education sector and ODA."
    """
    if not limits:
        raise ValueError("a no-data limit names at least one value")
    return f"This check covered only {join_labels(list(limits))}."


class _OtherDataset(TypedDict, total=False):
    undated: str
    total: SideTotal | None


def _other_dataset(fact: DepartureFact, *, shows_data: bool) -> _OtherDataset:
    """What a departure holds for the engine where its text states a year of another dataset
    than the part's, as the year at which a side's total stops is the total's own: the text
    without the year, and the total. Empty where it states none."""
    if fact.limited_by != "whole_total" or (stop := _total_stop(fact)) is None:
        return {}
    text = _asked_years(fact) + _whole_total_years(fact, shows_data=shows_data, dated=False)
    if not fact.total or fact.over is None:
        return {"undated": text}
    total = SideTotal(role=fact.over, refs=sorted(fact.total), year=stop[1])
    return {"undated": text, "total": total}


def departure_tokens(texts: Sequence[str], *, after_text: bool) -> list[SentenceToken]:
    """Each departure sentence in ``texts`` as a ``departure``-segment text token, in
    order, with a space token before each one that follows text (``after_text`` for the
    first)."""
    tokens: list[SentenceToken] = []
    for position, text in enumerate(texts):
        if position or after_text:
            tokens.append(SentenceToken(kind="text", text=" ", segment="departure"))
        tokens.append(SentenceToken(kind="text", text=text, segment="departure"))
    return tokens


def _closest_match(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """The closest measure shown or checked. A part offering several readings in place of
    the measure asked (`DepartureFact.readings`) says each is available in the data. A door
    without query words for the measure (a resubmit, `asked` is `None`) states only the
    measure shown, or that the readings are the closest measures."""
    verb = "shows" if shows_data else "checked"
    if fact.asked is None:
        if fact.readings:
            return "These readings are the closest measures the data holds."
        if fact.shown is None:
            raise ValueError("closest_match with nothing asked needs the measure shown")
        return f"This {verb} {fact.shown}, the closest measure the data holds."
    asked = _asked(fact)
    if fact.readings:
        return f"You asked for {asked}. These readings are the closest measures the data holds."
    if fact.shown is None:
        return f"You asked for {asked}. This {verb} the closest measure the data holds."
    return f"You asked for {asked}. This {verb} {fact.shown}, the closest measure the data holds."


def _answer_unconfirmed(fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool) -> str:
    match fact.unconfirmed:
        case None:
            raise ValueError("answer_unconfirmed needs what the answer leaves unconfirmed")
        case "measure":
            return "This may not be the measure the question asks for."
        case "part":
            return "This may leave out part of what the question asks for."
        case kind:
            return f"This may leave out a {kind} the question names."


def _measure_not_applied(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """A price basis (the unit token's ref) is stated without its leading preposition. Any
    other dropped phrase is the user's words, quoted; one that asked to leave something
    out (`DepartureFact.left_out`) says the search did not apply it, or names the
    organisations the figure still includes (`DepartureFact.values`). With no words (`asked`
    `None`: a resubmit, or a value no name exists for) it names what was left out
    (`DepartureFact.values`), or with `shown` the measure the answer shows in place of the
    default's (`departures.measure_shown_instead`)."""
    if fact.binding_ref == UNIT_REF:
        if fact.shown is None:
            raise ValueError("a price basis departure needs the price basis shown")
        verb = "shows" if shows_data else "checked"
        return f"You asked for {_without_preposition(_asked(fact))}. This {verb} {fact.shown}."
    if fact.asked is None:
        if not fact.values:
            raise ValueError("measure_not_applied with nothing asked needs the values left out")
        values = join_labels(list(fact.values))
        if fact.shown is not None:
            verb = "shows" if shows_data else "checked"
            return f"This {verb} {fact.shown}, not {values}."
        if shows_data:
            return f"This shows the measure without {values}."
        return f"This check left out {values}."
    asked = f'You asked for "{_asked(fact)}".'
    if fact.left_out:
        if not fact.values:
            return f"{asked} The search did not apply it."
        includes = "still includes" if fact.counted else "can still include"
        return f"{asked} The figure {includes} {join_labels(list(fact.values))}."
    if shows_data:
        return f"{asked} This shows the measure without it."
    return f"{asked} This check left it out."


def _codes_summed(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """The children of a bound parent code the numbers add, by short name with their
    codes: `"These figures add type 3 disbursements and expenditure (transaction types 3
    and 4)."` For one child, name it as the sole child with values and name the absent child
    the parent would normally imply (`DepartureFact.absent`): `"These figures are
    expenditure (transaction type 4) alone, with no type 3 disbursements."` A check that
    does not show any data names what it covered."""
    if not fact.summed:
        raise ValueError("codes_summed needs the codes the figures add")
    names = join_labels([code.name for code in fact.summed])
    numbers = [code.code for code in fact.summed if code.code is not None]
    noun = fact.code_noun or "code"
    codes = ""
    if len(numbers) == len(fact.summed):
        nouns = noun if len(numbers) == 1 else plural_noun(noun)
        codes = f" ({nouns} {join_labels(numbers)})"
    if not shows_data:
        return f"This check covered {names}{codes}."
    if len(fact.summed) > 1:
        return f"These figures add {names}{codes}."
    absent = f", with no {fact.absent.name}" if fact.absent is not None else ""
    return f"These figures are {names}{codes} alone{absent}."


def _without_preposition(phrase: str) -> str:
    """`phrase` without one leading preposition ("in constant 2022 dollars")."""
    first, _, rest = phrase.partition(" ")
    return rest if rest and first.lower() in HOW_PHRASE_LEADS_WITH_PREPOSITION else phrase


def _operation_not_applied(
    fact: DepartureFact, _family: FlowFamily | None, shows_data: bool
) -> str:
    if fact.verb is None:
        raise ValueError("operation_not_applied needs the operation's verb")
    noun, plural = _OPERATION_NOUNS[fact.verb]
    if not shows_data:
        return f"You asked for {noun}. Search does not compute {plural}."
    return (
        f"You asked for {noun}. This shows the amounts behind it, "
        f"because Search does not compute {plural}."
    )


def _breakdown_not_applied(fact: DepartureFact, family: FlowFamily | None, shows_data: bool) -> str:
    if fact.over is None:
        raise ValueError("breakdown_not_applied needs the flow axis it is over")
    if fact.places is not None:
        return _givers_not_marked(fact, shows_data)
    noun = role_wording(family).noun(fact.over).singular
    total = "This is the total" if shows_data else "This checked the total"
    # A fact that names no slot has no edit that gives the breakdown.
    offer = f"; name a {noun} to see one" if fact.binding_ref is not None else ""
    return f"You asked for a breakdown by {noun}. {total}{offer}."


def givers_not_marked_text(fact: DepartureFact) -> str:
    """What the answer's series does not record of the donors or creditors `fact` was asked
    for."""
    return f"You asked for {fact.asked}. This data doesn't mark which places are {fact.asked}."


def _givers_not_marked(fact: DepartureFact, shows_data: bool) -> str:
    """`givers_not_marked_text`, and what the figures cover. An answer whose question names no
    place states its places in its assumptions ("Assumed: every country with data." or "every
    place"), so here it says nothing of them, and an asker who named donors is offered a group to
    name."""
    text = givers_not_marked_text(fact)
    if fact.places != "none":
        figures = "The figures cover" if shows_data else "The check covers"
        noun = "place" if fact.places == "one" else "places"
        return f"{text} {figures} the {noun} in the question."
    if fact.asked == "donors":
        text += ' For donors alone, name a group such as "DAC countries".'
    return text


def _set_text(size: int, group: EntityGroup, noun: str | None) -> str:
    """Count the members of a set asked for (`labels.group_text`), a party read through its
    agencies by their `noun`: "the 7 United States agencies"."""
    if noun is None:
        return group_text(size, group)
    return f"the {size} {group.label} {noun if size == 1 else plural_noun(noun)}"


def _entity_unavailable(fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool) -> str:
    """The entities the data has no values for, by name. On a role the request named as
    a group, a count of the group as the heading names it (`labels.group_text`), since the
    request named none of its members. The group's `group_read_as_members` departure
    states the ask, so this one does not repeat it. On a role that binds the members of
    sets the request named beside other places (`DepartureFact.sets`), the places named
    one by one are named and each set's members are counted. When no place is named, the
    sentence opens with the sets asked for. On a `latest` request it names the latest
    period the answer serves (`_latest_period`). Sources that report values for the entities
    but that Search does not read (`DepartureFact.sources`) close it."""
    # The closing sentence's pronoun counts places, and a place named one by one can also
    # be counted under its set.
    unserved = len({*fact.entities, *(e for members in fact.sets for e in members.entities)})
    if not unserved:
        raise ValueError("entity_unavailable needs the entities the data holds no values for")
    period = _latest_period(fact.latest_years)
    pronoun = "it" if unserved == 1 else "them"
    sentences: list[str] = []
    if fact.group is not None and fact.group_size is not None:
        group = EntityGroup(ref=fact.group_dcid, label=fact.group)
        members = _set_text(fact.group_size, group, fact.party_noun)
        sentences.append(f"The data holds no values{period} for {len(fact.entities)} of {members}.")
    elif fact.entities and fact.unasked:
        named = join_labels(list(fact.entities))
        sentences.append(f"The data holds no values for {named}{period}.")
    elif fact.entities:
        named = "it" if len(fact.entities) == 1 else "them"
        sentences.append(
            f"You asked for {join_labels(list(fact.entities))}. "
            f"The data holds no values for {named}{period}."
        )
    if fact.sets:
        counts = [
            f"{len(members.entities)} of "
            + _set_text(
                members.size, EntityGroup(ref=members.dcid, label=members.label), members.noun
            )
            for members in fact.sets
        ]
        if not fact.entities and fact.asked is not None:
            sentences.append(f"You asked for {join_labels([m.asked for m in fact.sets])}.")
        sentences.append(f"The data holds no values{period} for {join_labels(counts)}.")
    text = " ".join(sentences)
    if not fact.sources:
        return text
    holds = "holds" if len(fact.sources) == 1 else "hold"
    return (
        f"{text} Search does not read {join_labels(list(fact.sources))}, "
        f"which {holds} values for {pronoun}."
    )


def _member_unavailable(fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool) -> str:
    """The variables a reading's one group leaves out, by name. A group is one source, unit
    and method, so the text says the source read (`shown`) has no values for them under
    the unit and method read, naming the unit if present (`DepartureFact.unit`). Naming
    the source ties the text to its reading on a part showing several. It names
    what the reading reads and does not give any reason for the choice."""
    if not fact.members:
        raise ValueError("member_unavailable needs the variables the answer leaves out")
    one = len(fact.members) == 1
    unit = f" ({fact.unit})" if fact.unit else ""
    named = join_labels(list(fact.members))
    if fact.unasked:
        if fact.shown:
            return f"{fact.shown} holds no values for {named} under the unit and method read{unit}."
        verb = "holds" if one else "hold"
        return f"{named} {verb} no values under the source, unit and method read{unit}."
    if fact.shown:
        held = f"{fact.shown} holds no values for {'it' if one else 'them'} under the unit and method read"
    else:
        held = (
            f"{'It holds' if one else 'They hold'} no values under the source, unit and method read"
        )
    return f"You asked for {named}. {held}{unit}."


def _latest_period(years: tuple[int, int] | None) -> str:
    """The phrase naming a latest period, with its leading space: "in 2024" for one year,
    "in the latest period" for a span (observation groups whose latest points fall in
    different years), and nothing without one."""
    if years is None:
        return ""
    first, last = years
    return f" in {last}" if first == last else " in the latest period"


def _year_unavailable(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """The years asked against the years with data. An answer that does not show any years
    (a no-data part, or `shown` is `None`) states the available years. With no query words
    for the years (a resubmit, `asked` is `None`), state only the available and served years.
    For a unit conversion that covers fewer years than the source data, name the table
    that leaves the rest out (`_conversion_years`). A span counted back
    from now that shows fewer years than requested explains that an earlier start would
    choose a different reading (`_passed_over_years`). Name entities whose rows lack
    deflators (`_omitted_years`). If the answer lists members because their total has no
    data in the requested years, explain the total's available years (`_whole_total_years`)."""
    if fact.omitted_years or fact.omitted_unnamed or fact.omission_undecided:
        return _omitted_years(fact)
    lead = _asked_years(fact)
    if fact.covered_years:
        return lead + _scope_years(fact)
    if fact.limited_by == "whole_total":
        return lead + _whole_total_years(fact, shows_data=shows_data)
    if fact.limited_by == "passed_over":
        return lead + _passed_over_years(fact)
    if fact.limited_by is not None:
        return lead + _conversion_years(fact)
    if fact.requested_years is None:
        raise ValueError("year_unavailable needs the requested years")
    shown = fact.shown if shows_data else None
    if fact.data_years is None:
        if shown is not None:
            raise ValueError("year_unavailable showing years needs the data's years")
        return f"{lead}The data holds no values for {_those_years(fact)}."
    first, last = fact.data_years
    span = str(first) if first == last else f"{first} to {last}"
    start, end = fact.requested_years
    years = [year for year in fact.requested_years if year is not None]
    after = any(year > last for year in years)
    before = any(year < first for year in years)
    if shown is None:
        if (start is not None and start > last) or (end is not None and end < first):
            return f"{lead}The data covers only {span}."
        return f"{lead}The data covers {span} but holds no values for {_those_years(fact)}."
    if after and before:
        return f"{lead}The data covers only {span}."
    bound = f"ends in {last}" if after else f"starts in {first}"
    return f"{lead}The data {bound}, so this shows {shown}."


def _passed_over_years(fact: DepartureFact) -> str:
    """The years a span counted back from now shows where an earlier start would read
    a different reading (`DepartureFact.limited_by` `passed_over`), naming the year the data
    ends in when it is stale (`data_years`)."""
    if fact.shown is None:
        raise ValueError("year_unavailable on a shortened span needs the years shown")
    newest = (
        "The series shown holds nothing newer"
        if fact.data_years is None
        else f"The data ends in {fact.data_years[1]}"
    )
    return f"{newest}, and earlier years would read a different series, so this shows {fact.shown}."


_CONVERSION_TABLES: Final[Mapping[str, str]] = MappingProxyType(
    {"exchange_rates": "Exchange rates", "deflators": "Deflators"}
)


def _conversion_years(fact: DepartureFact) -> str:
    """ "Exchange rates start in 1980, so this shows 1980 to 2024.": the table that leaves
    out the data's other years, and where its years stop."""
    if (
        fact.limited_by is None
        or fact.converted_years is None
        or fact.data_years is None
        or fact.shown is None
    ):
        raise ValueError("year_unavailable on a conversion needs its years and those shown")
    first, last = fact.converted_years
    data_first, data_last = fact.data_years
    table = _CONVERSION_TABLES[fact.limited_by]
    if first > data_first and last < data_last:
        bound = f"cover only {first} to {last}"
    elif first > data_first:
        bound = f"start in {first}"
    else:
        bound = f"end in {last}"
    return f"{table} {bound}, so this shows {fact.shown}."


def _asked_years(fact: DepartureFact) -> str:
    """The sentence repeating the years the request's words ask for, empty without any."""
    return f"You asked for {_asked(fact)}. " if fact.asked is not None else ""


def _total_stop(fact: DepartureFact) -> tuple[Literal["ends", "starts"], int] | None:
    """Whether the total of `fact` ends before the years asked or starts after them, and the
    year it does. None where they fall in a gap of its years."""
    if fact.data_years is None or fact.requested_years is None:
        raise ValueError("year_unavailable on a side's total needs both spans")
    first, last = fact.data_years
    start, end = fact.requested_years
    if start is not None and start > last:
        return "ends", last
    if end is not None and end < first:
        return "starts", first
    return None


def _whole_total_years(fact: DepartureFact, *, shows_data: bool, dated: bool = True) -> str:
    """The sentence saying where the years of the total the side would read stop, on the
    side of the years asked, and that the answer reads the side's members in its place:
    `"The source's total for every official donor ends in 2024, so this covers each donor
    with data."` The total has its span's first and last years and none of the years
    asked, so those fall after its span, before it, or inside it where the total skips
    years: `"... holds no figure for that year, so ..."`. Where the members' data misses
    some of the years asked too (`departures.merged_year_facts`), it adds the years the
    answer shows: `"..., so this covers each donor with data and shows 2025"`. Not `dated`,
    it leaves out the total's year: `"... ends earlier, so ..."`."""
    if fact.over is None:
        raise ValueError("year_unavailable on a side's total needs the side")
    stop = _total_stop(fact)
    if stop is None:
        bound = f"holds no figure for {_those_years(fact)}"
    elif dated:
        bound = f"{stop[0]} in {stop[1]}"
    else:
        bound = "ends earlier" if stop[0] == "ends" else "starts later"
    every = whole_population_text(fact.over, fact.whole_of)
    noun = WHOLE_MEMBER_NOUNS.get(fact.over, "member")
    shown = f" and shows {fact.shown}" if shows_data and fact.shown is not None else ""
    return f"The source's total for {every} {bound}, so this covers each {noun} with data{shown}."


_SCOPE_LIMITS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "imputed_multilateral": "Imputed multilateral aid covers",
        "published_total": "The published totals counting that scope cover",
    }
)


def _scope_years(fact: DepartureFact) -> str:
    """The sentence for a scope option the request's words asked for ("Imputed multilateral
    aid covers only 2011 to 2024, so this shows those years."). It names what leaves out the
    other years, the runs of years the option covers, and the run the answer shows."""
    if fact.shown is None:
        raise ValueError("year_unavailable on a scope option needs the years shown")
    runs = [str(a) if a == b else f"{a} to {b}" for a, b in fact.covered_years]
    covered = runs[0] if len(runs) == 1 else f"{', '.join(runs[:-1])} and {runs[-1]}"
    subject = _SCOPE_LIMITS.get(fact.limited_by or "", "That scope covers")
    shown = "those years" if runs == [fact.shown] else fact.shown
    return f"{subject} only {covered}, so this shows {shown}."


_MAX_OMITTED_NAMED: Final = 3
"""The most entities a deflator omission names before it counts the rest."""


def _omitted_years(fact: DepartureFact) -> str:
    """ "Constant prices leave out Taiwan before 2023, Azerbaijan before 2022, and Cyprus
    before 2018, which the price deflators do not cover.": the first entities the fact
    names, each with the years it loses, then a count of the rest, those it has no name
    for included. With no name, "some years of 2 entities"; for a conversion the tables
    cannot read, "Constant prices may leave out years the price deflators do not cover."."""
    if fact.omission_undecided:
        return "Constant prices may leave out years the price deflators do not cover."
    named = [
        _entity_years(name, lost, kept)
        for name, lost, kept in fact.omitted_years[:_MAX_OMITTED_NAMED]
    ]
    rest = len(fact.omitted_years) - len(named) + fact.omitted_unnamed
    if not named:
        entities = "entity" if rest == 1 else "entities"
        return (
            f"Constant prices leave out some years of {rest} {entities}, which the price "
            "deflators do not cover."
        )
    if rest:
        named.append(f"{rest} {'other' if rest == 1 else 'others'}")
    return (
        f"Constant prices leave out {join_labels(named)}, which the price deflators do not cover."
    )


def _entity_years(name: str, lost: Sequence[int], kept: Sequence[int]) -> str:
    """ "Taiwan before 2023", "Taiwan after 2010", "Taiwan in 1995 to 1999 and 2003", or
    "Taiwan" when it does not keep any year."""
    if not kept:
        return name
    if max(lost) < min(kept):
        return f"{name} before {min(kept)}"
    if min(lost) > max(kept):
        return f"{name} after {max(kept)}"
    runs: list[list[int]] = []
    for year in sorted(lost):
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    spans = [str(first) if first == last else f"{first} to {last}" for first, last in runs]
    return f"{name} in {join_labels(spans)}"


def _those_years(fact: DepartureFact) -> str:
    """ "that year" for one requested year, else "those years". When no text names them
    first (`asked` is `None`), "the year requested" and "the years requested"."""
    assert fact.requested_years is not None
    start, end = fact.requested_years
    one = start is not None and start == end
    if fact.asked is None:
        return "the year requested" if one else "the years requested"
    return "that year" if one else "those years"


def _modelled_values(fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool) -> str:
    if fact.projected_years is not None:
        first, last = fact.projected_years
        years = str(first) if first == last else f"{first} to {last}"
        sources = " and ".join(fact.sources)
        projections = f"{sources} projections" if sources else "projections"
        return f"Values for {years} are {projections}."
    return (
        "Some of these values are modelled estimates."
        if fact.some_series
        else "These values are modelled estimates."
    )


def _group_read_as_members(
    fact: DepartureFact, _family: FlowFamily | None, shows_data: bool
) -> str:
    """The group asked for, read as its members, which a region group names as the places
    in it (`labels.group_members_text`), the residuals the answer counts beside them
    (`DepartureFact.included`), and the residuals its total counts that the members leave
    out (`DepartureFact.excluded`). Separate labels with semicolons because labels contain
    commas. A source may publish a total that differs from one built from its members
    (`DepartureFact.sum_differs`). A door without query words for the
    group (a resubmit, `asked` is `None`) states only the members shown, as the heading names
    them (`labels.group_text`)."""
    verb = "shows" if shows_data else "checked"
    left_out = (
        f", with what the data allocates to no single country: {'; '.join(fact.included)}"
        if fact.included
        else ""
    )
    left_out += (
        f", and {'leaves' if shows_data else 'left'} out what the data allocates to no single "
        f"country: "
        f"{'; '.join(fact.excluded)}"
        if fact.excluded
        else ""
    )
    if fact.sum_differs:
        left_out += (
            ", and the source publishes its own figure for the group, "
            "which can differ from one built from its members"
        )
    if fact.parties:
        return _closure_read(fact, verb)
    if fact.asked is not None:
        members = group_members_text(fact.group_dcid)
        return f"You asked for {_asked(fact)}. This {verb} {members}, each on its own{left_out}."
    if fact.group is None or fact.group_size is None:
        raise ValueError("group_read_as_members with nothing asked needs the group shown")
    group = EntityGroup(ref=fact.group_dcid, label=fact.group)
    members = group_text(fact.group_size, group)
    return f"This {verb} {members}, each on its own{left_out}."


CLOSURE_PARTIES_NAMED: Final = 3
"""The most parties a closure's `group_read_as_members` text names; past it, it counts them."""


def _closure_read(fact: DepartureFact, verb: str) -> str:
    """A group read through its `parentEntity` closure (`DepartureFact.parties`): the
    datasets record the country's aid by agency, so the answer shows its agencies. "You
    asked for the UK. IATI records its aid by agency, so this shows its agency: Foreign,
    Commonwealth and Development Office." Up to `CLOSURE_PARTIES_NAMED` parties are named
    after a colon without articles. For larger groups, give the count. A door without query words for
    the group names it by its label."""
    noun = fact.party_noun or UNKNOWN_ROLE_NOUN
    asked = _asked(fact) if fact.asked is not None else fact.group
    sources = join_labels(list(fact.sources)) or "The data"
    count = len(fact.parties)
    if count == 1:
        shown = f"its {noun}: {fact.parties[0]}"
    else:
        shown = f"its {count} {plural_noun(noun)}, each on its own"
        if count <= CLOSURE_PARTIES_NAMED:
            shown += f": {'; '.join(fact.parties)}"
    if fact.unasked:
        return f"{sources} records the aid of {asked} by {noun}, so this {verb} {shown}."
    return f"You asked for {asked}. {sources} records its aid by {noun}, so this {verb} {shown}."


WHOLE_MEMBER_NOUNS: Final[Mapping[RoleAxis, str]] = MappingProxyType(
    {"origin": "donor", "destination": "recipient"}
)
"""The `open_roles` word naming the members of each side a whole population is read on."""


def private_outside(
    axis: RoleAxis, whole_of: Collection[PartyClass], side_classes: Collection[PartyClass]
) -> bool:
    """Whether private providers in a dataset's provider side (`side_classes`) are
    outside a whole population covering the `whole_of` classes there."""
    return axis == "origin" and "private" in side_classes and "private" not in whole_of


def whole_population_text(axis: RoleAxis, whole_of: Collection[PartyClass]) -> str:
    """Name the members of a whole population covering `whole_of` classes on `axis`:
    `"every official donor"` for a provider side covering no private provider, else `"every donor"`
    or "every recipient"."""
    return f"every {_whole_member(axis, whole_of)}"


def all_population_text(axis: RoleAxis, whole_of: Collection[PartyClass]) -> str:
    """`whole_population_text` in the plural: `"all official donors"`, `"all donors"` or
    `"all recipients"`."""
    return f"all {_whole_member(axis, whole_of)}s"


def _whole_member(axis: RoleAxis, whole_of: Collection[PartyClass]) -> str:
    """One member of a whole population covering `whole_of` classes on `axis`: `"official
    donor"` for a provider side covering no private provider, else the side's noun."""
    noun = WHOLE_MEMBER_NOUNS.get(axis, "member")
    return f"official {noun}" if axis == "origin" and "private" not in whole_of else noun


def whole_residual_text(whole_of: Collection[PartyClass]) -> str:
    """The clause saying a whole population covering `whole_of` classes includes aid
    allocated to no country, empty when it covers no residual."""
    return ", which includes aid not allocated to a country" if "residual" in whole_of else ""


def _whole_total_read(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """Name the whole population (`DepartureFact.group`), its members, and the
    way back to the side's members. A request that named nothing on the side reads `"No donor was named, so this shows ..."`; one that named it (`"all donors"`) is asked in its words,
    and its way back replaces those words. A union of totals names each
    (`DepartureFact.entities`). A provider total that has no private provider says they are
    outside it if the dataset reports private providers on that side
    (`DepartureFact.side_classes`). For a total with residuals, state that it includes aid
    allocated to no country. The way back takes the door's form (`_members_way_back`)."""
    if fact.over is None or fact.group is None:
        raise ValueError("whole_total_read needs the side and the population it shows")
    noun = WHOLE_MEMBER_NOUNS.get(fact.over, "member")
    verb = "shows" if shows_data else "checked"
    if fact.entities:
        shown = " plus ".join(fact.entities)
    else:
        every = whole_population_text(fact.over, fact.whole_of)
        holds = whole_residual_text(fact.whole_of)
        outside = (
            " Private donors are outside it."
            if private_outside(fact.over, fact.whole_of, fact.side_classes)
            else ""
        )
        shown = f"{fact.group}, the source's total for {every}{holds}.{outside}"
    if not shown.endswith("."):
        shown += "."
    if fact.asked is not None:
        lead = f"You asked for {_asked(fact)}. This {verb}"
    elif fact.inferred:
        lead = f"No {noun} was named, so this {verb}"
    else:
        lead = f"This {verb}"
    return f"{lead} {shown}{_TO_LIST_EACH}{noun}, {_members_way_back(fact, noun)}."


_TO_LIST_EACH = " To list each "
_OPEN_ROLES = "search again with open_roles ["
_USE_THE_EDIT = "use the edit offered with this note"


def with_edit_way_back(text: str, *, offered: bool) -> str:
    """The `text` of a `whole_total_read` for a door whose answer offers an edit in place of
    `open_roles`: its last sentence names that edit, or is left out where none is `offered`. A way back in the question's words stays."""
    shown, _, way_back = text.rpartition(_TO_LIST_EACH)
    noun, _, does = way_back.partition(", ")
    if not shown or not does.startswith(_OPEN_ROLES):
        return text
    return f"{shown}{_TO_LIST_EACH}{noun}, {_USE_THE_EDIT}." if offered else shown


def _members_way_back(fact: DepartureFact, noun: str) -> str:
    """How the request lists each member of a side read whole, in its door's form: on a
    door that asks in the question's words (`members_in_words`), an each phrase, which the
    raw-text door reads as the breakdown under any verb
    (`role_text.every_member_breakdown_axis`), else `open_roles`. The each phrase takes the
    place of the request's words for the population, where it gave some, so "ODA from
    Germany to all recipients" becomes "ODA from Germany to each recipient". Otherwise
    "for each recipient" joins the question. `open_roles` replaces those words likewise."""
    if fact.members_in_words:
        if fact.asked is not None:
            return f'write "each {noun}" in place of "{_asked(fact)}"'
        return f'add "for each {noun}" to the question'
    instead = f" in place of {_asked(fact)}" if fact.asked is not None else ""
    return f"{_OPEN_ROLES}'{noun}']{instead}"


def _whole_total_unpublished(
    fact: DepartureFact, _family: FlowFamily | None, shows_data: bool
) -> str:
    """The whole population asked for, on a side the dataset (`DepartureFact.shown`)
    publishes no total of, which the answer leaves unnamed: it covers every party the
    dataset reports there, including private providers and aid allocated to no country if
    applicable (`DepartureFact.whole_of`). A no-data part states this for its closest match
    with data
    (`only_alternate_has_data`)."""
    if fact.over is None or fact.shown is None:
        raise ValueError("whole_total_unpublished needs the side and the dataset")
    noun = WHOLE_MEMBER_NOUNS.get(fact.over, "member")
    among = ", private donors among them" if "private" in fact.whole_of else ""
    holds = whole_residual_text(fact.whole_of)
    subject = "this" if shows_data else "the closest match"
    return (
        f"You asked for {_asked(fact)}. {fact.shown} publishes no total of every {noun}, so "
        f"{subject} covers every {noun} it holds with data{among}{holds}."
    )


def _official_donors_read(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """A provider side read as the official providers its dataset (`DepartureFact.shown`) reports,
    since ODA counts official finance: listed where the side is open, summed where it is not
    (`totalled`), in place of the request's words for a population containing private providers
    where it named one (`asked`). A private provider the request named (`named`) has no ODA
    there. The text counts the private providers the dataset leaves out (`group_size`) in the
    sentence Datasets' warning states (`dfo_data_tools.indexes.code_index.views.donor_classes.private_donors_left_out`), or
    says where their flows are, private development finance, when it has no count. A no-data
    part states this for its closest match with data."""
    if fact.shown is None:
        raise ValueError("official_donors_read needs the dataset")
    if fact.named:
        return (
            f"ODA counts official finance, so {fact.shown} has no ODA from '{fact.asked}': "
            "private donors' flows are private development finance."
        )
    subject = "This" if shows_data else "The closest match"
    action = "totals" if fact.totalled else "lists"
    asked = f" in place of '{fact.asked}'" if fact.asked is not None else ""
    lead = (
        f"{subject} {action} the official donors {fact.shown} reports{asked}, since ODA counts "
        "official finance."
    )
    if fact.group_size is None:
        return f"{lead} Private donors' flows are private development finance."
    return f"{lead} {private_donors_left_out(fact.group_size)}"


def _direction_discarded(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    if fact.over is None:
        raise ValueError("direction_discarded needs the flow axis the place was named on")
    # The answer's measure has no flow roles, so no family names them.
    noun = GENERIC_ROLE_WORDING.noun(fact.over)
    asked = _asked(fact)
    if not shows_data:
        return (
            f"You named {asked} as a {noun.singular}, but this measure has no "
            f"{noun.plural}, so this checked {asked} itself."
        )
    return (
        f"You named {asked} as a {noun.singular}. This measure has no "
        f"{noun.plural}, so this shows the place itself."
    )


def _direction_inferred(fact: DepartureFact, family: FlowFamily | None, _shows_data: bool) -> str:
    if fact.over is None:
        raise ValueError("direction_inferred needs the flow axis the place was read on")
    wording = role_wording(family)
    noun = wording.noun(fact.over)
    other = wording.noun("destination" if fact.over == "origin" else "origin")
    asked = _asked(fact)
    match fact.read_by:
        case "complement":
            reason = f"The question names the {other.singular}"
        case "operation":
            reason = f"The question looks across the {other.plural}"
        case "declaration":
            if fact.listed_by is None:
                raise ValueError("a declaration names the dataset that lists the place")
            reason = f"{fact.listed_by} lists {asked} among its providers"
        case _:
            reason = f"Only the data with {asked} as the {noun.singular} holds values"
    return (
        f"You named {asked} without a direction. {reason}, so this reads it as the {noun.singular}."
    )


def _organisation_read_as_source(
    fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool
) -> str:
    asked = _asked(fact)
    return (
        f"You named {asked} as a party to the flow. The data that best matches this question "
        f"does not list {asked} as a party to a flow, so this reads it as the source of the data."
    )


def _organisation_read_as_party(
    fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool
) -> str:
    asked = _asked(fact)
    match fact.party_reason:
        case "named_as_party":
            return (
                f"You named {asked} as a party to the flow. This reads {asked} as a party, not "
                "as the source of the data."
            )
        case "named_source":
            return (
                f"You named {asked}. {fact.shown} lists {asked} as a party to the flow, so this "
                f"reads {asked} as a party, not as the source of the data."
            )
        case "source_unresolved":
            return (
                f"You named {asked}. Its words name no single source of data, so this reads "
                f"{asked} as a party to the flow."
            )
        case "no_own_data":
            return (
                f"You named {asked}. None of the data it publishes measures this, so this reads "
                f"{asked} as a party to the flow."
            )
        case None:
            raise ValueError("organisation_read_as_party needs the reason for the reading")


def _core_contribution_read(
    fact: DepartureFact, _family: FlowFamily | None, shows_data: bool
) -> str:
    """The multilateral recipient the answer reads (`shown`), whose numbers are the provider's
    core contributions to it, worded by what it is (`recipient`): a multilateral
    organisation, the DAC's total over multilateral agencies, or the DAC's line for the
    agencies it does not name."""
    if fact.shown is None:
        raise ValueError("core_contribution_read needs the recipient the answer reads")
    figures = "these figures are" if shows_data else "its figures would be"
    match fact.recipient:
        case "party" | None:
            return (
                f"{fact.shown} is a multilateral organisation, so {figures} core "
                "contributions to it, counted in total ODA."
            )
        case "total":
            return (
                f"{fact.shown} is the DAC's total over multilateral agencies, so {figures} "
                "core contributions to them, counted in total ODA."
            )
        case "residual":
            return (
                f"{fact.shown} is the DAC's line for multilateral agencies it does not name, "
                f"so {figures} core contributions to them, counted in total ODA."
            )


def _dataset_defaulted(fact: DepartureFact, _family: FlowFamily | None, shows_data: bool) -> str:
    """The dataset the part reads by default (`defaulted_from`), the last year it
    publishes, and the dataset that answers in its place (`shown`)."""
    if not fact.shown or not fact.defaulted_from or fact.last_year is None:
        raise ValueError("dataset_defaulted needs both datasets and the default's last year")
    publishes = "publishes" if len(fact.defaulted_from) == 1 else "publish"
    verb = "shows" if shows_data else "checked"
    return (
        f"{join_labels(list(fact.defaulted_from))} {publishes} data up to {fact.last_year}, "
        f"so this {verb} {fact.shown}."
    )


def _scope_limited(fact: DepartureFact, _family: FlowFamily | None, _shows_data: bool) -> str:
    return no_data_limit_text(fact.limits)


def _asked(fact: DepartureFact) -> str:
    """What the request named, as it worded it."""
    if fact.asked is None:
        raise ValueError(f"{fact.code} needs what the request asked")
    return fact.asked.strip()


_TEXT_BY_CODE: Final[Mapping[DepartureCode, _TextWriter]] = MappingProxyType(
    {
        "closest_match": _closest_match,
        "measure_not_applied": _measure_not_applied,
        "answer_unconfirmed": _answer_unconfirmed,
        "codes_summed": _codes_summed,
        "operation_not_applied": _operation_not_applied,
        "breakdown_not_applied": _breakdown_not_applied,
        "entity_unavailable": _entity_unavailable,
        "member_unavailable": _member_unavailable,
        "year_unavailable": _year_unavailable,
        "modelled_values": _modelled_values,
        "group_read_as_members": _group_read_as_members,
        "whole_total_read": _whole_total_read,
        "whole_total_unpublished": _whole_total_unpublished,
        "official_donors_read": _official_donors_read,
        "direction_discarded": _direction_discarded,
        "organisation_read_as_source": _organisation_read_as_source,
        "direction_inferred": _direction_inferred,
        "organisation_read_as_party": _organisation_read_as_party,
        "core_contribution_read": _core_contribution_read,
        "dataset_defaulted": _dataset_defaulted,
        "scope_limited": _scope_limited,
    }
)
"""The text writer of each departure code."""
