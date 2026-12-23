"""The Jev requests of a part's bind.

Each question reads the variable phrase and one thing beside it: a shape, a measure-axis
value, a slot value or a dropped phrase. Jev answers each over the request's state and that
question alone, and `jev_assemble` turns the answers into the bind output. The state has
the phrases and the query. Shapes appear only inside question text.

Question ids are positional: ``m|i`` names menu shape i, ``n|P|j`` value j of slot P's
union (`jev_menu.asked_values`), and ``unread|i|k`` word k of shape i's nominated words
(`BindRequest.nominated_words`), so a word's spelling never enters an id.

A bind whose answers draft values the phrase names on two or more slots of one shape asks a
second request over the same state (`span_questions`): which words name each such value,
``span|P|dcid``, and which name the measure, ``span|measure``.

Once the bind has bound values on the elected shape, the ``unread|`` questions on its words
the bind rated as unread are asked again over the shape as those values restrict it
(`restated_request`).

The house move after the election asks, alone, for each slot P the elected shape keys by
but the house table lacks. It asks whether the query requests a split by P in a way
that table cannot give (``split|P``) and whether it limits the measure to a value of P that
table cannot state (``narrow|P``), quoting the table and its reading of the query in the
question (`move_questions`, `phase_rank_bind._judge_move`). P is the slot's property dcid.
The ``split|P`` questions go out only where the query has a breakdown phrase that names
no flow party and no slot that table keys by (`phase_rank_bind._asks_unplaced_split`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from typesafe_sdk import ChoiceModel, JSONContent, NoulCriteria, NoulModel

from dfo_apis.search.binding.bind import stated_reading
from dfo_apis.search.binding.binders.jev.menu import (
    JevMenu,
    Prop,
    asked_values,
    describe,
    measure_values,
    prop_id,
)
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.qualifier_lookup import UNION_CONNECTIVES
from dfo_apis.search.runtime.clients.jev_client import JevQuestion

type JevRequest = tuple[dict[str, JSONContent], dict[str, JevQuestion]]
"""A request's state and its questions by id."""

_FORM_WORDS = "a per-person, per-area, percentage, share or ratio form, or the base it divides by"

UNREAD_PREFIX = "unread|"
SPLIT_PREFIX = "split|"
NARROW_PREFIX = "narrow|"
SPAN_MEASURE = "span|measure"
NONE = "none"
_MAX_SPAN_WORDS = 5
_CHOICE_CAP = 255
_WORD_RE = re.compile(r"[^\s\-/]+")


def bind_request(menu: JevMenu) -> JevRequest:
    """The bind request over `menu`: the variable phrase and, when the request has it, the
    query in the state, and every bind question. Without a query the request does not ask any
    ``electq`` and no ``mq|i``."""
    request = menu.request
    state: dict[str, JSONContent] = {"variable_phrase": request.variable}
    if request.query_text is not None:
        state["query"] = request.query_text
    return state, _bind_questions(menu, query=request.query_text is not None)


# This question asks whether the reading measures exactly what the nominated
# word names. A calibration run swaps
# these two to choose the wording on labelled pairs.
STATED_WORD_INSTRUCTIONS = (
    "Does the measure {measure} measure only what '{word}' names in `variable_phrase`, "
    "under any wording, value or synonym? Judge the word alone, whatever the rest of the "
    "phrase asks."
)
STATED_WORD_CRITERIA: NoulCriteria = {
    "true": "The measure measures what the word names, in the same or other words or "
    "through a value it is restricted to; or the word names the measure's form (a rate, "
    "share, count, index or average) or the people or things the measure is defined over; "
    "or the word only describes, restates or links what the measure counts.",
    "false": "The word names a narrower or a different thing than the measure counts, so "
    "the measure counts more than the word names, or something else.",
}


def restated_request(
    variable: str,
    shape: ShapeDraft,
    index: int,
    words: Sequence[str],
    *,
    bindings: Sequence[SlotBindingDraft],
    served: Sequence[str] = (),
) -> JevRequest:
    """The stated-word questions asked again once the bind has bound values: the variable
    phrase in the state, and one ``unread|index|k`` noul per word k of `words`, quoting menu
    shape `index` as the values `bindings` restrict it to, those its measure's definition
    fixes, and the `served` readings when their names differ from its label (`describe`)."""
    desc = describe(shape, bindings=bindings, definition=True, served=served)
    questions: dict[str, JevQuestion] = {
        unread_id(index, k): NoulModel(
            type="noul",
            instructions=STATED_WORD_INSTRUCTIONS.format(measure=desc, word=word),
            criteria=STATED_WORD_CRITERIA,
        )
        for k, word in enumerate(words)
    }
    return {"variable_phrase": variable}, questions


def unread_id(shape: int, word: int) -> str:
    """The ``unread|`` question id of word `word` of menu shape `shape`'s nominated
    words."""
    return f"{UNREAD_PREFIX}{shape}|{word}"


def _measures(desc: str) -> NoulModel:
    return {
        "type": "noul",
        "instructions": (
            f"Does the measure {desc}, or a part of it its slots select, measure the quantity "
            f"`variable_phrase` names? Ignore {_FORM_WORDS}, and ignore which dataset or "
            "source it comes from."
        ),
        "criteria": {
            "true": "It, or a part of it, measures the quantity the phrase names.",
            "false": "It measures a different quantity or a differently named indicator.",
        },
    }


def _bind_questions(menu: JevMenu, *, query: bool) -> dict[str, JevQuestion]:
    request = menu.request
    descs = [describe(s, m.fixed) for s, m in zip(request.shapes, menu.menus, strict=True)]
    q: dict[str, JevQuestion] = {}
    if descs:
        shapes = {f"Shape {i}": desc for i, desc in enumerate(descs)}
        q["elect"] = ChoiceModel(
            type="choice",
            instructions=(
                "Which measure best measures the quantity `variable_phrase` names, ignoring "
                "which dataset or source it comes from?"
            ),
            criteria=shapes,
        )
        if query:
            q["electq"] = ChoiceModel(
                type="choice",
                instructions=(
                    "`variable_phrase` is the measure the user asks for in `query`. Which "
                    "measure gives the user what they ask for?"
                ),
                criteria=shapes | {"none": "None of these measures what the user asks for."},
            )
    for i, desc in enumerate(descs):
        q[f"m|{i}"] = _measures(desc)
        if query:
            q[f"mq|{i}"] = NoulModel(
                type="noul",
                instructions=(
                    f"`variable_phrase` is the measure the user asks for in `query`. Would "
                    f"the measure {desc}, or a part of it its slots select, give the user "
                    f"what they ask for? Ignore {_FORM_WORDS}."
                ),
            )
        q[f"named|{i}"] = NoulModel(
            type="noul",
            instructions=(
                f"Does `variable_phrase` name the dataset or source the measure {desc} comes "
                "from, by its name or acronym (as 'CRS', 'DAC2a' or 'IDS')?"
            ),
        )
        words = request.nominated_words[i] if request.nominated_words else ()
        # The stated-word questions also quote what the measure's definition fixes, which the
        # menu's description leaves out.
        stated = describe(request.shapes[i], menu.menus[i].fixed, definition=True) if words else ""
        for k, word in enumerate(words):
            q[unread_id(i, k)] = NoulModel(
                type="noul",
                instructions=STATED_WORD_INSTRUCTIONS.format(measure=stated, word=word),
                criteria=STATED_WORD_CRITERIA,
            )
    for row in measure_values(request.shapes):
        also = f" (also called {', '.join(row.synonyms)})" if row.synonyms else ""
        meaning = f" It means: {row.definition}" if row.definition else ""
        q[f"mv|{row.dcid}"] = NoulModel(
            type="noul", instructions=f"Does `variable_phrase` name {row.label}{also}?{meaning}"
        )
    for r in menu.refused:
        q[f"mr|{r}"] = _measures(describe(request.refused[r].shape))

    for prop, (label, values) in menu.properties.items():
        if prop[0] == "source" or not values:
            continue
        pid = prop_id(prop)
        q[f"part|{pid}"] = NoulModel(
            type="noul",
            instructions=(
                f"Does `variable_phrase` ask for one particular {label}, narrower than the "
                "measure it names as a whole?"
            ),
            criteria={
                "true": f"It names a part, subgroup or category of {label} the measure could "
                "be split by, as 'agriculture GDP' names a sector or 'female literacy' a sex.",
                "false": f"Any {label} its words imply is what the measure itself covers in "
                "full, as 'GDP' implies all economic activities and 'life expectancy' implies "
                "at birth.",
            },
        )
        for j, value in enumerate(asked_values(menu, prop)):
            shown = menu.labels.get(value, value)
            q[f"n|{pid}|{j}"] = NoulModel(
                type="noul",
                instructions=(
                    f"Does `variable_phrase` narrow the measure to the {label} '{shown}'?"
                ),
                criteria={
                    "true": (
                        "The phrase names this value, a synonym of it, or a narrower term "
                        "that implies it (as 'neonatal' implies under one month old)."
                    ),
                    "false": (
                        "The phrase says nothing about it, or shares a word with it only "
                        "inside a term that means something else (as 'grant' in 'grant "
                        "equivalent')."
                    ),
                },
            )
        if len(values) >= 2:
            q[f"several|{pid}"] = NoulModel(
                type="noul",
                instructions=(
                    f"Does `variable_phrase` name two or more distinct kinds of {label} "
                    "together, as 'health and education' names two sectors?"
                ),
            )
        for k, phrase in enumerate(request.dropped_qualifier_phrases):
            q[f"all|{pid}|{k}"] = NoulModel(
                type="noul",
                instructions=(
                    f"Does the phrase '{phrase}' ask for every value of {label}, as 'across "
                    "all flows' or 'regardless of flow type' do?"
                ),
            )
    for s, qmenu in enumerate(menu.menus):
        for g, rows in enumerate(qmenu.groups):
            q[f"tie|{s}|{g}"] = ChoiceModel(
                type="choice",
                instructions="Which of these values does `variable_phrase` name?",
                criteria={r.code_dcid: r.label for r in rows},
            )
    return q


def move_questions(
    slots: Sequence[tuple[str, str]],
    *,
    field: str,
    context: Mapping[str, str],
    splits: bool = True,
) -> dict[str, JevQuestion]:
    """The ``split|P`` and ``narrow|P`` nouls on each slot of `slots`, a property dcid P and
    the noun naming it, over the state field `field`. ``split|P`` asks whether the text
    asks for a figure per value of P or a ranking of them ("by sector", "which sectors got
    the most") that the house rule's table cannot give (`split_question`), and
    ``narrow|P`` whether it limits the measure to a value or kind of P that table cannot
    state (`narrow_question`). Both quote the table and its reading of the query from
    `context` (`phase_rank_bind._house_move_context`). With `splits` false, where the
    query does not ask any breakdown that table lacks (`phase_rank_bind._asks_unplaced_split`),
    only the ``narrow|P`` nouls are asked."""
    questions: dict[str, JevQuestion] = {}
    for prop, label in slots:
        house_table = context.get("house_table", "the house rule's table")
        house_reading = context.get("house_reading", "no value")
        if splits:
            questions[f"{SPLIT_PREFIX}{prop}"] = split_question(
                label, field=field, house_table=house_table, house_reading=house_reading
            )
        questions[f"{NARROW_PREFIX}{prop}"] = narrow_question(
            label, field=field, house_table=house_table, house_reading=house_reading
        )
    return questions


def split_question(label: str, *, field: str, house_table: str, house_reading: str) -> NoulModel:
    """The ``split|P`` noul on the slot named `label`, over the state field `field`:
    whether the text asks for a figure per value of the slot, or a ranking of its values,
    that the house rule's table cannot give. The question quotes that table (`house_table`,
    whose description lists the parts it can be split by) and its reading of the query
    (`house_reading`), so a split the table gives in its slots, "by purpose" on the
    CRS, reads false: the move keeps it."""
    return NoulModel(
        type="noul",
        instructions=(
            f"Does `{field}` ask for the measure split by {label}, in a way the measure "
            f"{house_table} cannot give? That measure splits only by the parts it lists as "
            f"selectable, and reads the query as {house_reading}."
        ),
        criteria={
            "true": f"It asks a separate figure for each {label}, or which {label}s rank "
            "highest ('by sector', 'per sector', 'for each type of flow', 'which sectors got "
            "the most'), and no part that measure lists gives the same split.",
            "false": "That measure lists a part giving the same split, as 'by purpose' or 'by "
            "modality' where it is selectable by CRS purpose or CRS cooperation modality; or "
            f"one figure over every {label} together ('across all sectors', 'all sectors "
            f"combined'), {label} inside another name ('the private sector'), a denied "
            "split, or no mention.",
        },
    )


def narrow_question(label: str, *, field: str, house_table: str, house_reading: str) -> NoulModel:
    """The ``narrow|P`` noul on the slot named `label`, over the state field `field`:
    whether the text limits the measure to a value or kind of the slot that the house
    rule's table cannot state. The question quotes that table (`house_table`, as
    `jev_menu.describe` quotes a shape) and what it reads in the query and covers by
    default (`house_reading`), while reusing the bind state. "ODA" reads
    as aid type 206 on DAC2a, so it narrows nothing DAC2a loses; "education aid" names a
    sector DAC2a has no value for."""
    return NoulModel(
        type="noul",
        instructions=(
            f"Does `{field}` limit the measure to one particular {label}, or to a kind only a "
            f"{label} tells apart, that the measure {house_table} cannot state? That measure "
            f"reads the query as {house_reading}, and covers that when the query names none "
            "of its values."
        ),
        criteria={
            "true": f"The query names a {label}, a synonym or a narrower term that the "
            "measure has no value for and does not cover in full ('education aid' or 'covid "
            "vaccines' where it has no sector, 'goods donations' or 'budget support' where it "
            "has no modality, 'non-concessional loans' or 'concessional loans' where it has no "
            "instrument, 'other official flows' where it covers ODA alone).",
            "false": f"Every {label} the words imply is one the measure's reading states or "
            "the measure covers in full, as 'ODA' where it reads aid type 'official "
            f"development assistance'; or the words name a {_other_parts(label)} and no "
            f"{label}.",
        },
    )


_NON_NARROWING_PARTS = ("donor", "recipient", "year", "channel", "exclusion")
"""The parts of a query `narrow_question` names as narrowing no slot, as "aid to Uganda"
names a recipient."""


def _other_parts(label: str) -> str:
    """`_NON_NARROWING_PARTS` less each the slot's noun `label` names, as a list: on a
    channel slot, "through NGOs" names the slot itself, so the question cannot list a
    channel among the words that narrow nothing."""
    own = {word.casefold() for word in _WORD_RE.findall(label)}
    parts = [part for part in _NON_NARROWING_PARTS if part not in own]
    return f"{', '.join(parts[:-1])} or {parts[-1]}"


def span_id(prop: Prop, value: str) -> str:
    """The ``span|`` question id of `value` on slot `prop`."""
    return f"span|{prop_id(prop)}|{value}"


def span_questions(
    menu: JevMenu, values: Sequence[tuple[Prop, str]], *, measure: int
) -> dict[str, JevQuestion]:
    """The span questions on `values`, each a slot and a value of it, and on the measure of
    menu shape `measure`: which words of the variable phrase name each. The options are the
    phrase's spans (`spans`) and `NONE`."""
    request = menu.request
    options: dict[str, str | None] = {
        **dict.fromkeys(spans(request.variable)),
        NONE: "No words of the phrase name it.",
    }
    shape = request.shapes[measure]
    reading = stated_reading(shape)
    q: dict[str, JevQuestion] = {
        SPAN_MEASURE: ChoiceModel(
            type="choice",
            instructions=(
                "Which words of `variable_phrase` name the quantity the measure "
                f"{describe(shape, menu.menus[measure].fixed)} counts, "
                f"{reading.measured_property} of {reading.population_type}, leaving out "
                "words that narrow it to one part? Choose the shortest span that names it."
            ),
            criteria=options,
        )
    }
    for prop, value in values:
        label = menu.properties[prop][0]
        shown = menu.labels.get(value, value)
        q[span_id(prop, value)] = ChoiceModel(
            type="choice",
            instructions=(
                f"Which words of `variable_phrase` name the {label} '{shown}'? Choose the "
                "shortest span that names it."
            ),
            criteria=options,
        )
    return q


def spans(variable: str) -> list[str]:
    """Every run of one to five words of `variable`, as it spells them, words split at
    whitespace, hyphens and slashes so "GDP" is a span of "debt-to-GDP", at most one fewer
    than each choice contains."""
    words = list(_WORD_RE.finditer(variable))
    found: dict[str, None] = {}
    for i in range(len(words)):
        for j in range(i, min(i + _MAX_SPAN_WORDS, len(words))):
            found[variable[words[i].start() : words[j].end()]] = None
    return list(found)[: _CHOICE_CAP - 1]


def span_occurrences(variable: str, span: str) -> tuple[frozenset[int], ...]:
    """Each occurrence of `span` in `variable`, as the positions of the words it covers,
    words split as `spans` splits them, in phrase order. Empty when `span` is no span of
    `variable`."""
    words = list(_WORD_RE.finditer(variable))
    return tuple(
        frozenset(range(i, j + 1))
        for i in range(len(words))
        for j in range(i, min(i + _MAX_SPAN_WORDS, len(words)))
        if variable[words[i].start() : words[j].end()] == span
    )


def label_occurrences(variable: str, label: str) -> tuple[frozenset[int], ...]:
    """Each run of `variable` made of the words of `label` in the label's order, as the
    positions of the words it covers, words split as `spans` splits them, in phrase order.
    Case and the words that join alternatives (`UNION_CONNECTIVES`) are set aside, so
    "public and publicly guaranteed debt" has one run of the label "public or publicly
    guaranteed", and "publicly guaranteed and public debt" has none."""
    asked = [word for word in _folded_words(label) if word not in UNION_CONNECTIVES]
    words = _folded_words(variable)
    content = [k for k, word in enumerate(words) if word not in UNION_CONNECTIVES]
    if not asked:
        return ()
    runs = [content[i : i + len(asked)] for i in range(len(content) - len(asked) + 1)]
    return tuple(
        frozenset(range(run[0], run[-1] + 1)) for run in runs if [words[k] for k in run] == asked
    )


def joins_alternatives(label: str) -> bool:
    """Whether `label` names a union, by a word that joins alternatives
    (`UNION_CONNECTIVES`), as "public or publicly guaranteed" does."""
    return not UNION_CONNECTIVES.isdisjoint(_folded_words(label))


def _folded_words(text: str) -> list[str]:
    return [word.casefold() for word in _WORD_RE.findall(text)]


def word_positions(variable: str, start: int, end: int) -> frozenset[int]:
    """The positions of the words of `variable`, split as `spans` splits them, that the
    characters `start` to `end` touch."""
    return frozenset(
        k
        for k, word in enumerate(_WORD_RE.finditer(variable))
        if word.start() < end and start < word.end()
    )
