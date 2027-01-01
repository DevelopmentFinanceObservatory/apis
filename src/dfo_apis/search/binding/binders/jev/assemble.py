"""Turn Jev's answers into the bind output.

Jev writes no text and no dcid: every decision is a threshold on a probability or a comparison of
named words, so the functions are pure and a threshold change replays from stored answers. One
stretch of the phrase pays for one slot value (`_span_owned`). A bind has two rounds: `span_round`
asks what `assemble` then reads.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
    ground_bind_output,
    stated_reading,
    validate_requested_all_bindings,
)
from dfo_apis.search.binding.binders.assembly import anchored_draft, elected_result
from dfo_apis.search.binding.binders.base import BindResult
from dfo_apis.search.binding.binders.election import (
    holds_drafted_values,
    holds_requested_slots,
    mentioned_drafts,
)
from dfo_apis.search.binding.binders.gemini.binder import (
    RATED_POOL_FRACTION,
    near_best,
    nominated_near_best,
)
from dfo_apis.search.binding.binders.house_policy import (
    CONVENTION_POLICIES,
    PolicyChoice,
    PolicyName,
    PolicyPool,
)
from dfo_apis.search.binding.binders.house_policy import (
    frame_stated_form as frame_stated_form,
)
from dfo_apis.search.binding.binders.jev.menu import (
    AXIS_FIELDS,
    JevMenu,
    Prop,
    asked_values,
    prop_id,
)
from dfo_apis.search.binding.binders.jev.request import (
    NONE,
    SPAN_MEASURE,
    joins_alternatives,
    label_occurrences,
    span_id,
    span_occurrences,
    span_questions,
    unread_id,
    word_positions,
)
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import bound_values_from_bindings
from dfo_apis.search.families.values.slot_drafts import (
    DraftBindingEvidence,
    DraftBindingKind,
    SlotBindingDraft,
)
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.runtime.clients.jev_client import JevQuestion
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index

ASK_TEXT = "No candidate shape measures what the variable phrase names (Jev V2)."


# A probability of 0 or 1 has no finite log-odds.
_LOG_ODDS_CLAMP = 1e-6

# The nodes the span rule may search for one shape. It bounds the search time.
SPAN_SEARCH_BUDGET = 20_000

type Population = tuple[Mapping[str, str], ...]
"""The constraints each member of a shape's complete population asserts, by property."""


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Where each probability turns into a decision. The values are set from recorded answers."""

    w_m: float = 1.0
    w_mq: float = 1.0
    w_elect: float = 1.0
    w_electq: float = 1.0
    measures: float = 0.5
    ask: float = 0.15
    # A higher bar asks on more parts that have a correct definite pick.
    decline: float = 0.3
    near: float = 0.15
    near_elect: float = 0.8
    # Two readings Jev cannot tell apart split the election about evenly. Alternates must also reach
    # 0.9 of the elected shape's election.
    near_alt: float = 0.5
    alt_floor: float = 0.3
    widen: float = 0.2
    part: float = 0.15
    part_n: float = 0.8
    named: float = 0.5
    measure_value: float = 0.4
    # Above the scores Jev gives choices left to convention, and below those of values named
    # outright.
    policy_value: float = 0.8
    value: float = 0.6
    several: float = 0.5
    requested_all: float = 0.5


THRESHOLDS = Thresholds()


@dataclass(frozen=True, slots=True)
class JevAnswers:
    nouls: Mapping[str, float]
    choices: Mapping[str, Mapping[str, float]]

    def noul(self, qid: str) -> float:
        return float(self.nouls.get(qid, 0.0))

    def choice(self, qid: str) -> str | None:
        """Ties go to the first option listed."""
        probabilities = self.choices.get(qid)
        if not probabilities:
            return None
        return max(probabilities, key=probabilities.__getitem__)

    def merged(self, other: JevAnswers) -> JevAnswers:
        """`other`'s answers win on a shared id."""
        return JevAnswers(
            nouls={**self.nouls, **other.nouls}, choices={**self.choices, **other.choices}
        )


@dataclass(slots=True)
class Confidence:
    """What each decision read, logged with the bind."""

    measures: dict[int, float] = field(default_factory=dict)
    election: dict[int, float] = field(default_factory=dict)
    named: dict[int, float] = field(default_factory=dict)
    plausible: list[int] = field(default_factory=list)
    refused: dict[int, float] = field(default_factory=dict)
    alternates: dict[int, str] = field(default_factory=dict)
    slots: dict[str, float] = field(default_factory=dict)
    inferred: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    pool: PolicyPool | None = None
    choice: PolicyChoice | None = None

    @property
    def policy_dropped(self) -> frozenset[int]:
        return self.choice.dropped if self.choice is not None else frozenset()


@dataclass(frozen=True, slots=True)
class SpanRound:
    """Both are empty when no pool shape drafts named values on two slots."""

    questions: dict[str, JevQuestion]
    shapes: tuple[int, ...]


def span_round(
    menu: JevMenu,
    answers: JevAnswers,
    *,
    stated_form: str | None,
    thresholds: Thresholds = THRESHOLDS,
) -> SpanRound:
    """The second round, asking which words name each contended value and the pick's measure.

    Question ids are keyed by slot and value, so they do not depend on the shape. Runs no house
    policy.
    """
    t = thresholds
    conf = _scores(menu, answers, t)
    pool = _pool(menu, answers, conf, t, stated_form) if menu.request.shapes else None
    if pool is None:
        return SpanRound({}, ())
    contended: list[int] = []
    values: dict[tuple[Prop, str], None] = {}
    for s in pool:
        named = mentioned_drafts([slot.draft for slot in _slot_drafts(menu, answers, s, conf, t)])
        if len({d.property_dcid for d in named}) < 2:
            continue
        contended.append(s)
        values.update(
            dict.fromkeys(
                ((d.axis, d.property_dcid), v)
                for d in named
                if d.property_dcid is not None
                for v in d.value_dcids
            )
        )
    if not contended:
        return SpanRound({}, ())
    questions = span_questions(menu, list(values), measure=_pick(pool, conf))
    return SpanRound(questions, tuple(contended))


def assemble(
    menu: JevMenu,
    answers: JevAnswers,
    *,
    stated_form: str | None,
    thresholds: Thresholds = THRESHOLDS,
    populations: Mapping[int, Population] | None = None,
) -> tuple[_UniversalBindOutput, Confidence]:
    """The bind output before the engine's rules apply to its drafts, and what each decision read.

    `answers` has both rounds. `stated_form` is `None` for a plain amount. The house-policy step
    runs once when a shape is elected and never on an ask.
    """
    t = thresholds
    shapes = menu.request.shapes
    populations = populations or {}
    conf = _scores(menu, answers, t)

    e = _elect(menu, answers, conf, t, stated_form, populations) if shapes else None
    if e is None:
        measuring = {r: p for r, p in conf.refused.items() if p > t.measures}
        nearest = max(measuring, key=measuring.__getitem__) if measuring else None
        output = _UniversalBindOutput(
            chosen_shape_index=0, ask=ASK_TEXT, nearest_refused_index=nearest
        )
        return output, conf
    bindings = _shape_drafts(menu, answers, e, conf, t, populations.get(e))
    also = _alternates(shapes, e, conf, t, stated_form)
    output = _UniversalBindOutput(
        chosen_shape_index=e, bindings=bindings, also_plausible=also or None
    )
    # The same bar a Gemini nomination clears.
    return nominated_near_best(output, conf.measures), conf


def bind_result(
    menu: JevMenu,
    answers: JevAnswers,
    *,
    stated_form: str | None,
    thresholds: Thresholds = THRESHOLDS,
    populations: Mapping[int, Population] | None = None,
) -> tuple[BindResult, Confidence]:
    """`assemble` with the engine's rules applied.

    `none_first` covers a shape elected although "none" rated top, which the decline rule allows.
    """
    output, conf = assemble(
        menu, answers, stated_form=stated_form, thresholds=thresholds, populations=populations
    )
    shapes = range(len(menu.request.shapes))
    grounded = ground_bind_output(output, menu.request.shapes)
    if grounded.ask is None and conf.pool is not None and conf.choice is not None:
        result = elected_result(
            menu.request,
            elected=grounded.chosen_shape_index,
            drafts=grounded.bindings,
            binder="jev",
            pool=conf.pool,
            choice=conf.choice,
            reply=grounded,
        )
    else:
        result = BindResult(output=grounded, binder="jev")
    populations = populations or {}
    held = replace(menu, request=menu.request.without_policies())

    def redraft(index: int) -> list[SlotBindingDraft]:
        drafts = _shape_drafts(held, answers, index, conf, thresholds, populations.get(index))
        drafted = _UniversalBindOutput(chosen_shape_index=index, bindings=drafts)
        return list(ground_bind_output(drafted, held.request.shapes).bindings)

    result = replace(
        result,
        scores={
            "measure": [round(conf.measures[i], 3) for i in shapes],
            "election": [round(conf.election.get(i, 0.0), 3) for i in shapes],
            "none": round(float(answers.choices.get("electq", {}).get(NONE, 0.0)), 3),
        },
        none_first=output.ask is None and _none_first(answers),
        stated_words=stated_words(menu, answers),
        redraft=redraft,
    )
    return result, conf


def stated_words(menu: JevMenu, answers: JevAnswers) -> dict[tuple[int, str], float]:
    """A word with no `unread|` answer is left unrated, not read as 0.0."""
    return {
        (i, word): float(answers.nouls[qid])
        for i, words in enumerate(menu.request.nominated_words)
        for k, word in enumerate(words)
        if (qid := unread_id(i, k)) in answers.nouls
    }


def _scores(menu: JevMenu, answers: JevAnswers, t: Thresholds) -> Confidence:
    n = len(menu.request.shapes)
    conf = Confidence()
    conf.measures = _measure_scores(answers, n, t)
    conf.election = _election(answers, t)
    conf.named = {i: answers.noul(f"named|{i}") for i in range(n)}
    conf.refused = {r: answers.noul(f"mr|{r}") for r in menu.refused}
    return conf


def _election(answers: JevAnswers, t: Thresholds) -> dict[int, float]:
    """The weighted mean of `elect` and `electq`. The `none` option counts for no shape."""
    parts = [
        (w, answers.choices[q])
        for w, q in ((t.w_elect, "elect"), (t.w_electq, "electq"))
        if q in answers.choices
    ]
    total = sum(w for w, _p in parts)
    out: dict[int, float] = {}
    for w, probabilities in parts:
        for key, p in probabilities.items():
            if key.startswith("Shape "):
                i = int(key.removeprefix("Shape "))
                out[i] = out.get(i, 0.0) + w * float(p) / total
    return out


def _measure_scores(answers: JevAnswers, n: int, t: Thresholds) -> dict[int, float]:
    out = {}
    for i in range(n):
        parts = [(t.w_m, answers.noul(f"m|{i}"))]
        if f"mq|{i}" in answers.nouls:
            parts.append((t.w_mq, answers.noul(f"mq|{i}")))
        out[i] = sum(w * p for w, p in parts) / sum(w for w, _p in parts)
    return out


def _declines(answers: JevAnswers, best: float, t: Thresholds) -> bool:
    """Declines when "none" leads and no shape measures above `decline`."""
    return best <= t.decline and _none_first(answers)


def _none_first(answers: JevAnswers) -> bool:
    probabilities = answers.choices.get("electq", {})
    shares = [p for key, p in probabilities.items() if key != NONE]
    return probabilities.get(NONE, 0.0) > max(shares, default=0.0)


def _with_nominal_output(
    shapes: Sequence[ShapeDraft], pool: list[int], conf: Confidence, t: Thresholds
) -> list[int]:
    """`pool` plus each nominal output shape matching a value-added one in it.

    The election favours the plainly labelled "Gross domestic product" (value added), so the nominal
    output policy needs the other among its candidates.
    """
    best = max(conf.measures.values())
    added = {
        stated_reading(shapes[i]).denominator
        for i in pool
        if shapes[i].pop_type_dcid == "EconomicProduction"
        and shapes[i].meas_prop_dcid == "valueAdded"
    }
    return [
        i
        for i, s in enumerate(shapes)
        if i in pool
        or (
            s.pop_type_dcid == "EconomicActivity"
            and s.meas_prop_dcid == "amount"
            and s.meas_qual_dcid == "Nominal"
            and stated_reading(s).denominator in added
            and conf.measures[i] > t.measures
            and conf.measures[i] >= best - t.widen
        )
    ]


def _convention_variant(menu: JevMenu, lead: int, k: int) -> bool:
    """Whether shape `k` differs from `lead` only by values a house convention chooses between.

    Situation policies do not count, so a shape the election set aside never replaces the lead just
    for having data.
    """
    a, b = menu.request.shapes[lead], menu.request.shapes[k]
    if (a.pop_type_dcid, a.stat_type_dcid) != (b.pop_type_dcid, b.stat_type_dcid):
        return False
    differing = [axis for axis, f in AXIS_FIELDS.items() if getattr(a, f) != getattr(b, f)]
    return bool(differing) and all(
        _policy_chooses(menu, (lead, k), axis, policies=CONVENTION_POLICIES) for axis in differing
    )


def _elect(
    menu: JevMenu,
    answers: JevAnswers,
    conf: Confidence,
    t: Thresholds,
    form: str | None,
    populations: Mapping[int, Population],
) -> int | None:
    """`None` to ask."""
    pool = _pool(menu, answers, conf, t, form)
    if pool is None:
        return None
    pick = _pick(pool, conf)
    conf.pool = PolicyPool(
        measuring=(pick, *(i for i in pool if i != pick)),
        election=dict(conf.election),
        measures=dict(conf.measures),
    )
    on_pick = _shape_drafts(menu, answers, pick, Confidence(), t, populations.get(pick))
    holds = _holds(menu, answers, pick, on_pick, conf.pool.measuring, t, populations)
    choice = menu.request.apply_policies(conf.pool, holds=holds, drafts=on_pick)
    conf.choice = choice
    conf.rules += [f"house: {p}" for p in choice.fired]
    return choice.survivor


def _pick(pool: Sequence[int], conf: Confidence) -> int:
    return max(pool, key=lambda i: conf.election.get(i, 0.0))


def _pool(
    menu: JevMenu,
    answers: JevAnswers,
    conf: Confidence,
    t: Thresholds,
    form: str | None,
) -> list[int] | None:
    """The shapes the election leaves for the house policies, `None` to ask.

    A phrase stating no form keeps only denominator-free shapes when any are plausible. The measure
    questions ignore form and base, so the election alone fixes the denominator.
    """
    shapes = menu.request.shapes
    best = max(conf.measures.values(), default=0.0)
    if best <= t.ask:
        conf.rules.append("ask: no shape measures the phrase")
        return None
    if _declines(answers, best, t):
        conf.rules.append("ask: none of the shapes gives what the query asks for")
        return None
    electable = [i for i in range(len(shapes)) if conf.measures[i] > t.ask]
    if conf.election:
        top = max(conf.election.get(i, 0.0) for i in electable)
        conf.plausible = [
            i for i in electable if conf.election.get(i, 0.0) >= (1 - t.near_alt) * top
        ]
        lead = max(conf.plausible, key=lambda i: conf.election.get(i, 0.0))
    else:
        conf.plausible = [i for i in electable if conf.measures[i] >= best - t.near]
        lead = max(conf.plausible, key=conf.measures.__getitem__)
    # A phrase with no form asks for the plain measure, so no lead or alternate has a denominator.
    if form is None:
        plain = [i for i in conf.plausible if stated_reading(shapes[i]).denominator is None]
        if plain:
            conf.plausible = plain
        if plain and lead not in plain:
            conf.rules.append("form: phrase states none, shapes with a denominator set aside")
            lead = max(plain, key=lambda i: (conf.election.get(i, 0.0), conf.measures[i]))
    denominator = stated_reading(shapes[lead]).denominator
    stating = [i for i in electable if stated_reading(shapes[i]).denominator == denominator]
    best_stating = max(conf.measures[i] for i in stating)
    near = [i for i in stating if conf.measures[i] >= best_stating - t.near]
    if conf.election:
        score = {i: conf.election.get(i, 0.0) * conf.measures[i] for i in stating}
        top = max(score.values())
        pool = [
            i
            for i in stating
            if i == lead
            or score[i] >= (1 - t.near_elect) * top
            or (i in near and _convention_variant(menu, lead, i))
        ]
        pool = _with_nominal_output(shapes, pool, conf, t)
    else:
        pool = near
    for axis, field_name in AXIS_FIELDS.items():
        owned = _policy_chooses(menu, pool, axis)
        holding = [
            i for i in pool if _names_value(answers, t, getattr(shapes[i], field_name), owned=owned)
        ]
        if holding and len(holding) < len(pool):
            conf.rules.append(f"named: {axis}")
            pool = holding
    named = [i for i in pool if conf.named[i] > t.named]
    if named and len(named) < len(pool):
        conf.rules.append("named: dataset")
        pool = named
    return pool


def _policy_chooses(
    menu: JevMenu,
    indices: Sequence[int],
    axis: str,
    *,
    policies: Sequence[PolicyName] | None = None,
) -> bool:
    chooses = menu.request.policy_chooses_on
    return chooses is not None and chooses(indices, axis, policies=policies)


def _names_value(answers: JevAnswers, t: Thresholds, value: str | None, *, owned: bool) -> bool:
    """A value a house policy would choose on needs the higher bar, so a convention is traded only
    for a value named outright.
    """
    if not value:
        return False
    reading = get_measure_index().canonical_reading(value)
    bar = t.policy_value if owned else t.measure_value
    return answers.noul(f"mv|{reading}") > bar


def _holds(
    menu: JevMenu,
    answers: JevAnswers,
    pick: int,
    on_pick: Sequence[SlotBindingDraft],
    pool: Sequence[int],
    t: Thresholds,
    populations: Mapping[int, Population],
) -> dict[int, bool]:
    """Whether each pool shape has the constraints recognised on `pick`.

    A shape may trade a named value for one on a slot `pick` lacks, as DAC2a's type of finance
    states the CRS's loans, but only one for one, so "health loans" keeps the sector.
    """
    shapes = menu.request.shapes

    def drafts(s: int) -> list[SlotBindingDraft]:
        return _shape_drafts(menu, answers, s, Confidence(), t, populations.get(s))

    named = mentioned_drafts(on_pick)
    pick_slots = {slot.property_dcid for slot in shapes[pick].slot_keys}

    def holds_named(k: int) -> bool:
        lacked = sum(not holds_drafted_values(shapes[pick], shapes[k], [d]) for d in named)
        stated = sum(d.property_dcid not in pick_slots for d in mentioned_drafts(drafts(k)))
        return lacked <= stated

    return {
        k: holds_named(k) and holds_requested_slots(shapes[pick], shapes[k], on_pick) for k in pool
    }


def _alternates(
    shapes: Sequence[ShapeDraft], e: int, conf: Confidence, t: Thresholds, form: str | None
) -> list[int]:
    """Readings the words do not choose between, by measure score.

    A shape a house policy set aside is a settled reading, and another base is another quantity.
    """
    denominator = stated_reading(shapes[e]).denominator
    out = [
        k
        for k in conf.plausible
        if k != e
        and k not in conf.policy_dropped
        and conf.measures[k] > t.alt_floor
        and near_best(conf.election.get(k, 0.0), conf.election.get(e, 0.0), RATED_POOL_FRACTION)
        and (form is None or stated_reading(shapes[k]).denominator == denominator)
    ]
    for k in out:
        conf.alternates[k] = "elected alike"
    return sorted(out, key=lambda k: -conf.measures[k])


def _draft(
    prop: Prop,
    kind: DraftBindingKind,
    values: Sequence[str] = (),
    *,
    evidence: DraftBindingEvidence = "mentioned",
    requested_all_phrase: str | None = None,
) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis=prop[0],
        property_dcid=prop[1],
        kind=kind,
        value_dcids=list(values),
        evidence=evidence,
        requested_all_phrase=requested_all_phrase,
    )


@dataclass(frozen=True, slots=True)
class _Slot:
    """`anchors` are the qualifier matches that set its values, empty for a slot Jev drafted."""

    draft: SlotBindingDraft
    anchors: tuple[QualifierMatch, ...] = ()
    named: Mapping[str, float] = field(default_factory=dict)
    one_member: bool = False


def _shape_drafts(
    menu: JevMenu,
    answers: JevAnswers,
    s: int,
    conf: Confidence,
    t: Thresholds,
    population: Population | None,
) -> list[SlotBindingDraft]:
    drafts = _span_owned(menu, answers, _slot_drafts(menu, answers, s, conf, t), conf, population)
    validated, _applied = validate_requested_all_bindings(
        drafts, menu.request.dropped_qualifier_phrases, slot_keys=menu.request.shapes[s].slot_keys
    )
    return validated


def _slot_drafts(
    menu: JevMenu, answers: JevAnswers, s: int, conf: Confidence, t: Thresholds
) -> list[_Slot]:
    return [_bind_slot(menu, answers, s, prop, conf, t) for prop in menu.listed[s]]


@dataclass(frozen=True, slots=True)
class Claim:
    """One drafted value as the span rule weighs it.

    `occurrences` is `None` for a value with no words, and empty for unread ones, which conflict
    with nothing.
    """

    slot: int
    property_dcid: str
    value: str
    weight: float
    occurrences: tuple[frozenset[int], ...] | None


class SpanSearchExhausted(Exception):
    """The span searches for one shape passed `SPAN_SEARCH_BUDGET` nodes."""


@dataclass(slots=True)
class Search:
    budget: int
    nodes: int = 0

    def visit(self) -> None:
        """Raises `SpanSearchExhausted` past the budget."""
        self.nodes += 1
        if self.nodes > self.budget:
            raise SpanSearchExhausted(f"span search passed {self.budget} nodes")


def _clash(a: int, o: frozenset[int], b: int, q: frozenset[int]) -> bool:
    """Across slots, occurrences clash by sharing a word. Within a slot only strict containment
    clashes, since `several|` already reads equal words together.
    """
    return bool(o & q) if a != b else o < q or q < o


def _fits(claims: Sequence[Claim], reserved: frozenset[int], search: Search) -> bool:
    """Whether one occurrence of each claim can be chosen, clear of `reserved`, without clashes."""
    search.visit()
    placing = [
        (c.slot, [o for o in c.occurrences if not o & reserved]) for c in claims if c.occurrences
    ]
    if any(not usable for _slot, usable in placing):
        return False
    if all(len(usable) == 1 for _slot, usable in placing):
        return not any(
            _clash(a, o[0], b, q[0])
            for i, (a, o) in enumerate(placing)
            for b, q in placing[i + 1 :]
        )
    placed: list[tuple[int, frozenset[int]]] = []

    def place(k: int) -> bool:
        search.visit()
        if k == len(placing):
            return True
        slot, usable = placing[k]
        for o in usable:
            if any(_clash(slot, o, other, q) for other, q in placed):
                continue
            placed.append((slot, o))
            if place(k + 1):
                return True
            placed.pop()
        return False

    return place(0)


def _fitting_subsets(
    claims: Sequence[Claim],
    reserved: frozenset[int],
    search: Search,
    *,
    beside: Sequence[Claim] = (),
    maximal: bool = False,
) -> Iterator[list[Claim]]:
    """Each word-consistent subset of `claims`. With `maximal`, only those no other claim fits
    beside.
    """
    chosen: list[Claim] = []

    def fits(*more: Claim) -> bool:
        return _fits([*beside, *chosen, *more], reserved, search)

    return _subsets_from(0, claims, chosen, fits, search, maximal=maximal)


def _subsets_from(
    k: int,
    claims: Sequence[Claim],
    chosen: list[Claim],
    fits: Callable[..., bool],
    search: Search,
    *,
    maximal: bool,
) -> Iterator[list[Claim]]:
    search.visit()
    if k == len(claims):
        if not maximal or not any(fits(c) for c in claims if c not in chosen):
            yield list(chosen)
        return
    if fits(claims[k]):
        chosen.append(claims[k])
        yield from _subsets_from(k + 1, claims, chosen, fits, search, maximal=maximal)
        chosen.pop()
        # Every subset left without this claim lies within these, so it has room for the claim and
        # is not maximal.
        if maximal and fits(claims[k], *(c for c in claims[k + 1 :] if fits(c))):
            return
    yield from _subsets_from(k + 1, claims, chosen, fits, search, maximal=maximal)


def _sort_key(claims: Sequence[Claim]) -> list[tuple[str, str]]:
    return sorted((c.property_dcid, c.value) for c in claims)


def _heaviest(claims: Sequence[Claim]) -> tuple[float, list[tuple[str, str]]]:
    """Larger sum of w, then the first sorted list."""
    return -sum(c.weight for c in claims), _sort_key(claims)


def owning_claims(worded: Sequence[Claim], reserved: frozenset[int], search: Search) -> list[Claim]:
    """The maximal word-consistent subset with the largest sum of w.

    Claims are searched per contending group, which is exact: weight, maximality and the tie-break
    all compose across groups.
    """

    def usable(c: Claim) -> list[frozenset[int]]:
        return [o for o in c.occurrences or () if not o & reserved]

    def contend(a: Claim, b: Claim) -> bool:
        return any(_clash(a.slot, o, b.slot, q) for o in usable(a) for q in usable(b))

    def free(c: Claim) -> bool:
        return c.occurrences == () or any(
            not any(_clash(c.slot, o, x.slot, q) for x in worded if x is not c for q in usable(x))
            for o in usable(c)
        )

    won = [c for c in worded if free(c)]
    groups: list[list[Claim]] = []
    for c in (c for c in worded if not free(c)):
        joined = [g for g in groups if any(contend(c, x) for x in g)]
        merged = [x for g in joined for x in g]
        groups = [g for g in groups if g not in joined]
        groups.append([*merged, c])
    for group in groups:
        group.sort(key=worded.index)
        won += min(_fitting_subsets(group, reserved, search, maximal=True), key=_heaviest)
    return won


def _label_owned(
    menu: JevMenu,
    answers: JevAnswers,
    slots: Sequence[_Slot],
    named: Sequence[int],
    reserved: frozenset[int],
) -> tuple[set[tuple[int, str]], dict[tuple[int, str], tuple[frozenset[int], ...]]]:
    """The values that yield their words to a union the phrase writes out, and the runs it keeps for
    itself.

    "public and publicly guaranteed" means the union label and none of its parts. Jev splits
    probability across the shorter runs, so the label settles it from the text. Anchored slots do
    not take part.
    """
    variable = menu.request.variable
    owners: dict[tuple[int, str], tuple[frozenset[int], ...]] = {}
    words: dict[tuple[int, str], tuple[frozenset[int], ...]] = {}
    for i in named:
        if slots[i].anchors:
            continue
        d = slots[i].draft
        for value in d.value_dcids:
            label = menu.labels.get(value, value)
            written = label_occurrences(variable, label)
            qid = span_id((d.axis, d.property_dcid or ""), value)
            words[i, value] = written or _read_occurrences(answers, qid, variable)[0] or ()
            held = tuple(run for run in written if not run & reserved)
            if held and joins_alternatives(label):
                owners[i, value] = held
    held_runs = [run for held in owners.values() for run in held]
    yielding = {
        key
        for key, occurrences in words.items()
        if occurrences and all(any(o < run for run in held_runs) for o in occurrences)
    }
    return yielding, {key: held for key, held in owners.items() if key not in yielding}


def _span_owned(
    menu: JevMenu,
    answers: JevAnswers,
    slots: Sequence[_Slot],
    conf: Confidence,
    population: Population | None,
) -> list[SlotBindingDraft]:
    """The drafts of `slots` with each stretch of the phrase paying for one value.

    Anchored values never lose. Among named claims, in order: keep the maximal word-consistent set
    of worded claims by weight, whatever the data has, so a typed value is never traded for a weaker
    one that fits; drop clashing measure-worded claims (implied by the measure noun); prefer those a
    member satisfies, keeping all without a complete population rather than silently broadening, and
    none if no member has the kept values, so the engine refuses on what was typed; keep a wordless
    claim only if it narrows nothing. A member silent on a property contains none of its values.

    Raises `SpanSearchExhausted`.
    """
    drafts = [slot.draft for slot in slots]
    named = [i for i, slot in enumerate(slots) if mentioned_drafts([slot.draft])]
    variable = menu.request.variable
    anchored = [i for i in named if slots[i].anchors]
    reserved = frozenset[int]().union(
        *(
            word_positions(variable, m.start, m.end)
            for i in anchored
            for m in slots[i].anchors
            if m.start is not None and m.end is not None
        )
    )
    yielding, owners = _label_owned(menu, answers, slots, named, reserved)
    left = {(i, v) for i in named for v in drafts[i].value_dcids} - yielding
    if len({drafts[i].property_dcid for i, _value in left}) < 2:
        return _surviving(slots, named, left, conf)
    measure = _read_occurrences(answers, SPAN_MEASURE, variable)[0] or ()

    worded: list[Claim] = []
    measured: list[Claim] = []
    wordless: list[Claim] = []
    for i in named:
        if slots[i].anchors:
            continue
        d = drafts[i]
        prop = (d.axis, d.property_dcid or "")
        for value in d.value_dcids:
            if (i, value) in yielding:
                continue
            occurrences, p_span = _read_occurrences(answers, span_id(prop, value), variable)
            if (i, value) in owners:
                occurrences, p_span = owners[i, value], 1.0
            weight = _logit(slots[i].named.get(value, 0.5) * _part_asked(answers, prop) * p_span)
            claim = Claim(i, prop[1], value, weight, occurrences)
            if occurrences is None:
                wordless.append(claim)
            elif (
                occurrences
                and (i, value) not in owners
                and all(any(o & m and not o >= m for m in measure) for o in occurrences)
            ):
                measured.append(claim)
            else:
                worded.append(claim)

    widened: dict[tuple[int, frozenset[str]], frozenset[str]] = {}

    def holds(member: Mapping[str, str], claims: Sequence[Claim]) -> bool:
        values: dict[int, set[str]] = {i: set(drafts[i].value_dcids) for i in anchored}
        for c in claims:
            values.setdefault(c.slot, set()).add(c.value)
        for i, held in values.items():
            key = (i, frozenset(held))
            if key not in widened:
                prop = drafts[i].property_dcid or ""
                bound = bound_values_from_bindings(
                    [_draft((drafts[i].axis, prop), "set", sorted(held))]
                )
                widened[key] = frozenset(bound.get(prop, held))
            if member.get(drafts[i].property_dcid or "") not in widened[key]:
                return False
        return True

    def realisable(claims: Sequence[Claim]) -> bool:
        return population is not None and any(holds(m, claims) for m in population)

    def narrows_nothing(c: Claim, kept: Sequence[Claim]) -> bool:
        if population is None:
            return False
        holding = [m for m in population if holds(m, kept)]
        return bool(holding) and all(holds(m, [c]) for m in holding)

    search = Search(SPAN_SEARCH_BUDGET)
    won = owning_claims(worded, reserved, search)
    kept = [*won, *(x for x in worded if x not in won and narrows_nothing(x, won))]

    def best_held(c: Sequence[Claim]) -> tuple[int, int, float, list[tuple[str, str]]]:
        return -realisable([*kept, *c]), -len(c), -sum(x.weight for x in c), _sort_key(c)

    open_ = [x for x in measured if _fits([*won, x], reserved, search)]
    if population is None:
        kept += open_
    elif realisable(kept):
        kept += min(_fitting_subsets(open_, reserved, search, beside=won), key=best_held)

    kept += [x for x in wordless if narrows_nothing(x, kept)]

    return _surviving(slots, named, {(c.slot, c.value) for c in kept}, conf)


def _surviving(
    slots: Sequence[_Slot],
    named: Sequence[int],
    survivors: AbstractSet[tuple[int, str]],
    conf: Confidence,
) -> list[SlotBindingDraft]:
    drafts = [slot.draft for slot in slots]
    for i in named:
        if slots[i].anchors:
            continue
        d = drafts[i]
        prop = (d.axis, d.property_dcid or "")
        pid = prop_id(prop)
        staying = [v for v in d.value_dcids if (i, v) in survivors]
        if staying == d.value_dcids:
            continue
        conf.inferred[pid] = tuple(v for v in d.value_dcids if v not in staying)
        if slots[i].one_member:
            drafts[i] = _draft(prop, "value", d.value_dcids, evidence="sole_option")
            conf.slots.pop(pid, None)
        elif len(staying) >= 2:
            drafts[i] = _draft(prop, "set", staying)
        elif staying:
            drafts[i] = _draft(prop, "value", staying)
            conf.slots[pid] = slots[i].named.get(staying[0], conf.slots.get(pid, 0.5))
        else:
            drafts[i] = _draft(prop, "unbound")
            conf.slots.pop(pid, None)
    return drafts


def _read_occurrences(
    answers: JevAnswers, qid: str, variable: str
) -> tuple[tuple[frozenset[int], ...] | None, float]:
    """Occurrences of the argmax words and its probability.

    `None` for `NONE`; no occurrences at 1.0 for an unanswered question or an unknown span.
    """
    span = answers.choice(qid)
    if span is None:
        return (), 1.0
    p = float(answers.choices[qid][span])
    if span == NONE:
        return None, p
    return span_occurrences(variable, span), p


def _part_asked(answers: JevAnswers, prop: Prop) -> float:
    """1.0 when unanswered."""
    return float(answers.nouls.get(f"part|{prop_id(prop)}", 1.0))


def _logit(p: float) -> float:
    p = min(max(p, _LOG_ODDS_CLAMP), 1 - _LOG_ODDS_CLAMP)
    return math.log(p / (1 - p))


def _bind_slot(
    menu: JevMenu,
    answers: JevAnswers,
    s: int,
    prop: Prop,
    conf: Confidence,
    t: Thresholds,
) -> _Slot:
    shape, qmenu = menu.request.shapes[s], menu.menus[s]
    axis, property_dcid = prop
    pid = prop_id(prop)
    # The engine alone sets a source.
    if axis == "source":
        return _Slot(_draft(prop, "unbound"))
    named = {
        v: p
        for j, v in enumerate(asked_values(menu, prop))
        if (p := answers.noul(f"n|{pid}|{j}")) > t.value
    }
    anchors = [m for m in qmenu.fixed if m.code_system == property_dcid]
    # A tie can span code systems, so the chosen row names the slot it binds.
    for g, rows in enumerate(qmenu.groups):
        qid = f"tie|{s}|{g}"
        if (choice := answers.choice(qid)) and (
            chosen := [r for r in rows if r.code_dcid == choice and r.code_system == property_dcid]
        ):
            anchors.append(chosen[0])
            conf.slots[pid] = float(answers.choices[qid][choice])
    taxonomy = (shape.slot_taxonomy or {}).get(f"{axis}:{property_dcid}", [])
    anchored = anchored_draft(shape, axis, property_dcid, anchors, named=named)
    if anchored is not None:
        one_member = len(taxonomy) == 1 and anchored.value_dcids == taxonomy
        return _Slot(
            anchored,
            anchors=tuple(anchors),
            named={v: named[v] for v in anchored.value_dcids if v in named and one_member},
            one_member=one_member,
        )
    # A value under another named value adds nothing, and the declared default is the engine's to
    # bind.
    index = get_index()
    offered = [v for v in named if v in menu.offered[s][prop]]
    covered = {d for v in offered for d in index.descendants(v) if d != v}
    offered = [v for v in offered if v not in covered]
    declaration = index.declarations.get(property_dcid)
    if declaration is not None and declaration.defaults:
        defaults = {default.code for default in declaration.defaults}
        offered = [v for v in offered if v not in defaults]
    # With no particular value asked for, an implied value only restates the measure.
    if f"part|{pid}" in answers.nouls and answers.noul(f"part|{pid}") <= t.part:
        offered = [v for v in offered if named[v] > t.part_n]
    if len(offered) >= 2 and answers.noul(f"several|{pid}") > t.several:
        conf.slots[pid] = answers.noul(f"several|{pid}")
        return _Slot(_draft(prop, "set", offered), named={v: named[v] for v in offered})
    if offered:
        best = max(offered, key=named.__getitem__)
        conf.slots[pid] = named[best]
        return _Slot(_draft(prop, "value", [best]), named={best: named[best]})
    for k, phrase in enumerate(menu.request.dropped_qualifier_phrases):
        if (p := answers.noul(f"all|{pid}|{k}")) > t.requested_all:
            conf.slots[pid] = p
            return _Slot(
                _draft(prop, "unbound", evidence="requested_all", requested_all_phrase=phrase)
            )
    return _Slot(_draft(prop, "unbound"))
