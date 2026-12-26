"""Read the quantity a query names and the quantity a shape serves, and match the two.

The request side is the normalisation a phrase names (`query_normalisation`): per person,
 a numbered per-head base, per area, a rate or a share. A leg's `QuantityRequirement` specifies
the strong reading of its variable and its sidecar qualifier phrases.

The shape side is the normalisation class of a shape's five-tuple (`normalisation_class`).
A per-person observation set divides by `Count_Person` or `PerCapita`, a density by `area`. Any
other denominator is a `StatVar`, and its arcs say what it counts: a population type of
`Person` measured by `count` is a person count (`Count_Person_15OrMoreYears`), a measured
property of `area` is an area, and anything else (a GNI amount) is other. `denominator_kinds`
reads those arcs for every `StatVar` denominator in one batch. The schema terms do not need any read.

`serves_every_form` says whether a shape honours every form a requirement names, through
`honours`.

A question can also name the denominator itself ("debt to GDP"). The quantity read
(`posted_quantity_answer`) matches the part's stated base among the `StatVar` denominators the menu's shapes divide by
(`NamedDenominator`), and
`check_denominator` checks the elected shape against it.

A role class of a ratio family (`walked_members.ratio_twins_of`) divides by its family's
base (`denominator_base`): the share by creditor of the by-creditor PPG debt stock and the
share of the PPG debt stock are two classes of one family, so they divide by one base.
`denominator_meaning`, the kinds lookup of `normalisation_class` and `check_denominator`
read it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from dfo_apis.search.families.series.equivalent_series import CLUSTER_BY_MEMBER
from dfo_apis.search.families.series.facts import (
    dcids_for,
    read_constraints,
    read_five_tuple,
    read_name,
)
from dfo_apis.search.families.shape import (
    ShapeDraft,
    counts_persons,
    is_role_bearing,
    measures_count,
)
from dfo_apis.search.families.values.measure_families import shape_five_tuple
from dfo_apis.search.families.values.walked_members import ratio_twins_of
from dfo_apis.search.models.doors.request import Operation, ParsedQuantity
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.vocab import QuantityForm
from dfo_apis.search.reading.matches.measure_verdict import shape_pairs
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import declared_measures_named
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, JOINING_WORDS
from dfo_data_tools.indexes.code_index.model.types import MeasurePartitionLabel
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.unit_words.unit_class import is_per_head_denominator

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient

type NormalisationClass = Literal["level", "other", "series", "per_person", "per_area", "unknown"]
type NamedNormalisation = QuantityForm
type DenominatorKind = Literal["person", "area", "other", "unknown"]

# The measurementDenominator dcid of a per-area reading. A per-person one is a
# `dfo_data_tools.indexes.unit_words.unit_class.PER_HEAD_DENOMINATORS` dcid.
PER_AREA_DENOMINATOR = "area"


def schema_denominator_kind(denominator: str) -> DenominatorKind | None:
    """Return the kind a schema-term denominator names, or None for a `StatVar` denominator."""
    if is_per_head_denominator(denominator):
        return "person"
    if denominator == PER_AREA_DENOMINATOR:
        return "area"
    return None


def shape_denominator_kind(shape: ShapeDraft) -> DenominatorKind | None:
    """Return the kind of the schema term `shape` divides by, or None when it divides by a
        `StatVar` or by nothing (`schema_denominator_kind`).

        The arc's dcid states the term whether or not its target resolves: base Data Commons
    has `PerCapita` as a ProvisionalNode, and a denominator using it divides by the same
        per-person base as one dividing by `Count_Person`."""
    denominator = shape.meas_denom_dcid
    return schema_denominator_kind(denominator) if denominator is not None else None


def denominator_base(shape: ShapeDraft) -> str | None:
    """The denominator `shape` divides by as its ratio family's base: for a role-bearing
    shape whose five-tuple is a class of a ratio family (`walked_members.ratio_twins_of`), the
    base class's denominator, else the shape's arc. The share by creditor of the
    by-creditor PPG stock has the PPG stock as its base. When the index cannot validate
    a ratio family for a by-creditor stock, the shape uses its denominator."""
    denominator = shape.meas_denom_dcid
    if denominator is None or shape.meas_denom_unresolved or not is_role_bearing(shape):
        return denominator
    ratio = ratio_twins_of(shape_five_tuple(shape))
    return ratio.base.denominator if ratio is not None else denominator


def denominator_meaning(shape: ShapeDraft) -> DenominatorKind | tuple[str | None, bool]:
    """What `shape` divides by, equal for two shapes exactly when they divide by one base:
    the kind of a schema term (`shape_denominator_kind`), so `Count_Person` and `PerCapita`
    are one per-person base, else its ratio family's base (`denominator_base`) and whether
    the arc resolves, so two classes of one family mean one base and a ratio and a twin the
    index keeps apart mean two. The status rule (`status_rule._differing_axes`) and the rank
    election (`bind.rank_elected`) both compare denominators by it."""
    kind = shape_denominator_kind(shape)
    if kind is not None:
        return kind
    return denominator_base(shape), shape.meas_denom_unresolved


def stated_denominator(shape: ShapeDraft) -> str | None:
    """Return the dcid of the base `shape` states it divides by: a resolved arc's, or a
    schema term's whether or not its target resolves (`shape_denominator_kind`). None when
    it divides by nothing, or by an unresolved arc naming no schema term."""
    if shape.meas_denom_unresolved and shape_denominator_kind(shape) is None:
        return None
    return shape.meas_denom_dcid


def denominator_kind_from_arcs(arcs: dict | None) -> DenominatorKind:
    """Return the kind of a denominator `StatVar` from its arcs, `unknown` when none resolved.

    Constraint arcs such as age or sex leave a person count a person count.
    """
    if arcs is None:
        return "unknown"
    measured = dcids_for(arcs, "measuredProperty")
    if measured == ["area"]:
        return "area"
    if measured == ["count"] and dcids_for(arcs, "populationType") == ["Person"]:
        return "person"
    return "other"


def statvar_denominators(shapes: Iterable[ShapeDraft]) -> list[str]:
    """The distinct `StatVar` denominators `shapes` divide by, in shape order. A shape still
    spanning its ratio family's classes (`ShapeDraft.twin_families`) divides by each
    class's denominator, its base's first, so a question naming the by-creditor PPG stock
    reads it on DT.CUR.USDL.ZS's one shape. Schema-term denominators
    (`schema_denominator_kind`) and unresolved arcs are left out."""
    resolved = (
        denominator
        for shape in shapes
        if not shape.meas_denom_unresolved
        for denominator in (
            shape.meas_denom_dcid,
            *(key.measurement_denominator for key in shape.twin_families),
        )
    )
    return [
        denominator
        for denominator in dict.fromkeys(resolved)
        if denominator is not None and schema_denominator_kind(denominator) is None
    ]


@dataclass(frozen=True, slots=True)
class DenominatorRead:
    """Describe one `StatVar` denominator: its kind, its name, `None` when it
    gives none, and `pairs`, its five-tuple pairs (`measure_verdict.shape_pairs`) and
    constraint values as `(property, value)`, empty when the graph gives none."""

    kind: DenominatorKind
    name: str | None
    pairs: tuple[tuple[str, str], ...] = ()


def _measure_pairs(arcs: dict) -> tuple[tuple[str, str], ...]:
    """The five-tuple pairs (`measure_verdict.shape_pairs`) and constraint values `arcs`
    state, as `(property, value)`."""
    five_tuple = read_five_tuple(arcs)
    return (
        *shape_pairs(
            five_tuple.population_type,
            five_tuple.measured_property,
            five_tuple.stat_type,
            measurement_qualifier=five_tuple.measurement_qualifier,
            measurement_denominator=five_tuple.measurement_denominator,
        ),
        *read_constraints(arcs).items(),
    )


def read_denominators(
    denominators: Iterable[str], *, graph: EngineGraphClient
) -> dict[str, DenominatorRead]:
    """Return the kind and name of each `StatVar` denominator, read in one `node_arcs_batch`.

    Schema-term denominators (`schema_denominator_kind`) are left out of the map and the
    read, and no read happens when no `StatVar` denominator remains.
    """
    unique = [
        denominator
        for denominator in dict.fromkeys(denominators)
        if schema_denominator_kind(denominator) is None
    ]
    if not unique:
        return {}
    arcs_by_dcid = graph.node_arcs_batch(unique)
    reads: dict[str, DenominatorRead] = {}
    for denominator in unique:
        arcs = arcs_by_dcid.get(denominator)
        reads[denominator] = DenominatorRead(
            kind=denominator_kind_from_arcs(arcs),
            name=read_name(arcs, denominator) if arcs is not None else None,
            pairs=_measure_pairs(arcs) if arcs is not None else (),
        )
    return reads


# Measured properties whose plain values are amounts. A shape on one with no denominator
# arc and a plain stat type is a level.
_LEVEL_PROPERTIES = frozenset(
    {"count", "amount", "amountMobilised", "attributedAmount", "grantEquivalent", "valueAdded"}
)
_LEVEL_STAT_TYPES = frozenset({"measuredValue", ""})
# Add new per-head nouns here. The regex reads this tuple.
_PER_HEAD_NOUNS = ("capita", "person", "head", "inhabitant", "resident", "citizen")

# Applied to lowercase text, this matches `per` plus a singular noun from
# _PER_HEAD_NOUNS, or `capita` as a whole word (including `per-capita`). Bare
# `per`, `per year`, `per cent`, plural nouns, and numbered rate bases such as
# `per 100,000 residents` do not match.
_PER_CAPITA_FRAMING_RE = re.compile(r"\bper\s+(?:" + "|".join(_PER_HEAD_NOUNS) + r")\b|\bcapita\b")

# A whole phrase naming a per-person rate base: "per capita", "per person", "per 100 people",
# "per 1,000 inhabitants". The `count` group has the number of a numbered base.
PER_HEAD_RATE_BASE_RE = re.compile(
    r"per\s+(?:(?P<count>\d[\d,]*)\s+)?"
    r"(?:capita|head|people|persons?|inhabitants?|residents?|population)",
    re.IGNORECASE,
)

# Terms naming a rate, and terms naming a share of a whole.
_RATE_TERMS_RE = re.compile(r"\b(?:rates?|ratios?|incidence)\b")
_SHARE_TERMS = r"\b(?:proportions?|percentages?|percent|shares?)\b|%"
_SHARE_TERMS_RE = re.compile(_SHARE_TERMS)
# Tokens of a lowercase phrase: alphabetic runs, digit runs, `/`, and `²`.
# Every other character separates tokens, so `km²` reads as `km`, `²`, and
# `km2`, `km^2`, `km**2`, and `km 2` all read as `km`, `2`.
_FRAMING_TOKEN_RE = re.compile(r"[a-z]+|\d+|[/²]")

# Stem shared by dense, denser, densest, densely, density, and densities.
_DENSITY_STEM = "dens"

# Units that name an area independently. Add new spellings here.
_AREA_UNITS = frozenset({"ha", "hectare", "hectares", "acre", "acres"})

# Length units that name an area once squared. Add new spellings here.
_LENGTH_UNITS = frozenset(
    {
        "km",
        "kms",
        "kilometre",
        "kilometres",
        "kilometer",
        "kilometers",
        "mi",
        "mile",
        "miles",
        "m",
        "metre",
        "metres",
        "meter",
        "meters",
        "ft",
        "foot",
        "feet",
        "yd",
        "yard",
        "yards",
        "cm",
        "centimetre",
        "centimetres",
        "centimeter",
        "centimeters",
    }
)

# Words that square a length unit from either side: `sq km`, `km squared`.
_SQUARE_MARKERS = frozenset({"square", "sq", "squared"})

# A square marker written against its unit with no separator: `sqkm`, `sqm`.
_GLUED_SQUARE_UNITS = frozenset(
    marker + unit for marker in _SQUARE_MARKERS for unit in _LENGTH_UNITS
)

# Exponent tokens that square the length unit before them. The token must equal
# one of these, so `m3` and `km20` stay distances and volumes.
_SQUARE_EXPONENTS = frozenset({"2", "²"})

# Nouns that name area: `per area`, `relative to its area`, `land area`, and also
# `rural areas`, where the noun names a place.
_AREA_NOUNS = frozenset({"area", "areas"})

# Token runs that make the area noun straight after them a division: `per area`,
# `per unit area`, `relative to area`.
_AREA_DIVISORS = (("per",), ("per", "unit"), ("relative", "to"))


def _names_per_area_framing(variable_lower: str, *, strong: bool) -> bool:
    """Return whether the lowercase phrase names density framing.

    A phrase names density framing through the ``dens`` stem, an area unit, a
    length unit squared by a neighbouring marker or a following exponent, or an
    area noun. The test reads tokens and ignores grammar. The loose reading
    (``strong=False``) takes any area noun, so ``population in urban area``,
    ``people living in rural areas``, ``hospitals/ha noi`` and ``bone density``
    match. It decides only whether an alternate honours the framing, where a false
    match admits one alternate. The strong reading takes an area noun only straight
    after ``per``, ``per unit`` or ``relative to``. It decides the normalisation pin,
    where a false match refuses every alternate that is not a density. A bare length
    unit is a distance, so ``per mile driven`` and ``cost per km of road`` match
    neither, and ``crowded`` has no area token.
    """
    tokens = ["", *_FRAMING_TOKEN_RE.findall(variable_lower), ""]
    for i in range(1, len(tokens) - 1):
        previous, token, following = tokens[i - 1], tokens[i], tokens[i + 1]
        if token.startswith(_DENSITY_STEM) or token in _AREA_UNITS or token in _GLUED_SQUARE_UNITS:
            return True
        if token in _LENGTH_UNITS and (
            previous in _SQUARE_MARKERS
            or following in _SQUARE_MARKERS
            or following in _SQUARE_EXPONENTS
        ):
            return True
        if token in _AREA_NOUNS and (
            not strong or any(tuple(tokens[i - len(run) : i]) == run for run in _AREA_DIVISORS)
        ):
            return True
    return False


def query_normalisation(variable: str, *, strong: bool) -> frozenset[NamedNormalisation]:
    """Return every normalisation class the phrase names.

    Per person is per-head wording (`per capita`, `per person`, `per head`), and a
    numbered per-head base (`per 100,000 people`) is `per_head_base`. Per area is density
    framing (`_names_per_area_framing`, read strong or loose), rate is `rate`, `ratio` or
    `incidence`, and share is `proportion`, `percentage`, `percent` or `%`.
    """
    lower = variable.lower()
    named: set[NamedNormalisation] = set()
    if _PER_CAPITA_FRAMING_RE.search(lower):
        named.add("per_person")
    for base in PER_HEAD_RATE_BASE_RE.finditer(lower):
        named.add("per_head_base" if base.group("count") else "per_person")
    if _names_per_area_framing(lower, strong=strong):
        named.add("per_area")
    if _RATE_TERMS_RE.search(lower):
        named.add("rate")
    if _SHARE_TERMS_RE.search(lower):
        named.add("share")
    return frozenset(named)


# The wording `query_normalisation` reads as a form through its patterns. Per-area wording
# is read token by token (`_names_per_area_framing`).
_FORM_WORDING_RES = (
    _PER_CAPITA_FRAMING_RE,
    PER_HEAD_RATE_BASE_RE,
    _RATE_TERMS_RE,
    _SHARE_TERMS_RE,
)


# The ratio wording `without_ratio` leaves out: a per-head phrase, and a share of a base that
# closes the text ("as a share of GNI", "as % of GDP").
_PER_HEAD_PHRASE_RE = re.compile(
    r"\bper[\s-]+(?:" + "|".join(_PER_HEAD_NOUNS) + r")\b|/\s*capita\b", re.IGNORECASE
)
_CLOSING_SHARE_RE = re.compile(
    r"\bas\s+(?:(?:an?|the)\s+)?(?:%|(?:shares?|percent(?:ages?)?|proportions?)\b)\s+of\s+"
    r"(?P<base>.*)$",
    re.IGNORECASE,
)


_FURTHER_CONDITION_RE = re.compile(r"\b(?:for|to|from|in|by|on)\b", re.IGNORECASE)


def names_ratio(text: str) -> bool:
    """Whether `text` names a normalised form (`query_normalisation`)."""
    return bool(query_normalisation(text, strong=True))


def without_ratio(text: str) -> str | None:
    """The measure `text` names without the ratio it asks for: "ODA" for "ODA per capita" and
    for "ODA as a share of GNI". `None` when the words left still name a form or name no
    measure, as with "share of GNI", and when a further condition follows what a share is of
    ("ODA as a share of GNI for health"), which the measure would lose."""
    share = _CLOSING_SHARE_RE.search(text)
    if share is not None and _FURTHER_CONDITION_RE.search(share["base"]):
        return None
    left = _CLOSING_SHARE_RE.sub(" ", _PER_HEAD_PHRASE_RE.sub(" ", text))
    left = " ".join(re.sub(r"\(\s*\)", " ", left).split()).strip(" ,-")
    return None if left == text or names_ratio(left) or names_only_form(left) else left


def names_only_form(text: str) -> bool:
    """Whether `text` has no word beyond the wording `query_normalisation` reads as a
    form and function words (`FUNCTION_WORDS`): "ratio", "a share of", "per capita" and
    "density" name a form and nothing it divides by, while "share of GDP" names GDP.
    Bare "capita" is per-head wording (`_PER_CAPITA_FRAMING_RE`). Bare "people" and
    "population" are not, since only "per" before them makes a per-head base."""
    lower = text.lower()
    for pattern in _FORM_WORDING_RES:
        lower = pattern.sub(" ", lower)
    return all(
        token in FUNCTION_WORDS or _names_per_area_framing(token, strong=False)
        for token in _FRAMING_TOKEN_RE.findall(lower)
    )


_CLASS_OF_DENOMINATOR: Mapping[DenominatorKind, NormalisationClass] = {
    "person": "per_person",
    "area": "per_area",
    "other": "series",
    "unknown": "unknown",
}


def normalisation_class(
    shape: ShapeDraft, *, kinds: Mapping[str, DenominatorKind] | None = None
) -> NormalisationClass:
    """Return the normalisation class of a shape's five-tuple.

        A schema-term denominator's kind is the term's (`shape_denominator_kind`: `PerCapita`
        or `Count_Person` is a person, `area` an area), whether or not its arc resolves. Any
        other unresolved denominator arc is `unknown`. A `StatVar` denominator's kind is the
        entry in `kinds` of its ratio family's base (`denominator_base`), the denominator the
        menu lists a merged shape under, else other: a person is `per_person`,
        an area `per_area`, other a `series`, and a `StatVar` whose arcs did not resolve
        `unknown`. With no denominator arc, a plain stat type over a count or a declared amount
        property (`_LEVEL_PROPERTIES`) is a `level`, and anything else, such as an SDG `value`
    fertility rate or growth rate is `other`.
    """
    if (schema_kind := shape_denominator_kind(shape)) is not None:
        return _CLASS_OF_DENOMINATOR[schema_kind]
    if shape.meas_denom_unresolved:
        return "unknown"
    denominator = shape.meas_denom_dcid
    if denominator is not None:
        return _CLASS_OF_DENOMINATOR[(kinds or {}).get(denominator_base(shape), "other")]
    if shape.stat_type_dcid in _LEVEL_STAT_TYPES and (
        measures_count(shape) or shape.meas_prop_dcid in _LEVEL_PROPERTIES
    ):
        return "level"
    return "other"


def honours(shape: ShapeDraft, cls: NormalisationClass, named: NamedNormalisation) -> bool:
    """Whether a shape of class `cls` is a reading of the named normalisation.

        An unresolved arc contradicts nothing. A count of persons per person is a share of
        the population, and an amount or an event count per person is not. A numbered per-head
    base names a rate per person, which an `other` measure may pair with its denominator
        unstated (the SDG homicide rate per 100,000 people), while a `series` names a
        denominator that is not a person.
    """
    if cls == "unknown":
        return True
    if cls == "level":
        return False
    if cls == "other":
        return named in ("per_head_base", "rate", "share")
    if cls == "series":
        return named in ("rate", "share")
    if cls == "per_area":
        return named in ("per_area", "rate")
    if named == "share":
        return counts_persons(shape)
    return named in ("per_person", "per_head_base", "rate")


@dataclass(frozen=True, slots=True)
class QuantityRequirement:
    """The normalisation one leg names, read from its variable and each sidecar qualifier
    phrase, one phrase at a time: `named` from strong signals only, which the materialise
    check and the guard's pin read, and `framing` from loose ones as well, which an
    alternate may honour (`query_normalisation`)."""

    named: frozenset[NamedNormalisation] = frozenset()
    framing: frozenset[NamedNormalisation] = frozenset()


# A leg that names no normalisation.
NO_REQUIREMENT = QuantityRequirement()


def quantity_requirement(phrases: Iterable[str]) -> QuantityRequirement:
    """Read one leg's requirement from its phrases."""
    phrases = list(phrases)
    return QuantityRequirement(
        named=frozenset().union(*(query_normalisation(p, strong=True) for p in phrases)),
        framing=frozenset().union(*(query_normalisation(p, strong=False) for p in phrases)),
    )


# The forms a `share_of` computes: the share or ratio of its whole.
SHARE_FORMS: frozenset[NamedNormalisation] = frozenset({"share", "rate"})


def share_spans_variable(variable: str, operations: Iterable[Operation]) -> bool:
    """Whether a `share_of` among `operations` has `variable` itself as its phrase, their
    words equal once casing, spacing and joining words (`JOINING_WORDS`) are set aside
    (`dfo_data_tools.indexes.code_index.tokens.word_tokens`): "the share of bilateral ODA" spans "share of
    bilateral ODA". Flow cues, conjunctions and "per" stay, so "share of aid to China" does
    not span "share of aid from China". The variable then names the share, and the part
    reads as the share's numerator measure: "share of bilateral ODA" asks for bilateral
    ODA."""
    words = _content_words(variable)
    return any(
        operation.verb == "share_of" and _content_words(operation.phrase) == words
        for operation in operations
    )


def _content_words(text: str) -> list[str]:
    """The casefolded words of `text` other than joining words."""
    return [
        word for token in word_tokens(text) if (word := token.text.casefold()) not in JOINING_WORDS
    ]


def share_numerator_requirement(
    variable: str, qualifier_phrases: Iterable[str]
) -> QuantityRequirement:
    """The requirement of a part whose `share_of` spans its `variable`
    (`share_spans_variable`): the variable's forms less the share and rate the operation
    computes (`SHARE_FORMS`), and every form its `qualifier_phrases` name, as
    `quantity_requirement` reads them. "share of bilateral ODA" names none, and a qualifier
    "as a percentage of GNI" beside it still names a share."""
    own = quantity_requirement([variable])
    beside = quantity_requirement(qualifier_phrases)
    return QuantityRequirement(
        named=(own.named - SHARE_FORMS) | beside.named,
        framing=(own.framing - SHARE_FORMS) | beside.framing,
    )


def with_stated_form(
    requirement: QuantityRequirement, stated: NamedNormalisation | None
) -> QuantityRequirement:
    """`requirement` with the form the quantity read stated (`stated`) joined, only when no
    wording pattern named a form: a pattern's reading outranks the model's."""
    if stated is None or requirement.named:
        return requirement
    return QuantityRequirement(
        named=frozenset({stated}), framing=requirement.framing | frozenset({stated})
    )


def serves_every_form(
    requirement: QuantityRequirement,
    shape: ShapeDraft,
    kinds: Mapping[str, DenominatorKind] | None = None,
) -> bool:
    """Whether `shape`'s class (`normalisation_class` under `kinds`) honours every form
    `requirement` names (`honours`), as the materialise gate has the elected shape:
    "incidence per capita" names a rate and a per-person form, and a rate that is not per
    person serves only one of them."""
    if not requirement.named:
        return True
    cls = normalisation_class(shape, kinds=kinds)
    return all(honours(shape, cls, named) for named in requirement.named)


@dataclass(frozen=True, slots=True)
class NamedDenominator:
    """The denominator a question names, as the quantity read chose it from the `StatVar`
    denominators the admissible shapes divide by: `ref`, or `None` when the read matched
    the base to none of them ("none of these"), and `base_words`, the question's words
    for the base, which the read quoted and the phrase grounds."""

    ref: GraphRef | None
    base_words: str


type DenominatorCheck = Literal["matches", "unverified", "refused"]


def _same_denominator(named: str, shape: ShapeDraft, stated: str) -> bool:
    """Whether denominator `named` is a base `shape`, which states `stated`, divides by:
    `stated` itself, its ratio family's base (`denominator_base`), and, for a shape that
    still spans its family's classes (`ShapeDraft.twin_families`), any class's denominator,
    each directly or as a twin in one equivalence cluster."""
    bases = {stated, denominator_base(shape) or stated}
    bases.update(
        key.measurement_denominator
        for key in shape.twin_families
        if key.measurement_denominator is not None
    )
    if named in bases:
        return True
    cluster = CLUSTER_BY_MEMBER.get(named)
    return cluster is not None and not bases.isdisjoint(cluster.members)


def check_denominator(shape: ShapeDraft, named: NamedDenominator) -> DenominatorCheck:
    """Have `shape` to the denominator the question names.

    A shape stating its base (`stated_denominator`: a resolved arc, or a schema term such as
    the ProvisionalNode `PerCapita`) `matches` when that base is the named denominator and
    is `refused` when the read named a different listed one. Under "none of these"
    (`named.ref` is `None`) it is `unverified`: the read matches the question's words to
    terse graph names, and an absent match proves nothing about the arc ("total government
    spending" against "Amount Of Economic Activity: Expenditure Activity, Government" flips
    on one capital letter). A shape whose arc resolves to no stated base, or that has no
    arc and classes as `other`, as UN and WHO ratios do, states its base only in its
    name, so it passes `unverified`. Any other shape with no arc, such as a level, divides
    by nothing and is `refused`: the question's grounded words name a base.

    A named denominator matches when it is the shape's denominator, its ratio family's base
    (`denominator_base`), or, for a shape still spanning its family's classes, any class's
    (`_same_denominator`), directly or as a member of one registered equivalence cluster
    (`CLUSTER_BY_MEMBER`): the share by creditor of the by-creditor PPG stock divides by the
    PPG stock the question names, the aggregate share does not divide by the by-creditor
    stock, and a ratio is unit-free, so the cluster's currency does not matter. Only this
    check reads the cluster. The elections compare denominators by base
    (`denominator_meaning`).
    """
    denominator = stated_denominator(shape)
    if denominator is not None:
        if named.ref is None:
            return "unverified"
        return "matches" if _same_denominator(named.ref.ref, shape, denominator) else "refused"
    if shape.meas_denom_unresolved:
        return "unverified"
    return "unverified" if normalisation_class(shape) == "other" else "refused"


def serves_quantity(
    requirement: QuantityRequirement,
    named: NamedDenominator | None,
    shape: ShapeDraft,
    kinds: Mapping[str, DenominatorKind] | None = None,
) -> bool:
    """Whether `shape` serves a leg's whole quantity: a class that honours every form
    `requirement` names (`serves_every_form`) and, when the question names a denominator
    (`named`), one `check_denominator` does not refuse. The materialise gate has the
    elected shape to it, and the alternate guard checks every alternate against it."""
    if not serves_every_form(requirement, shape, kinds):
        return False
    return named is None or check_denominator(shape, named) != "refused"


class QuantityOutput(BaseModel):
    """The form and denominator the variable phrase names, each null when it names none,
    and the phrase's words that name the denominator."""

    base_words: str | None = Field(
        default=None,
        description=(
            "The words of the variable phrase that name the base a ratio or share divides "
            'by, copied exactly as the phrase spells them ("GDP" in "debt to GDP"); null '
            "when the phrase names no base, or only people or area."
        ),
    )
    denominator_index: int | None = Field(
        default=None,
        description=(
            "Index into the numbered DENOMINATORS list of the base base_words name; the "
            'index of "none of these" when they name a base no entry is; null when '
            "base_words is null."
        ),
    )
    stated_form: QuantityForm | None = Field(
        default=None,
        description=(
            "The normalised form the variable phrase asks for; null when it asks for a "
            "plain amount or count."
        ),
    )


def _denominator_index(base: str, denominators: Sequence[GraphRef]) -> int:
    """The index in `denominators` of the one `base` names, else `len(denominators)`, the
    "none of these" entry. A name matches a denominator's label whole, case-folded, or as
    its opening words before a space or parenthesis when one label alone opens so. Failing
    both, a base that is wholly a declared measure's name (`_declared_measures`: "GDP",
    "gross domestic product", the acronym "GNI") matches the one denominator whose label
    names that measure, so "GDP" names "Nominal gross domestic product"."""
    name = normalize(base)
    labels = [normalize(ref.label or ref.ref) for ref in denominators]
    exact = [i for i, label in enumerate(labels) if label == name]
    if exact:
        return exact[0]
    opening = [i for i, label in enumerate(labels) if label.startswith((f"{name} ", f"{name}("))]
    if len(opening) == 1:
        return opening[0]
    if measures := _declared_measures(base, whole=True):
        named = [
            i
            for i, ref in enumerate(denominators)
            if measures & _declared_measures(ref.label or ref.ref)
        ]
        if len(named) == 1:
            return named[0]
    return len(denominators)


def _declared_measures(text: str, *, whole: bool = False) -> frozenset[MeasurePartitionLabel]:
    """The declared measures `text` names (`declared_measures_named`), each the label or
    noun of the bound release; under `whole`, only those a name spanning all of `text`
    names."""
    stripped = text.strip()
    return frozenset(
        entry
        for named in declared_measures_named(stripped)
        if not whole or (0, len(stripped)) in named.occurrences
        for entry in named.alternatives
    )


# The words before a base in a measure's text: "to" ("debt to GDP", "relative to GNI") or a
# share word and "of" ("% of GDP", "as a share of GNI").
_BASE_CUE_RE = re.compile(
    r"(?:\bto|(?:%|\b(?:shares?|percent|percentages?|proportions?|fractions?))\s+of)\s*$",
    re.IGNORECASE,
)


def measure_text_base(variable: str, denominators: Sequence[GraphRef]) -> QuantityOutput:
    """The base `variable`, a measure's text posted with no quantity, names: the one
    declared measure it names straight after "to" or a share word and "of"
    (`_BASE_CUE_RE`), matched to `denominators` as a posted base is (`_denominator_index`),
    with no form. "debt to GDP" names GDP and "GDP per capita" names no base. A text naming
    none, or more than one, reads as a plain amount (`QuantityOutput()`)."""
    spaced = variable.replace("-", " ")
    bases = [
        variable[start:end]
        for named in declared_measures_named(variable)
        for start, end in named.occurrences
        if _BASE_CUE_RE.search(spaced[:start])
    ]
    if len(bases) != 1:
        return QuantityOutput()
    (base,) = bases
    return QuantityOutput(base_words=base, denominator_index=_denominator_index(base, denominators))


def posted_quantity_answer(
    quantity: ParsedQuantity | None, denominators: Sequence[GraphRef], *, variable: str
) -> QuantityOutput:
    """The quantity a part posts, read over `denominators`: its form, its base as the
    quoted words, and the denominator the base names (`_denominator_index`). A part that
    posts none reads as a plain amount or count with only the base its measure text
    `variable` names (`measure_text_base`): the parser service leaves `quantity` out
    exactly when it read the measure so."""
    if quantity is None:
        return measure_text_base(variable, denominators)
    if quantity.base is None:
        return QuantityOutput(stated_form=quantity.form)
    return QuantityOutput(
        stated_form=quantity.form,
        base_words=quantity.base,
        denominator_index=_denominator_index(quantity.base, denominators),
    )
