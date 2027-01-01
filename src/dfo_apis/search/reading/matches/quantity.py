"""Read the quantity a query names and the one a shape serves, and match the two.

The request side names a normalisation (per person, numbered per-head base, per area, rate, share)
or a denominator. The shape side classes the five-tuple's denominator from schema terms or, for a
`StatVar` denominator, from its arcs read in one batch. Classes of a ratio family divide by one
base.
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
from dfo_apis.search.models.request import Operation, ParsedQuantity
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

PER_AREA_DENOMINATOR = "area"


def schema_denominator_kind(denominator: str) -> DenominatorKind | None:
    if is_per_head_denominator(denominator):
        return "person"
    if denominator == PER_AREA_DENOMINATOR:
        return "area"
    return None


def shape_denominator_kind(shape: ShapeDraft) -> DenominatorKind | None:
    """The kind of schema term `shape` divides by, else None.

    Read from the arc's dcid even when unresolved: base Data Commons has `PerCapita` as a
    ProvisionalNode.
    """
    denominator = shape.meas_denom_dcid
    return schema_denominator_kind(denominator) if denominator is not None else None


def denominator_base(shape: ShapeDraft) -> str | None:
    """For a class of a ratio family, the base class's denominator, else the shape's arc."""
    denominator = shape.meas_denom_dcid
    if denominator is None or shape.meas_denom_unresolved or not is_role_bearing(shape):
        return denominator
    ratio = ratio_twins_of(shape_five_tuple(shape))
    return ratio.base.denominator if ratio is not None else denominator


def denominator_meaning(shape: ShapeDraft) -> DenominatorKind | tuple[str | None, bool]:
    """Equal for two shapes exactly when they divide by one base; `Count_Person` and `PerCapita` are
    one.
    """
    kind = shape_denominator_kind(shape)
    if kind is not None:
        return kind
    return denominator_base(shape), shape.meas_denom_unresolved


def stated_denominator(shape: ShapeDraft) -> str | None:
    """A schema term counts even when unresolved."""
    if shape.meas_denom_unresolved and shape_denominator_kind(shape) is None:
        return None
    return shape.meas_denom_dcid


def denominator_kind_from_arcs(arcs: dict | None) -> DenominatorKind:
    """Constraint arcs such as age or sex leave a person count a person count."""
    if arcs is None:
        return "unknown"
    measured = dcids_for(arcs, "measuredProperty")
    if measured == ["area"]:
        return "area"
    if measured == ["count"] and dcids_for(arcs, "populationType") == ["Person"]:
        return "person"
    return "other"


def statvar_denominators(shapes: Iterable[ShapeDraft]) -> list[str]:
    """A shape spanning its ratio family's classes contributes each class's denominator, base first."""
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
    kind: DenominatorKind
    name: str | None
    pairs: tuple[tuple[str, str], ...] = ()


def _measure_pairs(arcs: dict) -> tuple[tuple[str, str], ...]:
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
    """Schema-term denominators are left out, and no read happens when none remains."""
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


# Measured properties whose plain values are amounts.
_LEVEL_PROPERTIES = frozenset(
    {"count", "amount", "amountMobilised", "attributedAmount", "grantEquivalent", "valueAdded"}
)
_LEVEL_STAT_TYPES = frozenset({"measuredValue", ""})
# Add new per-head nouns here. The regex reads this tuple.
_PER_HEAD_NOUNS = ("capita", "person", "head", "inhabitant", "resident", "citizen")

# Bare `per`, `per year`, `per cent`, plurals and numbered bases do not match.
_PER_CAPITA_FRAMING_RE = re.compile(r"\bper\s+(?:" + "|".join(_PER_HEAD_NOUNS) + r")\b|\bcapita\b")

# A whole phrase naming a per-person rate base; group `count` is its number.
PER_HEAD_RATE_BASE_RE = re.compile(
    r"per\s+(?:(?P<count>\d[\d,]*)\s+)?"
    r"(?:capita|head|people|persons?|inhabitants?|residents?|population)",
    re.IGNORECASE,
)

_RATE_TERMS_RE = re.compile(r"\b(?:rates?|ratios?|incidence)\b")
_SHARE_TERMS = r"\b(?:proportions?|percentages?|percent|shares?)\b|%"
_SHARE_TERMS_RE = re.compile(_SHARE_TERMS)
# `²` is a token, so `km²` reads as `km`, `²`.
_FRAMING_TOKEN_RE = re.compile(r"[a-z]+|\d+|[/²]")

_DENSITY_STEM = "dens"

_AREA_UNITS = frozenset({"ha", "hectare", "hectares", "acre", "acres"})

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

_SQUARE_MARKERS = frozenset({"square", "sq", "squared"})

_GLUED_SQUARE_UNITS = frozenset(
    marker + unit for marker in _SQUARE_MARKERS for unit in _LENGTH_UNITS
)

# Exact tokens only, so `m3` and `km20` stay distances and volumes.
_SQUARE_EXPONENTS = frozenset({"2", "²"})

_AREA_NOUNS = frozenset({"area", "areas"})

_AREA_DIVISORS = (("per",), ("per", "unit"), ("relative", "to"))


def _names_per_area_framing(variable_lower: str, *, strong: bool) -> bool:
    """Whether the lowercase phrase names density framing.

    Loose (`strong=False`) takes any area noun, as in "rural areas": a false match only admits one
    alternate. Strong needs "per", "per unit" or "relative to" before it, since a false match
    refuses every non-density alternate.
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


_FORM_WORDING_RES = (
    _PER_CAPITA_FRAMING_RE,
    PER_HEAD_RATE_BASE_RE,
    _RATE_TERMS_RE,
    _SHARE_TERMS_RE,
)


# A share of a base counts only when it closes the text.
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
    return bool(query_normalisation(text, strong=True))


def without_ratio(text: str) -> str | None:
    """The measure `text` names without its ratio.

    None when a ratio or no measure remains, or a condition follows what a share is of, which would
    be lost.
    """
    share = _CLOSING_SHARE_RE.search(text)
    if share is not None and _FURTHER_CONDITION_RE.search(share["base"]):
        return None
    left = _CLOSING_SHARE_RE.sub(" ", _PER_HEAD_PHRASE_RE.sub(" ", text))
    left = " ".join(re.sub(r"\(\s*\)", " ", left).split()).strip(" ,-")
    return None if left == text or names_ratio(left) or names_only_form(left) else left


def names_only_form(text: str) -> bool:
    """ "share of GDP" names GDP, while "per capita" names only a form. Bare "people" is not
    per-head.
    """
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
    """The normalisation class of a shape's five-tuple.

    A `StatVar` denominator takes the kind of its ratio family's base from `kinds`, else `other`;
    unresolved arcs are `unknown`.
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
    """Whether a shape of class `cls` reads the named normalisation.

    An unresolved arc contradicts nothing. A numbered per-head base may be unstated on an `other`
    measure (the SDG homicide rate), but a `series` names a non-person denominator.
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
    """`named` reads strong signals only and pins; `framing` also loose ones, which an alternate may
    honour.
    """

    named: frozenset[NamedNormalisation] = frozenset()
    framing: frozenset[NamedNormalisation] = frozenset()


def quantity_requirement(phrases: Iterable[str]) -> QuantityRequirement:
    phrases = list(phrases)
    return QuantityRequirement(
        named=frozenset().union(*(query_normalisation(p, strong=True) for p in phrases)),
        framing=frozenset().union(*(query_normalisation(p, strong=False) for p in phrases)),
    )


SHARE_FORMS: frozenset[NamedNormalisation] = frozenset({"share", "rate"})


def share_spans_variable(variable: str, operations: Iterable[Operation]) -> bool:
    """Whether a `share_of` spans `variable` itself, so the variable is the share's numerator.

    Flow cues, conjunctions and "per" stay, so "share of aid to China" does not span "share of aid
    from China".
    """
    words = _content_words(variable)
    return any(
        operation.verb == "share_of" and _content_words(operation.phrase) == words
        for operation in operations
    )


def _content_words(text: str) -> list[str]:
    return [
        word for token in word_tokens(text) if (word := token.text.casefold()) not in JOINING_WORDS
    ]


def share_numerator_requirement(
    variable: str, qualifier_phrases: Iterable[str]
) -> QuantityRequirement:
    """The variable's forms less share and rate, plus every form the qualifiers name."""
    own = quantity_requirement([variable])
    beside = quantity_requirement(qualifier_phrases)
    return QuantityRequirement(
        named=(own.named - SHARE_FORMS) | beside.named,
        framing=(own.framing - SHARE_FORMS) | beside.framing,
    )


def with_stated_form(
    requirement: QuantityRequirement, stated: NamedNormalisation | None
) -> QuantityRequirement:
    """A wording pattern's reading outranks the model's."""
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
    """Every named form must be honoured, as the materialise gate requires."""
    if not requirement.named:
        return True
    cls = normalisation_class(shape, kinds=kinds)
    return all(honours(shape, cls, named) for named in requirement.named)


@dataclass(frozen=True, slots=True)
class NamedDenominator:
    """`ref` is None when the read matched the base to no listed denominator."""

    ref: GraphRef | None
    base_words: str


type DenominatorCheck = Literal["matches", "unverified", "refused"]


def _same_denominator(named: str, shape: ShapeDraft, stated: str) -> bool:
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
    """Check `shape` against the denominator the question names.

    A stated base `matches` or is `refused`. Under "none of these", or where the base is only in the
    shape's name, it is `unverified`, since an absent match proves nothing. A shape dividing by
    nothing is `refused`. Only this check treats an equivalence cluster as one base.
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
    """The materialise gate and the alternate guard both use this."""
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
    """The index `base` names, else the "none of these" entry at `len(denominators)`."""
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
    stripped = text.strip()
    return frozenset(
        entry
        for named in declared_measures_named(stripped)
        if not whole or (0, len(stripped)) in named.occurrences
        for entry in named.alternatives
    )


_BASE_CUE_RE = re.compile(
    r"(?:\bto|(?:%|\b(?:shares?|percent|percentages?|proportions?|fractions?))\s+of)\s*$",
    re.IGNORECASE,
)


def measure_text_base(variable: str, denominators: Sequence[GraphRef]) -> QuantityOutput:
    """The base a measure's text names after "to" or "share of", else a plain amount."""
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
    """The parser service leaves `quantity` out exactly when it read the measure as a plain amount."""
    if quantity is None:
        return measure_text_base(variable, denominators)
    if quantity.base is None:
        return QuantityOutput(stated_form=quantity.form)
    return QuantityOutput(
        stated_form=quantity.form,
        base_words=quantity.base,
        denominator_index=_denominator_index(quantity.base, denominators),
    )
