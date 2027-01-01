"""Map unit text to `{currency, prices, base_year}` or a typed refusal, purely and
deterministically.

Every token must match, and ambiguous currencies refuse with alternatives. A year beside a currency
or "prices" implies constant prices, while a bare year is a time window and refuses. Unnamed members
are completed from declared defaults and marked `declared_default`. Only request values enter the
hash, and `LEXICON_VERSION` accompanies every outcome.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

from dfo_spec_kit import identity

from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.identity import (
    IdentityCurrency,
    IdentityCurrencyRole,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.reading.words.unit_lexicon import (
    AMBIGUOUS_CURRENCY_NAMES,
    AMBIGUOUS_ISO_CODES,
    CONNECTIVE_WORDS,
    CURRENCY_ALIASES,
    LEXICON_VERSION,
    MAX_PHRASE_WORDS,
    MAX_YEAR,
    MIN_YEAR,
    PRICE_BASIS_PHRASES,
    ROLE_CURRENCY_PHRASES,
    UNSUPPORTED_PHRASES,
    fold_marks,
)
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_SINGULAR_NOUNS
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun

__all__ = [
    "LEXICON_VERSION",
    "BindOutcome",
    "BoundUnitRequest",
    "CurrencyAlternative",
    "PricesKind",
    "RequestBasis",
    "UnitDefaultPolicy",
    "UnitDefaultPolicyError",
    "UnitNotResolved",
    "UnitRequestUnsupported",
    "bind_unit_text",
    "names_unit_request",
    "unit_text_naming",
    "with_unit_lexicon_version",
]

# `fallback` is never emitted here but a resubmitted spec can include it.
RequestBasis = Literal["bound", "declared_default", "fallback"]

# The contract's completion rule in every deployment.
_DEFAULT_PRICES: PricesKind = "current"


class UnitDefaultPolicyError(ValueError):
    def __init__(self, member: str, message: str) -> None:
        self.member = member
        super().__init__(message)


@dataclass(frozen=True)
class UnitDefaultPolicy:
    """The declared sources for members the text leaves open.

    `base_year` is called only for a constant-price ask with no year. Its exception propagates, so a
    source that cannot establish the year refuses the request.
    """

    currency: str
    base_year: Callable[[], int]

    def __post_init__(self) -> None:
        if self.currency not in ISO_4217_CODES:
            raise UnitDefaultPolicyError(
                "currency",
                f"UnitDefaultPolicy.currency must be a registered ISO 4217 code; "
                f"got {self.currency!r}",
            )


@dataclass(frozen=True)
class BoundUnitRequest:
    currency: str | IdentityCurrencyRole
    prices: PricesKind
    base_year: int | None
    request_basis: dict[str, RequestBasis]
    lexicon_version: str
    request_hash: str
    code: Literal["bound"] = "bound"

    def as_wire_request(self) -> dict[str, object]:
        """The member set `dfo_spec_kit.identity` validates, `base_year` only when prices are
        constant.
        """
        return _wire_request_dict(self.currency, self.prices, self.base_year)


@dataclass(frozen=True)
class CurrencyAlternative:
    """`currency` is the value a caller resubmits."""

    currency: IdentityCurrency
    label: str


@dataclass(frozen=True)
class UnitNotResolved:
    """Text doors return it as `no_data`."""

    message: str
    alternatives: tuple[CurrencyAlternative, ...] = ()
    lexicon_version: str = LEXICON_VERSION
    code: Literal["unit_not_resolved"] = "unit_not_resolved"


@dataclass(frozen=True)
class UnitRequestUnsupported:
    """Text doors return HTTP 200 `unsupported`."""

    message: str
    lexicon_version: str = LEXICON_VERSION
    code: Literal["unit_request_unsupported"] = "unit_request_unsupported"


BindOutcome = BoundUnitRequest | UnitNotResolved | UnitRequestUnsupported


_DASH_TRANSLATION = str.maketrans(dict.fromkeys("‐‑‒–—−", "-"))


def normalise(text: str, *, casefold: bool = True) -> str:
    normalised = fold_marks(text).translate(_DASH_TRANSLATION)
    if casefold:
        normalised = normalised.casefold()
    normalised = normalised.replace(".", "")
    # Apostrophes and the Tongan okina go, so possessives and "pa'anga" match plain spellings.
    normalised = normalised.replace("'", "").replace("’", "").replace("\u02bb", "")
    normalised = normalised.replace("-", " ").replace("_", " ")
    return normalised


_TOKEN_RE = re.compile(r"[$€£¥₹₩%]|[0-9]+|[a-z]+", re.IGNORECASE)

_SEPARATOR_CHARACTERS = " \t\n\r\v\f,()[]{}:;/"
_SEPARATOR_RE = re.compile(f"[{re.escape(_SEPARATOR_CHARACTERS)}]+")


def tokenise(normalised: str) -> list[str]:
    return _TOKEN_RE.findall(normalised)


def _split_erasure(text: str) -> list[str]:
    return [run for run in _SEPARATOR_RE.split(text) if run]


def _erased_spans(normalised: str) -> list[str]:
    erased: list[str] = []
    pos = 0
    for match in _TOKEN_RE.finditer(normalised):
        erased.extend(_split_erasure(normalised[pos : match.start()]))
        pos = match.end()
    erased.extend(_split_erasure(normalised[pos:]))
    return erased


@dataclass(frozen=True)
class _ClassifyOutcome:
    currencies: tuple[str, ...]
    price_bases: tuple[str, ...]
    years: tuple[int, ...]
    unresolved: tuple[str, ...]
    unsupported_reason: str | None
    ambiguous_alternatives: tuple[str, ...] = ()
    base_year_cue: bool = False
    prices_token: bool = False
    role_currency_mentions: tuple[str, ...] = ()
    # Tokens a refusal's alternatives replace: the first ambiguous, else first "beside", mention.
    choice_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class _LookupHit:
    kind: Literal["unsupported", "currency", "ambiguous_currency", "price_basis", "role_currency"]
    value: str = ""
    alternatives: tuple[str, ...] = ()


def _phrase_lookup(phrase: str) -> _LookupHit | None:
    if phrase in UNSUPPORTED_PHRASES:
        return _LookupHit("unsupported", UNSUPPORTED_PHRASES[phrase])
    if phrase in CURRENCY_ALIASES:
        return _LookupHit("currency", CURRENCY_ALIASES[phrase])
    if phrase in AMBIGUOUS_CURRENCY_NAMES:
        return _LookupHit("ambiguous_currency", alternatives=AMBIGUOUS_CURRENCY_NAMES[phrase])
    if phrase in PRICE_BASIS_PHRASES:
        return _LookupHit("price_basis", PRICE_BASIS_PHRASES[phrase])
    if phrase in ROLE_CURRENCY_PHRASES:
        return _LookupHit("role_currency", ROLE_CURRENCY_PHRASES[phrase])
    upper = phrase.upper()
    if upper in ISO_4217_CODES:
        if upper in AMBIGUOUS_ISO_CODES:
            return _LookupHit("ambiguous_currency", alternatives=(upper,))
        return _LookupHit("currency", upper)
    return None


def _currency_alternative(code: str) -> CurrencyAlternative:
    return CurrencyAlternative(currency=code, label=CURRENCY_SINGULAR_NOUNS.get(code, code))


def _role_alternative(role: EntityRoleKey) -> CurrencyAlternative:
    return CurrencyAlternative(currency=IdentityCurrencyRole(role=role), label=axis_noun(role))


def _is_year_token(token: str) -> bool:
    return len(token) == 4 and token.isdigit() and MIN_YEAR <= int(token) <= MAX_YEAR


def classify(tokens: list[str]) -> _ClassifyOutcome:
    currencies: list[str] = []
    price_bases: list[str] = []
    years: list[int] = []
    unresolved: list[str] = []
    unsupported_reason: str | None = None
    ambiguous_alternatives: tuple[str, ...] = ()
    base_year_cue = False
    prices_token = False
    role_currency_mentions: list[str] = []
    ambiguous_span: tuple[int, int] | None = None
    beside_span: tuple[int, int] | None = None

    i = 0
    n = len(tokens)
    while i < n:
        max_len = min(MAX_PHRASE_WORDS, n - i)
        hit: _LookupHit | None = None
        matched_len = 0
        for length in range(max_len, 0, -1):
            phrase = " ".join(tokens[i : i + length])
            hit = _phrase_lookup(phrase)
            if hit is not None:
                matched_len = length
                break

        if hit is not None:
            if hit.kind == "currency":
                currencies.append(hit.value)
            elif hit.kind == "price_basis":
                price_bases.append(hit.value)
            elif hit.kind == "unsupported":
                if unsupported_reason is None:
                    unsupported_reason = hit.value
            elif hit.kind == "ambiguous_currency":
                if not ambiguous_alternatives:
                    ambiguous_alternatives = hit.alternatives
                    ambiguous_span = (i, matched_len)
            elif hit.kind == "role_currency":
                role_currency_mentions.append(hit.value)
                if hit.value == "beside" and beside_span is None:
                    beside_span = (i, matched_len)
            i += matched_len
            continue

        token = tokens[i]
        if token == "base" and i + 1 < n and tokens[i + 1] in ("year", "years"):
            base_year_cue = True
            i += 2
            continue
        if token == "prices":
            prices_token = True
            i += 1
            continue
        if token in CONNECTIVE_WORDS:
            i += 1
            continue
        if _is_year_token(token):
            years.append(int(token))
            i += 1
            continue
        unresolved.append(token)
        i += 1

    return _ClassifyOutcome(
        currencies=tuple(currencies),
        price_bases=tuple(price_bases),
        years=tuple(years),
        unresolved=tuple(unresolved),
        unsupported_reason=unsupported_reason,
        ambiguous_alternatives=ambiguous_alternatives,
        base_year_cue=base_year_cue,
        prices_token=prices_token,
        role_currency_mentions=tuple(role_currency_mentions),
        choice_span=ambiguous_span or beside_span,
    )


@dataclass(frozen=True)
class _Assembled:
    currency: str | IdentityCurrencyRole | None
    prices: PricesKind | None
    base_year: int | None


def assemble(
    outcome: _ClassifyOutcome, *, bound_roles: frozenset[EntityRoleKey] = frozenset()
) -> _Assembled | UnitNotResolved | UnitRequestUnsupported:
    if outcome.unsupported_reason is not None:
        return UnitRequestUnsupported(outcome.unsupported_reason)
    if outcome.unresolved:
        joined = ", ".join(repr(t) for t in outcome.unresolved)
        return UnitNotResolved(f"unrecognised unit token(s): {joined}")

    distinct_currencies = sorted(set(outcome.currencies))
    distinct_price_bases = sorted(set(outcome.price_bases))
    distinct_years = sorted(set(outcome.years))
    distinct_role_mentions = sorted(set(outcome.role_currency_mentions))

    if len(distinct_currencies) + len(distinct_role_mentions) > 1:
        # A role currency counts as a mention, so "USD" plus "local currency" is a conflict.
        named = ", ".join((*distinct_currencies, *distinct_role_mentions))
        return UnitNotResolved(
            f"multiple distinct currencies named ({named}); "
            "the request form carries exactly one currency"
        )
    if len(distinct_price_bases) > 1:
        return UnitNotResolved(
            "conflicting price basis named (both current and constant); "
            "the request form carries exactly one prices value"
        )
    if len(distinct_years) > 1:
        return UnitNotResolved(
            f"multiple distinct base years named ({', '.join(map(str, distinct_years))}); "
            "the request form carries at most one base_year"
        )
    if outcome.ambiguous_alternatives:
        return UnitNotResolved(
            "an ambiguous currency was named with no declared alias to resolve it",
            alternatives=tuple(
                _currency_alternative(code) for code in outcome.ambiguous_alternatives
            ),
        )

    role_currency: IdentityCurrencyRole | None = None
    if distinct_role_mentions:
        role_mention = distinct_role_mentions[0]
        if role_mention == "beside":
            if len(bound_roles) == 1:
                role_currency = IdentityCurrencyRole(role=next(iter(bound_roles)))
            elif not bound_roles:
                return UnitNotResolved(
                    "a role-relative currency phrase ('local currency'/'national "
                    "currency'/'own currency') was named, but the query binds no "
                    "entity to any role to read it from"
                )
            else:
                return UnitNotResolved(
                    "a role-relative currency phrase was named beside entities "
                    "bound on two roles, with no single role for it to mean",
                    alternatives=tuple(_role_alternative(role) for role in sorted(bound_roles)),
                )
        else:
            # Shape validation later checks the role is legal for the Spec.
            role_currency = IdentityCurrencyRole(role=cast("EntityRoleKey", role_mention))

    currency: str | IdentityCurrencyRole | None = (
        distinct_currencies[0] if distinct_currencies else role_currency
    )
    # `PRICE_BASIS_PHRASES` values are pinned to `PricesKind` by a test, hence the cast.
    prices: PricesKind | None = cast(
        "PricesKind | None", distinct_price_bases[0] if distinct_price_bases else None
    )
    year = distinct_years[0] if distinct_years else None

    if prices == "current" and year is not None:
        return UnitNotResolved(
            "a base year was named alongside current prices; base_year is only "
            "valid when prices is constant"
        )

    if outcome.base_year_cue and year is None:
        return UnitNotResolved(
            "a base year was named ('base year'/'base years') without supplying one"
        )

    if prices is None and year is not None:
        if currency is not None or outcome.prices_token:
            prices = "constant"
        else:
            # A bare year is time intent.
            return UnitNotResolved(
                "a bare year names a time window, not a price basis; pair it "
                "with a currency, a price-basis keyword, or the word "
                "'prices' to bind a base year"
            )

    base_year = year if prices == "constant" else None

    if currency is None and prices is None and base_year is None:
        return UnitNotResolved("the phrase named no currency, price basis, or base year to bind")

    return _Assembled(currency=currency, prices=prices, base_year=base_year)


def _currency_wire_value(currency: str | IdentityCurrencyRole) -> object:
    if isinstance(currency, IdentityCurrencyRole):
        return {"role": currency.role}
    return currency


def _wire_request_dict(
    currency: str | IdentityCurrencyRole, prices: PricesKind, base_year: int | None
) -> dict[str, object]:
    request: dict[str, object] = {"currency": _currency_wire_value(currency), "prices": prices}
    if base_year is not None:
        request["base_year"] = base_year
    return request


def _hash_completed_request(
    currency: str | IdentityCurrencyRole, prices: PricesKind, base_year: int | None
) -> str:
    canonical = identity.canonicalize(_wire_request_dict(currency, prices, base_year))
    digest = hashlib.sha256(canonical).hexdigest()
    return f"unit_{digest[:32]}"


def _validate_completed_request(
    currency: str | IdentityCurrencyRole, prices: PricesKind, base_year: int | None
) -> None:
    doc = {
        "identity_version": identity.IDENTITY_VERSION,
        # A minimal pin-arm shape lets the identity core validate the request.
        "shape": {"kind": "stat_var", "id": "UnitBindValidation"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
        "facets": {
            "unit": {
                "state": "value",
                "request": _wire_request_dict(currency, prices, base_year),
            }
        },
    }
    identity.validate_identity_core(doc)


def complete(assembled: _Assembled, *, policy: UnitDefaultPolicy) -> BoundUnitRequest:
    basis: dict[str, RequestBasis] = {}

    def _member[T](name: str, bound_value: T | None, complete: Callable[[], T]) -> T:
        if bound_value is not None:
            basis[name] = "bound"
            return bound_value
        basis[name] = "declared_default"
        return complete()

    currency = _member("currency", assembled.currency, lambda: policy.currency)
    prices = _member("prices", assembled.prices, lambda: _DEFAULT_PRICES)
    base_year = (
        _member("base_year", assembled.base_year, policy.base_year)
        if prices == "constant"
        else None
    )

    _validate_completed_request(currency, prices, base_year)
    return BoundUnitRequest(
        currency=currency,
        prices=prices,
        base_year=base_year,
        request_basis=basis,
        lexicon_version=LEXICON_VERSION,
        request_hash=_hash_completed_request(currency, prices, base_year),
    )


def with_base_year(bound: BoundUnitRequest, base_year: int) -> BoundUnitRequest:
    """The basis stays, since the text still names no year."""
    return replace(
        bound,
        base_year=base_year,
        request_hash=_hash_completed_request(bound.currency, bound.prices, base_year),
    )


def _parse(
    text: str, *, bound_roles: frozenset[EntityRoleKey]
) -> _Assembled | UnitNotResolved | UnitRequestUnsupported:
    normalised = normalise(text)
    outcome = classify(tokenise(normalised))
    if erased := _erased_spans(normalised):
        outcome = replace(outcome, unresolved=outcome.unresolved + tuple(erased))
    return assemble(outcome, bound_roles=bound_roles)


def bind_unit_text(
    text: str,
    *,
    policy: UnitDefaultPolicy,
    bound_roles: frozenset[EntityRoleKey] = frozenset(),
) -> BindOutcome:
    """Parse and complete one unit phrase.

    Whatever `policy.base_year` raises propagates. There is no length cap, so a caller exposing this
    to request bodies must enforce one.
    """
    assembled = _parse(text, bound_roles=bound_roles)
    if not isinstance(assembled, _Assembled):
        return assembled
    return complete(assembled, policy=policy)


def _phrases_naming(currency: IdentityCurrency) -> list[str]:
    if isinstance(currency, str):
        code = [] if currency in AMBIGUOUS_ISO_CODES else [currency]
        aliases = [alias for alias, named in CURRENCY_ALIASES.items() if named == currency]
        return [*code, *aliases]
    return [phrase for phrase, role in ROLE_CURRENCY_PHRASES.items() if role == currency.role]


def unit_text_naming(text: str, currency: IdentityCurrency) -> str | None:
    """`text` with its ambiguous words replaced by ones naming `currency`, or None if the result
    does not bind it.
    """
    tokens = tokenise(normalise(text))
    span = classify(tokens).choice_span
    if span is None:
        return None
    start, length = span
    for words in _phrases_naming(currency):
        named = " ".join([*tokens[:start], words, *tokens[start + length :]])
        parsed = _parse(named, bound_roles=frozenset())
        if isinstance(parsed, _Assembled) and parsed.currency == currency:
            return named
    return None


def names_price_basis(text: str) -> bool:
    return bool(classify(tokenise(normalise(text))).price_bases)


def currencies_named(text: str) -> tuple[str, ...]:
    """An ambiguous name gives none."""
    return classify(tokenise(normalise(text))).currencies


# Data Commons and the World Bank write "local currency units" as these letters.
_LOCAL_CURRENCY_UNITS = "lcu"


def local_currency_named(text: str) -> tuple[bool, PricesKind | None]:
    tokens = tokenise(normalise(text))
    outcome = classify(tokens)
    prices = set(outcome.price_bases)
    return (
        "beside" in outcome.role_currency_mentions or _LOCAL_CURRENCY_UNITS in tokens,
        cast("PricesKind", prices.pop()) if len(prices) == 1 else None,
    )


def names_unit_request(text: str) -> bool:
    """Whether `bind_unit_text` binds `text` with no roles bound."""
    return isinstance(_parse(text, bound_roles=frozenset()), _Assembled)


@dataclass(frozen=True, slots=True)
class UnitMembers:
    currency: str | None
    prices: str | None
    base_year: int | None


def unit_members(text: str) -> UnitMembers | None:
    """A year here is the base year of its prices."""
    if not names_unit_request(text):
        return None
    read = classify(tokenise(normalise(text)))
    return UnitMembers(
        currency=next(iter(read.currencies), None),
        prices=next(iter(read.price_bases), None),
        base_year=next(iter(read.years), None),
    )


def split_unit_phrases(phrases: Sequence[str]) -> tuple[str | None, list[str]]:
    """Split phrases into unit text and the rest.

    Phrases join in query order while the whole still binds, so a conflicting second phrase or a
    bare year ("in 2020") stays dropped.
    """
    claimed: list[str] = []
    rest: list[str] = []
    for phrase in phrases:
        if names_unit_request(phrase) and names_unit_request(" ".join([*claimed, phrase])):
            claimed.append(phrase)
        else:
            rest.append(phrase)
    return (" ".join(claimed) or None), rest


def with_unit_lexicon_version(spec: Spec, outcome: BoundUnitRequest) -> Spec:
    """A same-shape merge requires members to share the version."""
    return spec.model_copy(
        update={"resolved": spec.resolved.stating_unit_lexicon_version(outcome.lexicon_version)}
    )
