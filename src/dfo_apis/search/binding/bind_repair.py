"""Apply declared defaults to draft bindings, and read the slots they bind.

``apply_declared_defaults`` binds an open slot to its declared default code when the
variable, the raw query or another binding triggers it, ``apply_shape_slot_defaults``
binds the code index's default for a slot of a population type, ``apply_broad_readings``
reads a bound value as the broader value the code index declares for it, and
``apply_named_exclusions`` binds a value whose label a stretch of the query that leaves
something out writes word for word. The helpers that
match a value's label as a whole word outside a negation or exclusion serve the bind phase
too, and so does the test of whether a part states a word a dataset declares
(`word_stated`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.binding.bind import SlotBindingDraft
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.reading.matches.qualifier_match import (
    CONNECTIVES,
    UNION_CONNECTIVES,
    QualifierMatch,
    QualifierTie,
    names_plain_name,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS, INTERJECTION, NEGATORS
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    DeclaredDefault,
    ShapeSlotDefault,
)
from dfo_data_tools.indexes.code_index.tokens import tokenize, word_tokens

if TYPE_CHECKING:
    from dfo_apis.search.reading.model_reads.exclusion_read import LeftOut


def _label_named_in_text(label: str, text: str) -> bool:
    """Match case-insensitive whole words, keeping ``Male`` separate from ``female``."""
    pattern = r"\b" + re.escape(label) + r"\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


_NEGATION_WINDOW_WORDS = 3
_EXCLUSION_PHRASES = (
    "excluding",
    "exclude",
    "excludes",
    "except",
    "without",
    "other than",
    "rather than",
    "excl",
)


def _cut_at_interjection(prefix: str) -> str:
    """The part of `prefix` after its last interjection (`function_words.INTERJECTION`)."""
    matches = list(INTERJECTION.finditer(prefix))
    return prefix[matches[-1].end() :] if matches else prefix


def _prefix_negated(prefix: str) -> bool:
    """Whether a negator or exclusion phrase sits among the last three words of `prefix`,
    or a fused or spaced ``non`` ends it."""
    if re.search(r"\bnon[\s-]*$", prefix, re.IGNORECASE):
        return True
    prefix_words = re.findall(r"[\w']+", prefix)
    window_text = " ".join(prefix_words[-_NEGATION_WINDOW_WORDS:]).lower()
    for negator in NEGATORS:
        if re.search(r"\b" + re.escape(negator) + r"\b", window_text):
            return True
    for phrase in _EXCLUSION_PHRASES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", window_text):
            return True
    return False


def _label_negated_in_text(label: str, text: str) -> bool:
    """Treat the first whole-word match as evidence against a value in a negation or exclusion.

    Check negators and exclusion phrases within the preceding three words, plus a
    fused or spaced ``non`` prefix. A negator that opens a sentence and a clause mark
    closes (`function_words.INTERJECTION`, "no, ...") negates nothing after it. Later
    matches require separate calls.
    """
    pattern = r"\b" + re.escape(label) + r"\b"
    match = re.search(pattern, text, re.IGNORECASE)
    if match is None:
        return False
    return _prefix_negated(_cut_at_interjection(text[: match.start()]))


def _label_has_negated_occurrence(label: str, text: str) -> bool:
    """Whether any whole-word occurrence is negated, including mixed wording."""
    pattern = r"\b" + re.escape(label) + r"\b"
    return any(
        occurrence_negated(text, match.start(), match.end())
        for match in re.finditer(pattern, text, re.IGNORECASE)
    )


def occurrence_negated(text: str, start: int, end: int) -> bool:
    """Whether the occurrence of a word at `text[start:end]` is negated or excluded: a
    negator or exclusion phrase among the three words before it, or a fused or spaced
    ``non`` prefix. Other occurrences of the word in those three words are ignored."""
    label = text[start:end]
    pattern = r"\b" + re.escape(label) + r"\b"
    prefix = _cut_at_interjection(text[:start])
    prefix_words = list(re.finditer(r"[\w']+", prefix))
    context_start = prefix_words[-3].start() if len(prefix_words) >= 3 else 0
    context = re.sub(pattern, "", prefix[context_start:], flags=re.IGNORECASE)
    return _prefix_negated(context)


def word_stated(word: str, texts: Sequence[str]) -> bool:
    """Whether `texts`, a part's variable and typed qualifier phrases, state the casefolded
    `word`, one word or words joined by single spaces, as a modifier of the measure
    (`_modifies_the_measure`), with no occurrence in them negated or excluded
    (`_label_has_negated_occurrence`)."""
    if not any(_modifies_the_measure(word, text) for text in texts):
        return False
    return not any(_label_has_negated_occurrence(word, text) for text in texts)


def _modifies_the_measure(word: str, text: str) -> bool:
    """Whether the casefolded `word` is a run of whole words of `text` with nothing before
    it but other words of the measure phrase: no function word (`FUNCTION_WORDS`),
    connective (`CONNECTIVES`) or separator. "Bilateral" modifies the measure in "gross
    bilateral ODA disbursements" and in "bilateral aid for health", and "official development
    assistance" in "climate official development assistance". In "ODA net of bilateral
    flows" and "ODA, bilateral excluded" the word belongs to a clause that restricts the
    measure."""
    parts = word.split(" ")
    tokens = tokenize(text)
    for position, token in enumerate(tokens):
        folded = token.text.casefold()
        if token.kind != "word" or folded in FUNCTION_WORDS or folded in CONNECTIVES:
            return False
        if [t.text.casefold() for t in tokens[position : position + len(parts)]] == parts:
            return True
    return False


def _slot_open(binding: SlotBindingDraft) -> bool:
    """True when the slot is open. A ``requested_all`` slot keeps its full requested
    scope."""
    if binding.kind not in ("unbound", "absent") or binding.value_dcids:
        return False
    return binding.evidence != "requested_all"


def _slot_open_to_default(
    binding: SlotBindingDraft, shape_draft: ShapeDraft, code_system: str, default_code: str
) -> bool:
    """True when the slot is open and contains the declared code."""
    return _slot_open(binding) and _taxonomy_holds(shape_draft, code_system, default_code)


def _above_default_unnamed(
    binding: SlotBindingDraft,
    shape_draft: ShapeDraft,
    code_system: str,
    default_code: str,
    *,
    index: CodeIndex,
    named_codes: frozenset[str],
) -> tuple[str, ...]:
    """The values of the reply's `binding` broader than the declared default that the
    question does not name, in binding order, on a slot whose taxonomy has the default;
    empty when there are none.

    A code system that declares a default defines the subject of a question naming none of its codes: a DAC1 question that names no aid type asks about total ODA,
    ``DAC1AidType1010``. A proper ancestor of that default, such as ``DAC1AidType5``
    ("official and private flow"), is a broader and larger quantity, so a reply binding it
    for "total aid" answers a different question. Such a value is the question's only when
    it is one of `named_codes` or lies under one of them. A value at or under the default,
    or beside it, is the reply's to bind. A ``requested_all`` slot keeps its full
    requested scope.
    """
    if binding.kind not in ("value", "set") or binding.evidence == "requested_all":
        return ()
    if not _taxonomy_reads(shape_draft, code_system, default_code, index=index):
        return ()
    return tuple(
        value
        for value in binding.value_dcids
        if value != default_code
        and default_code in index.descendants(value)
        and not any(value in index.descendants(code) for code in named_codes)
    )


def _taxonomy_holds(shape_draft: ShapeDraft, property_dcid: str, value_dcid: str) -> bool:
    """Whether ``shape_draft`` has a slot on ``property_dcid`` whose taxonomy includes
    ``value_dcid``."""
    slot = next((s for s in shape_draft.slot_keys if s.property_dcid == property_dcid), None)
    if slot is None:
        return False
    taxonomy_values = (shape_draft.slot_taxonomy or {}).get(f"{slot.axis}:{property_dcid}", [])
    return value_dcid in taxonomy_values


def _taxonomy_reads(
    shape_draft: ShapeDraft, property_dcid: str, code: str, *, index: CodeIndex
) -> bool:
    """Whether ``shape_draft``'s slot on ``property_dcid`` has a code a binding of
    ``code`` reads (``CodeIndex.expansion``): the code itself or, in a system whose parent
    sums its children, a child. A parent that no `StatVar` declares, such as IATI's disbursements parent,
    matches the children in the shape."""
    return any(
        _taxonomy_holds(shape_draft, property_dcid, value) for value in index.expansion(code)
    )


def _some_binding_triggers_default(
    bindings: Sequence[SlotBindingDraft],
    scoping_dcids: frozenset[str],
    engine_authored_properties: frozenset[str],
) -> bool:
    """Find a query-derived ``value``/``mentioned`` binding under the default's scope.

    Ignore engine-authored properties because binding evidence defaults to ``mentioned``.
    """
    return any(
        b.property_dcid is not None
        and b.property_dcid not in engine_authored_properties
        and b.kind == "value"
        and b.evidence == "mentioned"
        and bool(b.value_dcids)
        and b.value_dcids[0] in scoping_dcids
        for b in bindings
    )


def _names_trigger_word(default_when_named: tuple[str, ...], text: str) -> bool:
    """Match a whole-word trigger outside negation or exclusion contexts.

    An empty list returns ``False``.

    The ``non-aid`` prefix excludes ``aid`` as a trigger.
    """
    return any(
        _label_named_in_text(word, text) and not _label_negated_in_text(word, text)
        for word in default_when_named
    )


def declared_default_words_named(text: str, *, index: CodeIndex) -> tuple[tuple[str, str], ...]:
    """Return named default triggers in declaration order, then ``when_named`` order.

    The response cache key includes these matches because equal extraction can produce
    different defaults from different query text.
    """
    return tuple(
        (code_system, word)
        for code_system, declaration in index.declarations.items()
        for default in declaration.defaults
        for word in default.when_named
        if _names_trigger_word((word,), text)
    )


type DefaultTrigger = Literal["when_named", "when_bound_under", "when_open"]
"""What fired a declared default (`apply_declared_defaults`): a ``when_named`` word of the
variable or the query text, a query-derived binding under a ``when_bound_under`` scope, or
the slot being open under a ``when_open`` default. A word that names the default is read
first, then a binding under its scope, so a ``when_open`` default the text also names
counts as fired by its word (`_default_triggered`)."""


def _beside_default_unnamed(
    binding: SlotBindingDraft,
    shape_draft: ShapeDraft,
    code_system: str,
    default: DeclaredDefault,
    *,
    index: CodeIndex,
    named_codes: frozenset[str],
    texts: Sequence[str | None],
) -> tuple[str, ...]:
    """The reply's values beside the declared `default` that its `when_named` word replaces,
    on a system whose bound code identifies the measure
    (`CodeSystemDeclaration.bound_code_names_measure`), where one of `texts` states a
    `when_named` word of the default (`word_stated`); empty otherwise.

    On such a system the bound code is the measure, so the measure word decides it.
    "disbursements" on IATI's shape names the disbursements parent of types 3, 4, 7 and 8,
    and a reply binding expenditure (type 4) for "IATI disbursements" answers another
    question. A ``value`` reply's one value is replaced when it lies neither at nor above
    the default and the question does not name it: it is none of `named_codes` and lies under
    none of them. A ``set`` reply is the binder's reading of a union ("disbursements and
    commitments"), where the word may follow its connective, so its legs beside the default stay
    and a leg under the default reads the default, since "disbursements" alone means the
    default's sum. On a system whose codes
    qualify the measure the reply's value stays, since "aid" is a noun private flows take too
    ("private aid") and so decides no CRS flow over the reply. A ``requested_all`` slot keeps
    its full requested scope.
    """
    declaration = index.declarations.get(code_system)
    if declaration is None or not declaration.bound_code_names_measure:
        return ()
    if binding.kind not in ("value", "set") or binding.evidence == "requested_all":
        return ()
    if not _taxonomy_reads(shape_draft, code_system, default.code, index=index):
        return ()
    stated = [text for text in texts if text is not None]
    if binding.kind == "value" and not any(
        word_stated(word, stated) for word in default.when_named
    ):
        return ()
    under_default = set(index.descendants(default.code)) - {default.code}
    return tuple(
        value
        for value in binding.value_dcids
        if value != default.code
        and default.code not in index.descendants(value)
        and (binding.kind == "value" or value in under_default)
        and not any(value in index.descendants(code) for code in named_codes)
    )


@dataclass(frozen=True, slots=True)
class FiredDefault:
    """A slot a declared default fired on (`apply_declared_defaults`): the slot's entry
    before the default, the default that fired, the reply's values above the default that
    it replaced (`_above_default_unnamed`), and the reply's values beside the default that
    a `when_named` word it fired on replaced (`_beside_default_unnamed`). Both are empty
    where the slot was open. `trigger` is what fired it (`DefaultTrigger`)."""

    entry: SlotBindingDraft
    default: DeclaredDefault
    replaced: tuple[str, ...] = ()
    replaced_beside: tuple[str, ...] = ()
    trigger: DefaultTrigger = "when_open"


def apply_declared_defaults(
    bindings: Sequence[SlotBindingDraft],
    shape_draft: ShapeDraft,
    *,
    index: CodeIndex,
    variable: str = "",
    query_text: str | None = None,
    query_qualifier_matches: tuple[QualifierMatch, ...] = (),
    query_qualifier_ties: tuple[QualifierTie, ...] = (),
    engine_authored_properties: frozenset[str] = frozenset(),
    pinned_properties: frozenset[str] = frozenset(),
    named_codes: frozenset[str] = frozenset(),
) -> tuple[list[SlotBindingDraft], list[FiredDefault]]:
    """Apply declared defaults to open slots when query evidence triggers them.

    The release's code index defines each default and its ``when_bound_under`` scopes or
    ``when_named`` words. A code system's defaults are tried in their declared order
    (``CodeSystemDeclaration.defaults``), and the first to fire binds the slot.
    ``query_text`` is the raw query only for a single-variable extraction, when trigger
    words can be attributed to this variable. Both it and the extracted ``variable`` can
    trigger a default.

    A slot must be open, have no ``requested_all`` evidence, have a code the default's
    binding reads in its taxonomy (``_taxonomy_reads``), and have no pin of the elected
    dataset. A slot the reply bound to values above the default that the question does not
    name (`_above_default_unnamed`, read against `named_codes`, the codes the question
    names) takes the default as an open one does: the default replaces exactly those values
    and the slot keeps the reply's others, so a set beside them stays bound. A default that
    fires on a `when_named` word stated as a modifier of the measure also replaces the
    reply's one value beside it that the question does not name, on a system whose bound
    code identifies the measure (`_beside_default_unnamed`). "IATI disbursements" with the reply
    on expenditure binds the disbursements parent, and a leg of a drafted set under the
    default reads the default. Wherever the default does not fire the slot keeps the
    reply's values. ``pinned_properties`` names the pins, and every row of that dataset
    has the pinned value, so the slot does not take any default. Any raw qualifier match or tie for
    that code system blocks the default, including unresolved ambiguity, save one: a
    ``when_named`` word a union connective joins to a match of the system
    (`_named_beside_match`) adds its code to the codes the slot includes, so "disbursements and expenditure" binds the
    disbursements parent beside type 4. The question names both, so the slot stays a named one and no fired default reports it. Otherwise
    either another query-derived ``value``/
    ``mentioned`` binding enters the declared scope on a non-engine-authored property, or
    the variable/query text names a ``when_named`` word outside negation or exclusion, or
    the default fires on every open slot (``when_open``).
    Exclude engine-authored properties from the binding trigger because their default
    evidence is ``mentioned``. Text triggers remain independent.

    A word a code system declares it has no vocabulary for
    (``CodeSystemDeclaration.no_vocabulary_terms``) gets the pipeline's separate
    ``qualifier_not_bound`` refusal. Every declaration reads the same original bindings, so
    trigger decisions are order-independent. The wire records fired defaults as ``declared_default``
    provenance. A fired default with a declared note states it (``defaulted_slot_notes``).
    one without warns only where the query identifies its slot (``defaulted_slots_named``).

    Returns the listified input and ``[]`` when unchanged. Otherwise returns the repaired
    bindings and each fired default (`FiredDefault`): the slot's pre-default entry and the
    reply values the default replaced. A joined code changes the bindings and reports no
    fired default. Iteration follows binding and declaration order.
    """
    bindings = list(bindings)

    fire: dict[int, tuple[DeclaredDefault, tuple[str, ...], tuple[str, ...], DefaultTrigger]] = {}
    join: dict[int, DeclaredDefault] = {}
    for code_system, declaration in index.declarations.items():
        if not declaration.defaults:
            continue
        target_index = next(
            (i for i, b in enumerate(bindings) if b.property_dcid == code_system), None
        )
        if target_index is None or code_system in pinned_properties:
            continue
        if any(row.code_system == code_system for tie in query_qualifier_ties for row in tie.rows):
            continue
        binding = bindings[target_index]
        matched = [m.matched_text for m in query_qualifier_matches if m.code_system == code_system]
        if matched:
            joined = _joined_default(
                declaration.defaults,
                binding,
                shape_draft,
                matched,
                index=index,
                texts=(variable, query_text),
            )
            if joined is not None:
                join[target_index] = joined
            continue
        for default in declaration.defaults:
            trigger = _default_triggered(
                default,
                bindings,
                index=index,
                texts=(variable, query_text),
                engine_authored_properties=engine_authored_properties,
            )
            if trigger is None:
                continue
            above = _above_default_unnamed(
                binding,
                shape_draft,
                code_system,
                default.code,
                index=index,
                named_codes=named_codes,
            )
            beside = (
                _beside_default_unnamed(
                    binding,
                    shape_draft,
                    code_system,
                    default,
                    index=index,
                    named_codes=named_codes,
                    texts=(variable, query_text),
                )
                if trigger == "when_named"
                else ()
            )
            if (
                above
                or beside
                or (
                    _slot_open(binding)
                    and _taxonomy_reads(shape_draft, code_system, default.code, index=index)
                )
            ):
                fire[target_index] = default, above, beside, trigger
                break

    if not fire and not join:
        return bindings, []

    result = list(bindings)
    defaulted: list[FiredDefault] = []
    for i, default in join.items():
        binding = result[i]
        result[i] = binding.model_copy(
            update={"kind": "set", "value_dcids": [*binding.value_dcids, default.code]}
        )
    for i, (default, above, beside, trigger) in fire.items():
        binding = result[i]
        code = default.code
        defaulted.append(
            FiredDefault(
                entry=binding,
                default=default,
                replaced=above,
                replaced_beside=beside,
                trigger=trigger,
            )
        )
        replaces = (*above, *beside)
        if not replaces:
            result[i] = binding.model_copy(update={"kind": "value", "value_dcids": [code]})
            continue
        values = list(
            dict.fromkeys(code if value in replaces else value for value in binding.value_dcids)
        )
        result[i] = binding.model_copy(
            update={
                "kind": "value" if len(values) == 1 else "set",
                "value_dcids": values,
                "evidence": "mentioned",
                "drafted_by": "engine",
            }
        )
    return result, defaulted


def _joined_default(
    defaults: Sequence[DeclaredDefault],
    binding: SlotBindingDraft,
    shape_draft: ShapeDraft,
    matched: Sequence[str],
    *,
    index: CodeIndex,
    texts: Sequence[str | None],
) -> DeclaredDefault | None:
    """The first of `defaults` whose `when_named` word one of `texts` joins by a union
    connective to a match's text in `matched` (`_named_beside_match`), where `binding` has
    values, none of them the default's code or above it, and the slot's taxonomy reads the
    code (`apply_declared_defaults`). "disbursements and expenditure" adds the disbursements
    parent to the type 4 "expenditure" binds, and the widening of the set reads each
    `StatVar` once (`options.population`). "OOF aid" does not add any ODA: no connective joins the words."""
    system = binding.property_dcid
    if system is None or binding.kind not in ("value", "set") or not binding.value_dcids:
        return None
    for default in defaults:
        if any(
            value == default.code or default.code in index.descendants(value)
            for value in binding.value_dcids
        ):
            continue
        if not _taxonomy_reads(shape_draft, system, default.code, index=index):
            continue
        if any(
            _names_trigger_word((word,), text) and _named_beside_match(word, matched, text)
            for word in default.when_named
            for text in texts
            if text is not None
        ):
            return default
    return None


def _named_beside_match(word: str, matched: Sequence[str], text: str) -> bool:
    """Whether `text` writes `word` and one of the texts in `matched` with union connectives
    alone (`UNION_CONNECTIVES`), at least one, between them, in either order."""
    tokens = [token.text.casefold() for token in tokenize(text)]
    target = [token.text.casefold() for token in tokenize(word)]
    others = [words for m in matched if (words := [t.text.casefold() for t in tokenize(m)])]

    def at(position: int, words: list[str]) -> bool:
        return position >= 0 and tokens[position : position + len(words)] == words

    for start in range(len(tokens)):
        if not at(start, target):
            continue
        after = start + len(target)
        gap = after
        while gap < len(tokens) and tokens[gap] in UNION_CONNECTIVES:
            gap += 1
        if gap > after and any(at(gap, other) for other in others):
            return True
        before = start
        while before > 0 and tokens[before - 1] in UNION_CONNECTIVES:
            before -= 1
        if before < start and any(at(before - len(other), other) for other in others):
            return True
    return False


def _default_triggered(
    default: DeclaredDefault,
    bindings: Sequence[SlotBindingDraft],
    *,
    index: CodeIndex,
    texts: Sequence[str | None],
    engine_authored_properties: frozenset[str],
) -> DefaultTrigger | None:
    """Which trigger fires `default` (`apply_declared_defaults`), or `None` where none
    does: ``when_named`` where one of `texts` names a `when_named` word, else
    ``when_bound_under`` where a query-derived binding enters its `when_bound_under` scope,
    else ``when_open`` where it fires on every open slot. A named word comes
    first, since only it replaces a reply's value beside the default
    (`_beside_default_unnamed`)."""
    if any(_names_trigger_word(default.when_named, text) for text in texts if text is not None):
        return "when_named"
    scoping_dcids = frozenset(
        dcid for scope in default.when_bound_under for dcid in index.descendants(scope)
    )
    if _some_binding_triggers_default(bindings, scoping_dcids, engine_authored_properties):
        return "when_bound_under"
    return "when_open" if default.when_open else None


def apply_named_exclusions(
    bindings: Sequence[SlotBindingDraft],
    shape_draft: ShapeDraft,
    *,
    exclusions: Sequence[LeftOut],
    pinned_properties: frozenset[str] = frozenset(),
) -> tuple[list[SlotBindingDraft], tuple[tuple[str, str, str], ...]]:
    """Bind each open slot of `shape_draft` that has a value whose graph label is, word for word,
    one of the `exclusions`: "without IMF credit" binds `WithoutIMFCredit` on
    `includesIMFCredit`. An open slot is as `_slot_open_to_default` reads it, and no pin of the
    elected dataset (`pinned_properties`) contains it. The label is the value's, so the
    answer leaves the phrase out by construction. A label whose every word lies in what the
    stretch leaves out (`LeftOut.things`, taken together) names the value it excludes, so it
    binds nothing.

    Returns the listified bindings, repaired, and each phrase they now bind with the property
    and value it binds.
    """
    result = list(bindings)
    if not exclusions:
        return result, ()
    labels = shape_draft.value_labels or {}
    phrases = {
        words: exclusion.phrase
        for exclusion in exclusions
        if not set(words := tuple(_folded_tokens(exclusion.phrase)))
        <= {word for thing in exclusion.things for word in _folded_tokens(thing)}
    }
    bound: list[tuple[str, str, str]] = []
    for i, binding in enumerate(result):
        prop = binding.property_dcid
        if prop is None or prop in pinned_properties:
            continue
        for value in (shape_draft.slot_taxonomy or {}).get(f"{binding.axis}:{prop}", ()):
            phrase = phrases.get(tuple(_folded_tokens(labels.get(value, ""))))
            if phrase is not None and _slot_open_to_default(binding, shape_draft, prop, value):
                result[i] = binding.model_copy(update={"kind": "value", "value_dcids": [value]})
                bound.append((phrase, prop, value))
                break
    return result, tuple(bound)


def _folded_tokens(text: str) -> list[str]:
    return [token.text.casefold() for token in word_tokens(text)]


def apply_shape_slot_defaults(
    bindings: Sequence[SlotBindingDraft],
    shape_draft: ShapeDraft,
    *,
    index: CodeIndex,
) -> tuple[list[SlotBindingDraft], list[SlotBindingDraft], list[ShapeSlotDefault]]:
    """Bind each open slot the code index declares a default for on ``shape_draft``'s
    ``populationType`` (``CodeIndex.shape_slot_defaults``).

    A slot takes its default under the conditions ``apply_declared_defaults`` puts on a slot:
    it is unbound or absent, has no ``requested_all`` evidence, and its taxonomy includes
    the default value. The availability read at the queried place must also have run
    (``ShapeDraft.place_available`` is true or false); where it failed, was skipped, or had
    no place to read (``None``), the slot stays open and the family's total answers. Where
    the read found data on some member but on none that has the default value
    (`_default_has_no_data`), the default is not applied either: the slot stays open, the
    total answers, and the default is returned as relaxed. A slot the binder gave a value
    keeps it.

    Returns the repaired bindings, the pre-default entries of the slots that took a default,
    and the defaults not applied for want of data, each in declaration order.
    """
    result = list(bindings)
    defaulted: list[SlotBindingDraft] = []
    relaxed: list[ShapeSlotDefault] = []
    if shape_draft.place_available is None:
        return result, defaulted, relaxed
    for default in index.shape_slot_defaults:
        if default.population_type != shape_draft.pop_type_dcid:
            continue
        target_index = next(
            (i for i, b in enumerate(result) if b.property_dcid == default.property_dcid), None
        )
        if target_index is None:
            continue
        if not _slot_open_to_default(
            result[target_index], shape_draft, default.property_dcid, default.value_dcid
        ):
            continue
        if _default_has_no_data(shape_draft, default):
            relaxed.append(default)
            continue
        defaulted.append(result[target_index])
        result[target_index] = result[target_index].model_copy(
            update={"kind": "value", "value_dcids": [default.value_dcid]}
        )
    return result, defaulted, relaxed


def apply_broad_readings(
    bindings: Sequence[SlotBindingDraft], shape_draft: ShapeDraft, *, index: CodeIndex
) -> tuple[list[SlotBindingDraft], list[BroadReading]]:
    """Read each bound value the code index declares a broad reading for
    (``CodeIndex.broad_readings``) as the broader value it declares.

    Replace `BroadReading.value_dcid` in a value or set binding with `BroadReading.reads_as`
    when the slot taxonomy includes the broader value. Keep the narrow value if the
    query explicitly binds `BroadReading.held_with`, shared by every variable under
    the narrow value, on `BroadReading.unless_bound`. Another value on that property
    ("publicly guaranteed government debt") leaves the broader reading in effect.
    A set that collapses to one value becomes a `value` binding.

    Returns the repaired bindings and the readings that fired, in declaration order.
    """
    result = list(bindings)
    fired: list[BroadReading] = []
    for reading in index.broad_readings:
        target_index = next(
            (
                i
                for i, b in enumerate(result)
                if b.property_dcid == reading.property_dcid
                and b.kind in ("value", "set")
                and reading.value_dcid in b.value_dcids
            ),
            None,
        )
        if target_index is None:
            continue
        if any(
            b.property_dcid == reading.unless_bound
            and b.kind in ("value", "set")
            and b.evidence == "mentioned"
            and reading.held_with in b.value_dcids
            for b in result
        ):
            continue
        if not _taxonomy_holds(shape_draft, reading.property_dcid, reading.reads_as):
            continue
        values = list(
            dict.fromkeys(
                reading.reads_as if value == reading.value_dcid else value
                for value in result[target_index].value_dcids
            )
        )
        result[target_index] = result[target_index].model_copy(
            update={"kind": "value" if len(values) == 1 else "set", "value_dcids": values}
        )
        fired.append(reading)
    return result, fired


def _default_has_no_data(shape_draft: ShapeDraft, default: ShapeSlotDefault) -> bool:
    """Whether the availability read found data at the queried place on some member of
    ``shape_draft`` and on none that matches ``default``'s value. False when the lookup does not return per-member coverage (``ShapeDraft.member_coverage`` is None), as for a role-bearing
    shape, where no member has data, since the default reading then has as much data as the
    total, and where a member with data has no arcs read, since it may have the value."""
    coverage = shape_draft.member_coverage
    if coverage is None:
        return False
    with_data = [sv for sv, places in coverage.items() if places]
    if not with_data:
        return False
    arcs = shape_draft.sv_arc_facts or {}
    # A member whose arcs were not read may have the value.
    return all(
        arcs.get(sv) and read_constraints(arcs[sv]).get(default.property_dcid) != default.value_dcid
        for sv in with_data
    )


def defaulted_slots_named(
    defaulted: Sequence[FiredDefault], *, index: CodeIndex, texts: Sequence[str]
) -> list[tuple[str, str]]:
    """Return ``(plain_name, default label)`` for each defaulted slot one of ``texts``
    names.

    ``defaulted`` has the fired defaults ``apply_declared_defaults`` returns. A text
    names a slot by its declared plain name, singular or plural (``names_plain_name``), so
    "top 5 aid flows" names the flow slot. A default fires only on a slot no operation and
    no ``requested_all`` claim opened, so each pair is a slot the query names and
    the answer fixed to one value. A default with a declared note, or one that replaced a
    reply's value (``FiredDefault.replaced``, ``FiredDefault.replaced_beside``), speaks
    through ``defaulted_slot_notes`` and is left out here.
    """
    named: list[tuple[str, str]] = []
    for fired in defaulted:
        declaration = index.declarations.get(fired.entry.property_dcid or "")
        if declaration is None or fired.default.note:
            continue
        if fired.replaced or fired.replaced_beside:
            continue
        if not any(names_plain_name(text, declaration.plain_name) for text in texts):
            continue
        named.append((declaration.plain_name, _code_label(fired.default.code, index=index)))
    return named


def defaulted_slot_notes(defaulted: Sequence[FiredDefault], *, index: CodeIndex) -> list[str]:
    """Return the notes of each fired default, in the order of ``defaulted``, the fired
    defaults ``apply_declared_defaults`` returns, whatever the query's words: for a default
    that replaced a reply's broader value (``FiredDefault.replaced``), a sentence naming the
    default and the value it replaced, so an override the question meant to avoid shows;
    for one whose named word replaced a reply's value beside it
    (``FiredDefault.replaced_beside``), a sentence naming the default as the question's and
    the value it replaced; for any other, its declared note (``DeclaredDefault.note``) where
    it includes one."""
    notes: list[str] = []
    for fired in defaulted:
        declaration = index.declarations.get(fired.entry.property_dcid or "")
        if declaration is None:
            continue
        label = _code_label(fired.default.code, index=index)
        plain_name = declaration.plain_name
        if fired.replaced:
            replaced = join_labels([_code_label(dcid, index=index) for dcid in fired.replaced])
            notes.append(
                f"The answer covers {label}, the default {plain_name}, in place of "
                f"{replaced}, a broader {plain_name} no word of the question names."
            )
        if fired.replaced_beside:
            beside = join_labels([_code_label(dcid, index=index) for dcid in fired.replaced_beside])
            notes.append(
                f"The answer covers {label}, the {plain_name} the question's words name, "
                f"in place of {beside}."
            )
        if not fired.replaced and not fired.replaced_beside and fired.default.note:
            notes.append(fired.default.note)
    return notes


def _code_label(dcid: str, *, index: CodeIndex) -> str:
    """The code index's full label for `dcid`, or the dcid where it has no row."""
    row = index.code_by_dcid(dcid)
    return row.label if row is not None else dcid


def declared_default_slots_named(text: str, *, index: CodeIndex) -> tuple[str, ...]:
    """Return, in declaration order, each code system with a declared default whose plain
    name ``text`` names.

    The response cache key includes these because ``defaulted_slots_named`` reads the raw
    query, so equal extractions of "aid to Kenya" and "aid flows to Kenya" warn
    differently.
    """
    return tuple(
        code_system
        for code_system, declaration in index.declarations.items()
        if declaration.defaults and names_plain_name(text, declaration.plain_name)
    )
