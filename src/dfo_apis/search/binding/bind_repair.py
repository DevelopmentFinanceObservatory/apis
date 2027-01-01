"""Apply declared defaults and other repairs to draft bindings."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.qualifier_lookup import (
    CONNECTIVES,
    UNION_CONNECTIVES,
    names_plain_name,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierTie,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.negation import (
    cut_at_interjection,
    occurrence_negated,
    prefix_negated,
)
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    DeclaredDefault,
    ShapeSlotDefault,
)
from dfo_data_tools.indexes.code_index.tokens import tokenize, word_tokens

if TYPE_CHECKING:
    from dfo_apis.search.reading.matches.exclusion_admission import LeftOut


def label_named_in_text(label: str, text: str) -> bool:
    """Whole words, so `Male` does not match "female"."""
    pattern = r"\b" + re.escape(label) + r"\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def label_negated_in_text(label: str, text: str) -> bool:
    """Whether the first whole-word occurrence is negated or excluded. A sentence-opening "no, ..."
    negates nothing after it.
    """
    pattern = r"\b" + re.escape(label) + r"\b"
    match = re.search(pattern, text, re.IGNORECASE)
    if match is None:
        return False
    return prefix_negated(cut_at_interjection(text[: match.start()]))


def label_has_negated_occurrence(label: str, text: str) -> bool:
    pattern = r"\b" + re.escape(label) + r"\b"
    return any(
        occurrence_negated(text, match.start(), match.end())
        for match in re.finditer(pattern, text, re.IGNORECASE)
    )


def word_stated(word: str, texts: Sequence[str]) -> bool:
    """Whether `texts` state `word` as a modifier of the measure, never negated or excluded."""
    if not any(_modifies_the_measure(word, text) for text in texts):
        return False
    return not any(label_has_negated_occurrence(word, text) for text in texts)


def _modifies_the_measure(word: str, text: str) -> bool:
    """Whether only measure words precede `word`. In "ODA net of bilateral flows" it belongs to a
    clause that restricts the measure.
    """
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
    """A `requested_all` slot keeps its full requested scope, so it is never open."""
    if binding.kind not in ("unbound", "absent") or binding.value_dcids:
        return False
    return binding.evidence != "requested_all"


def _slot_open_to_default(
    binding: SlotBindingDraft, shape_draft: ShapeDraft, code_system: str, default_code: str
) -> bool:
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
    """The reply's values broader than the declared default that the question does not name.

    A question naming no code of a system is about its default (DAC1: total ODA), so a proper
    ancestor such as "official and private flow" for "total aid" answers a different question.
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
    slot = next((s for s in shape_draft.slot_keys if s.property_dcid == property_dcid), None)
    if slot is None:
        return False
    taxonomy_values = (shape_draft.slot_taxonomy or {}).get(f"{slot.axis}:{property_dcid}", [])
    return value_dcid in taxonomy_values


def _taxonomy_reads(
    shape_draft: ShapeDraft, property_dcid: str, code: str, *, index: CodeIndex
) -> bool:
    """Whether the slot has a code a binding of `code` reads. A parent no `StatVar` declares (IATI
    disbursements) matches its children.
    """
    return any(
        _taxonomy_holds(shape_draft, property_dcid, value) for value in index.expansion(code)
    )


def _some_binding_triggers_default(
    bindings: Sequence[SlotBindingDraft],
    scoping_dcids: frozenset[str],
    engine_authored_properties: frozenset[str],
) -> bool:
    """Engine-authored properties do not count, as their binding evidence defaults to `mentioned`."""
    return any(
        b.property_dcid is not None
        and b.property_dcid not in engine_authored_properties
        and b.kind == "value"
        and b.evidence == "mentioned"
        and bool(b.value_dcids)
        and b.value_dcids[0] in scoping_dcids
        for b in bindings
    )


def names_trigger_word(default_when_named: tuple[str, ...], text: str) -> bool:
    """Whole words outside negation or exclusion, so `non-aid` does not trigger on `aid`."""
    return any(
        label_named_in_text(word, text) and not label_negated_in_text(word, text)
        for word in default_when_named
    )


type DefaultTrigger = Literal["when_named", "when_bound_under", "when_open"]
"""A named word is read first, so a `when_open` default the text names counts as `when_named`."""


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
    """The reply's values beside `default` that its `when_named` word replaces.

    Only on a system whose bound code identifies the measure: "IATI disbursements" answered with
    expenditure is another question. A drafted set is a union ("disbursements and commitments"), so
    its other legs stay. On other systems the word decides nothing ("private aid").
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
    """`entry` is the slot before the default. The replaced values are empty where it was open."""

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

    Pass `query_text` only for a single-variable extraction, else its words cannot be attributed to
    this variable. A pinned slot takes no default, and any raw qualifier match or tie on the code
    system blocks it, except a `when_named` word joined to a match by a union connective. Every
    declaration reads the same original bindings, so order does not matter. A word the system has no
    vocabulary for gets a separate `qualifier_not_bound` refusal.

    Returns the input and `[]` when unchanged.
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
    """Adds the default to a union the question writes ("disbursements and expenditure"). "OOF aid"
    joins nothing.
    """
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
            names_trigger_word((word,), text) and _named_beside_match(word, matched, text)
            for word in default.when_named
            for text in texts
            if text is not None
        ):
            return default
    return None


def _named_beside_match(word: str, matched: Sequence[str], text: str) -> bool:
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
    """A named word comes first, since only it replaces a reply's value beside the default."""
    if any(names_trigger_word(default.when_named, text) for text in texts if text is not None):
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
    """Bind each open slot with a value whose label is exactly one of the `exclusions`.

    A label made entirely of words the stretch leaves out names the excluded value, so it binds
    nothing.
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
    """Bind the code index's default on each open slot of the shape's `populationType`.

    It needs an availability read that ran: after a failed or skipped one the slot stays open. If
    the read found data only on members lacking the default value, the default is returned as
    relaxed and the total answers.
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
    """Read each bound value that has a broad reading as the broader value.

    The narrow value stays when the query binds `held_with` on `unless_bound`, which every variable
    under the narrow value shares.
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
    """False without per-member coverage, and when a member with data has no arcs read."""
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
    """`(plain_name, default label)` for each defaulted slot a text names.

    Defaults with a note, or that replaced a value, speak through `defaulted_slot_notes`.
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
    """The notes of each fired default. A replaced value is named, so an unwanted override shows."""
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
    row = index.code_by_dcid(dcid)
    return row.label if row is not None else dcid
