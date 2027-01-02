from __future__ import annotations

import re
from collections.abc import Sequence

from dfo_apis.search.models.parts.departure import (
    role_ref,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    Binding,
    BindingSet,
    BindingValue,
    GraphRef,
    SentenceToken,
    Slot,
    SlotValue,
)
from dfo_apis.search.models.terms.vocab import (
    SentenceAxis,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    members_phrase,
)

_CAMEL_BOUNDARY = re.compile(
    r"(?<=[a-zA-Z])(?=[0-9])|(?<=[0-9])(?=[a-zA-Z])"
    r"|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


# Authored prose containing an underscore does not match.
_UNDERSCORE_IDENTIFIER = re.compile(r"^[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+$")


# Spaced or underscored labels bypass camel-case splitting.
_BARE_ALNUM_IDENTIFIER = re.compile(r"^[A-Za-z0-9]+$")


# Require two lowercase letters after the capital so suffixes such as "v2" stay intact.
_LOWER_UPPER_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})")


def binding_values(binding: Binding) -> list[SlotValue]:
    if isinstance(binding, BindingValue):
        return [binding.value]
    if isinstance(binding, BindingSet):
        return binding.values
    return []


def binding_labels(binding: Binding) -> list[str]:
    return _value_labels(binding_values(binding))


def entity_labels(binding: Binding) -> list[str]:
    labels: list[str] = []
    for value in binding_values(binding):
        if value.ref is not None:
            labels.append(entity_name(value.ref.ref, value.ref.label))
        elif value.literal:
            labels.append(value.literal)
    return labels


def _value_labels(values: list[SlotValue]) -> list[str]:
    labels: list[str] = []
    for v in values:
        if v.ref is not None:
            labels.append(humanize(v.ref))
        elif v.literal:
            labels.append(v.literal)
    return labels


def already_named_in(label_text: str, what_text: str) -> bool:
    if not label_text or not what_text:
        return False
    pattern = r"\b" + re.escape(label_text.lower()) + r"\b"
    return re.search(pattern, what_text.lower()) is not None


def _camel_to_words(text: str) -> str:
    if not _BARE_ALNUM_IDENTIFIER.fullmatch(text):
        return text
    if not _LOWER_UPPER_BOUNDARY.search(text):
        return text
    return _LOWER_UPPER_BOUNDARY.sub(" ", text)


def humanize_source_label(text: str) -> str:
    """Humanise bare-looking source labels and preserve already-spaced text."""
    if _UNDERSCORE_IDENTIFIER.fullmatch(text):
        return " ".join(_camel_to_words(segment) for segment in text.split("_"))
    return _camel_to_words(text)


def humanize_ref(dcid: str, label: str | None) -> str:
    """A distinct display label, or the dcid tail humanised and lower-cased."""
    if label and label != dcid:
        return label
    tail = dcid.rsplit("/", 1)[-1]
    words = " ".join(_CAMEL_BOUNDARY.sub(" ", segment) for segment in tail.split("_"))
    return words.lower()


def entity_name(dcid: str, label: str | None) -> str:
    """An entity's name in its graph label's case. A missing or dcid-equal label keeps the tail's
    case ("Gavi").
    """
    if label and label != dcid:
        return label
    tail = dcid.rsplit("/", 1)[-1]
    return " ".join(_CAMEL_BOUNDARY.sub(" ", segment) for segment in tail.split("_"))


def humanize(ref: GraphRef) -> str:
    return humanize_ref(ref.ref, ref.label)


TRAILING_PARENTHETICAL = re.compile(r"\s*\([^()]*\)\s*$")


def text_token(text: str) -> SentenceToken:
    return SentenceToken(kind="text", text=text)


MEASURE_AXIS_REF_PREFIX = "axis:"


def axis_ref(prop_dcid: str, slots: Sequence[Slot]) -> str:
    for slot in slots:
        if slot.key.axis == "how" and slot.key.property and slot.key.property.ref == prop_dcid:
            return slot.key.as_ref()
    return f"{MEASURE_AXIS_REF_PREFIX}{prop_dcid}"


def token_states(text: str, binding_ref: str | None, also: Sequence[str] = ()) -> list[str]:
    if not text:
        return []
    refs = [binding_ref] if binding_ref is not None else []
    return list(dict.fromkeys([*refs, *also]))


def slot_token(
    text: str,
    *,
    axis: SentenceAxis,
    slot: Slot | None,
    role: RoleAxis | None = None,
    states: Sequence[str] = (),
) -> SentenceToken:
    if slot is None:
        return SentenceToken(
            kind="slot", text=text, axis=axis, role=role, states=token_states(text, None, states)
        )
    prop_dcid = slot.key.property.ref if slot.key.property else None
    binding_ref = slot.key.as_ref()
    return SentenceToken(
        kind="slot",
        text=text,
        axis=axis,
        property_dcid=prop_dcid,
        binding_ref=binding_ref,
        role=role,
        states=token_states(text, binding_ref, states),
    )


def entity_token(
    text: str,
    *,
    role: RoleAxis,
    entity_dcids: Sequence[str],
    where_slot: Slot | None = None,
) -> SentenceToken:
    """An origin or destination token with entity dcids in display order, which spare clients
    parsing the text.

    A destination uses the where axis. Empty `entity_dcids` gives a role-only token naming an open
    role.
    """
    if role == "destination" and where_slot is not None:
        token = slot_token(text, axis="where", slot=where_slot, role=role)
        return token.model_copy(update={"entity_refs": list(entity_dcids)})
    return SentenceToken(
        kind="slot",
        text=text,
        axis="where" if role == "destination" else None,
        role=role,
        binding_ref=role_ref(role),
        entity_refs=list(entity_dcids),
        states=token_states(text, role_ref(role)),
    )


def join_labels(labels: list[str]) -> str:
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return ", ".join(labels[:-1]) + ", and " + labels[-1]


def _is_region(dcid: str | None) -> bool:
    """Whether the group node is a continent or subregion by the membership policy, whatever its
    graph type.
    """
    # Imported here: Datasets imports `dfo_apis.search.render` through `dfo_apis.search.models`
    # without the engine extra, which includes resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    return dcid is not None and shared_membership_policy().holds_region(dcid)


def _region_noun(dcid: str) -> str:
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    return policy.get(dcid).places_noun if dcid in policy else "countries"


def group_members_text(dcid: str | None) -> str:
    if dcid is not None and _is_region(dcid):
        return f"the {_region_noun(dcid)} in it"
    return "its members"


def group_text(count: int | None, group: EntityGroup) -> str:
    """Name a group of `count` entities, leaving the number out when None.

    A label ending in a member noun keeps it ("the 32 DAC donors"). A side read as its whole
    population (`EntityGroup.whole_of`) is named by its label alone, since two published totals are
    not two members.
    """
    if group.whole_of:
        return group.label
    places = _region_noun(group.ref) if group.ref is not None and _is_region(group.ref) else None
    return members_phrase(count, group.label, places=places)
