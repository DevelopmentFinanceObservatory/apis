from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError

from dfo_apis.search.models.terms.vocab import Axis
from dfo_apis.search.runtime.clients.llm_clients import SCHEMA_REFUSAL

DraftBindingKind = Literal["value", "set", "unbound", "absent"]
"""The LLM's own four-valued binding vocabulary -- an INPUT signal, distinct
from the wire's three-valued `models.BindingKind` (value/set/unbound).
"absent" (the property does not decompose the resolved series at all) never
reaches the wire as a Binding arm: spec_build.build_slot's "absent" arm
collapses it to BindingUnbound, and the fact itself is reported separately via
ResolvedSpec.inapplicable_slots (spec_build.inapplicable_property_dcid). Keeping
this a distinct type (not a re-export of BindingKind) means a future change to
either vocabulary can never silently widen or narrow the other."""


DraftBindingEvidence = Literal["mentioned", "sole_option", "requested_all"]
"""Which BINDING RULES clause produced a draft: "mentioned" (the variable
phrase names the value) vs "sole_option" (the slot's taxonomy has only one
member, bound regardless of the phrase) -- both meaningful for kind="value"
only. "requested_all" is meaningful for kind="unbound" only: the query asked
for every value of this constraint slot by name (e.g. "across all flows"),
rather than simply leaving the slot unaddressed -- paired with
SlotBindingDraft.requested_all_phrase, the verbatim DROPPED QUALIFIERS
phrase that asked for it. Meaningless for any other kind combination. Lets
engine.bind_repair.apply_declared_defaults tell an open slot the query left
unaddressed apart from one it explicitly asked to see in full, which a
declared default must never narrow. resolve/election/rank_bind/phase.py's _phase_bind
verbatim-checks requested_all_phrase before that consumer trusts this value --
an unverified "requested_all" is untrusted model output, not a fact about the
query."""


class SlotBindingDraft(BaseModel):
    """One slot binding emitted by the LLM for a single axis/property.

    This is the LLM's raw output before grounding; value_dcids may contain
    unconfirmed dcids (confirmed via node reads in the grounding stage).
    """

    axis: Axis = Field(
        description=(
            'The grammatical axis for this slot: "what" (scheme/instrument), '
            '"how" (purpose/function), "where" (recipient/place), '
            '"when" (time filter), "source" (data-source filter).'
        )
    )
    property_dcid: str | None = Field(
        description=(
            "The constraint property dcid (e.g. DevelopmentFinanceScheme). "
            "Null for entity-only where slots that carry no property constraint."
        )
    )
    kind: DraftBindingKind = Field(
        description=(
            'Binding kind: "value" when exactly one taxonomy member is named, '
            '"set" when 2+ members apply and no aggregate exists, '
            '"unbound" when the slot is open (no value specified and no rollup), '
            '"absent" when the property does not apply to the resolved series at all.'
        )
    )
    value_dcids: list[str] = Field(
        default_factory=list,
        description=(
            "For kind=value: a list with one dcid from the slot taxonomy. "
            "For kind=set: the list of 2+ matching dcids from the slot taxonomy. "
            "For kind=unbound or kind=absent: an empty list. "
            "Every dcid MUST appear verbatim in the offered taxonomy — do NOT invent dcids."
        ),
    )
    evidence: DraftBindingEvidence = Field(
        default="mentioned",
        description=(
            'For kind="value" only: "mentioned" when the variable phrase itself names '
            'or clearly implies the bound value; "sole_option" when it binds only '
            "because the slot's taxonomy offers no other member and the phrase says "
            'nothing about it. When both apply, report "mentioned". Leave at the '
            "default for any other kind."
        ),
    )
    requested_all_phrase: str | None = Field(
        default=None,
        description=(
            "The DROPPED QUALIFIERS phrase, verbatim, when evidence is "
            '"requested_all"; otherwise null.'
        ),
    )

    # Who wrote the draft: the bind reply (`bind_universal` stamps its drafts) or the
    # engine, which writes every other one. Left out of the schema the model fills and of
    # every dump. A ``sole_option`` draft of the reply claims that every member asserts
    # its value. One the engine wrote is bound by the rule that wrote it.
    drafted_by: SkipJsonSchema[Literal["reply", "engine"]] = Field(default="engine", exclude=True)
    # Whether a ``sole_option`` claim of the reply rests on a recall sample that does not
    # refute it (`phase_election._validate_sole_option_bindings`), so the walk of the
    # family reads the slot open and confirms or refutes the claim
    # (`phase_place_materialise._judge_sampled_claims`). Every rule before the walk that
    # asks whether a slot is bound reads such a claim open, and a binding one of them writes
    # replaces it (`phase_election.without_sampled_claims`). False for a claim the whole
    # family backs and for every draft the validator did not judge. Left out of the schema
    # and of every dump, as `drafted_by` is.
    sampled: SkipJsonSchema[bool] = Field(default=False, exclude=True)
    # The values of a drafted set the shape it was grounded on contains none of, removed from
    # it (`bind.grounded_drafts`): the answer departs ``measure_not_applied`` for each. Left
    # out of the schema and of every dump, as `drafted_by` is.
    narrowed_out: SkipJsonSchema[tuple[str, ...]] = Field(default=(), exclude=True)

    @model_validator(mode="after")
    def _names_its_values(self) -> SlotBindingDraft:
        """A ``value`` or ``set`` draft names at least one dcid and no empty one. Read as no
        binding, an empty one would leave the slot open and answer for every value, so the
        response that contains it is refused at parse, as a `SCHEMA_REFUSAL` error: the
        model's answer, which the caller answers for."""
        if self.kind in ("value", "set") and (
            not self.value_dcids or not all(dcid.strip() for dcid in self.value_dcids)
        ):
            raise PydanticCustomError(
                SCHEMA_REFUSAL,
                "a {kind} binding on {property} must name its value dcids",
                {"kind": self.kind, "property": self.property_dcid},
            )
        return self
