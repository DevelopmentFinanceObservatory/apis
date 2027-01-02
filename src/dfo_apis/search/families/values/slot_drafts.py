from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError

from dfo_apis.search.models.terms.vocab import Axis
from dfo_apis.search.runtime.clients.llm_clients import SCHEMA_REFUSAL

DraftBindingKind = Literal["value", "set", "unbound", "absent"]
"""The model's binding vocabulary, kept apart from the wire's `BindingKind` so neither changes the
other. "absent" collapses to `BindingUnbound` on the wire.
"""


DraftBindingEvidence = Literal["mentioned", "sole_option", "requested_all"]
"""Which binding rule produced a draft.

"requested_all" applies to unbound drafts only: the query asked for every value, which a declared
default must never narrow. It is untrusted model output until `requested_all_phrase` is checked
verbatim against the query.
"""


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

    # Left out of the model's schema and every dump. A `sole_option` draft of the reply claims that
    # every member asserts its value.
    drafted_by: SkipJsonSchema[Literal["reply", "engine"]] = Field(default="engine", exclude=True)
    # A `sole_option` claim that rests on a recall sample. Rules before the walk read the slot as
    # open, and the walk confirms or refutes it. Left out of the schema and dumps.
    sampled: SkipJsonSchema[bool] = Field(default=False, exclude=True)
    # Values removed from a drafted set because the grounded shape has none of them. The answer
    # departs `measure_not_applied` for each. Left out of the schema and dumps.
    narrowed_out: SkipJsonSchema[tuple[str, ...]] = Field(default=(), exclude=True)

    @model_validator(mode="after")
    def _names_its_values(self) -> SlotBindingDraft:
        """An empty dcid would leave the slot open and answer for every value, so refuse it at
        parse.
        """
        if self.kind in ("value", "set") and (
            not self.value_dcids or not all(dcid.strip() for dcid in self.value_dcids)
        ):
            raise PydanticCustomError(
                SCHEMA_REFUSAL,
                "a {kind} binding on {property} must name its value dcids",
                {"kind": self.kind, "property": self.property_dcid},
            )
        return self
