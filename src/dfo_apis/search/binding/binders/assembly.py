"""The bind result every binder assembles once a shape is elected."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.binding.bind import (
    _UniversalBindOutput,
)
from dfo_apis.search.binding.binders.base import BindRequest, BindResult, PolicyContractError
from dfo_apis.search.families.values.slot_drafts import (
    DraftBindingEvidence,
    SlotBindingDraft,
)

if TYPE_CHECKING:
    from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.models.terms.vocab import Axis
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch


def anchored_draft(
    shape: ShapeDraft,
    axis: Axis,
    property_dcid: str,
    anchors: Sequence[QualifierMatch],
    *,
    named: Collection[str] = (),
) -> SlotBindingDraft | None:
    """A one-member taxonomy is `sole_option` unless anchors or `named` mention it."""
    forced = list(dict.fromkeys(m.code_dcid for m in anchors))
    taxonomy = (shape.slot_taxonomy or {}).get(f"{axis}:{property_dcid}", [])
    if len(taxonomy) == 1 and forced in ([], taxonomy):
        evidence: DraftBindingEvidence = (
            "mentioned" if anchors or taxonomy[0] in named else "sole_option"
        )
        return SlotBindingDraft(
            axis=axis,
            property_dcid=property_dcid,
            kind="value",
            value_dcids=list(taxonomy),
            evidence=evidence,
        )
    if forced:
        return SlotBindingDraft(
            axis=axis,
            property_dcid=property_dcid,
            kind="value" if len(forced) == 1 else "set",
            value_dcids=forced,
        )
    return None


def elected_result(
    request: BindRequest,
    *,
    elected: int,
    drafts: Sequence[SlotBindingDraft],
    binder: str,
    pool: PolicyPool,
    choice: PolicyChoice,
    reply: _UniversalBindOutput | None = None,
    drafted: Sequence[SlotBindingDraft] | None = None,
) -> BindResult:
    """`reply` is a model's reply whose other fields the result keeps. Raises `PolicyContractError`
    when `elected` is not the shape the policies chose.
    """
    if elected != choice.survivor or not 0 <= elected < len(request.shapes):
        raise PolicyContractError(
            f"{binder} elected menu shape {elected}, the house policies chose {choice.survivor}"
        )
    base = reply if reply is not None else _UniversalBindOutput(chosen_shape_index=elected)
    update: dict[str, object] = {"chosen_shape_index": elected, "bindings": list(drafts)}
    if drafted is not None:
        update["drafted"] = list(drafted)
    output = base.model_copy(update=update)
    return BindResult(output=output, binder=binder, policy_pool=pool, policy_choice=choice)
