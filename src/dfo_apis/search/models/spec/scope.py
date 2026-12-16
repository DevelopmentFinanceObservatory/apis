"""How a part was counted: its scope choices, their options and the identity they compile to.

`PartScope` is `ResolvedSpec.scope_choices`. Its `entries` are the explicit and included
entries a client posts back, beside `base.identity`, on a dataset_resubmit identity entry to
switch an option. The server recompiles from them. The rest of the record is the server's
output only.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from dfo_apis.search.models.terms.base import StrictModel
from dfo_apis.search.models.terms.dataset_ref import DatasetRef
from dfo_apis.search.models.terms.definition import SpecDefinition
from dfo_apis.search.models.terms.identity import WireIdentity
from dfo_apis.search.models.terms.vocab import (
    SCOPE_OPTION_ID_PATTERN,
    ChoiceProvenance,
    ComponentRole,
    EntryProvenance,
    OptionStatus,
    ProviderScope,
    RoleAxis,
    ScopeAxis,
    ScopeReasonCode,
)

OptionId = Annotated[str, Field(pattern=SCOPE_OPTION_ID_PATTERN, max_length=128)]
"""An option id (`vocab.SCOPE_OPTION_ID_PATTERN`)."""

YearSpan = tuple[int, int]
"""A closed span of years, first and last."""


class TextOrigin(StrictModel):
    """The words an explicit entry was read from, and where they lie in the text the part's
    scope was read from: the user's message on a request of one part, or the part's own
    variable text on a request of several, with its whitespace collapsed. Words that text
    does not hold have an empty span at its start."""

    kind: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=256, description="the words, as written")
    start: int = Field(ge=0, description="the offset of the first character in the text read")
    end: int = Field(ge=0, description="the offset past the last character in the text read")


class ChoiceOrigin(StrictModel):
    """The scope choice an entry was switched on."""

    kind: Literal["choice"] = "choice"
    choice_id: str = Field(
        min_length=1, max_length=256, description="the ScopeChoice.id the switch was made on"
    )


EntryOrigin = Annotated[TextOrigin | ChoiceOrigin, Field(discriminator="kind")]


class Entry(StrictModel):
    """One explicit or inherited scope entry: an option the user asked for on one axis. An
    explicit entry states its origin. An inherited entry may omit it, since compile weighs a
    inherited entry by its axis, option and concept alone."""

    axis: ScopeAxis = Field(description="the axis the entry settles")
    option_id: OptionId = Field(description="the option asked for; its prefix is `axis`")
    provenance: EntryProvenance = Field(
        description=(
            "explicit: the request's own words or a switch; carried: a choice the "
            "conversation settled on an earlier part, attached by axis and concept"
        )
    )
    concept: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "the concept the entry was made for ('health'), so a carried entry attaches "
            "only to a part asking for that concept; None when the axis has no concept"
        ),
    )
    origin: EntryOrigin | None = Field(
        default=None,
        description="where the entry was read or switched; None only on a carried entry",
    )

    @model_validator(mode="after")
    def _option_on_axis(self) -> Entry:
        if self.option_id.partition(":")[0] != self.axis:
            raise ValueError(f"option_id {self.option_id!r} is not an option of {self.axis!r}")
        if self.origin is None and self.provenance == "explicit":
            raise ValueError("an explicit scope entry states its origin")
        return self

    @property
    def read_from_text(self) -> bool:
        """Whether the request's words stated the entry: its origin is text."""
        return isinstance(self.origin, TextOrigin)

    @property
    def switched(self) -> bool:
        """Whether the entry was switched on a scope choice: its origin is a choice."""
        return isinstance(self.origin, ChoiceOrigin)


class SlotBinding(StrictModel):
    """An option that binds one what/how slot of the identity."""

    kind: Literal["slot"] = "slot"
    slot: str = Field(description="the slot's constraint property dcid")
    state: Literal["value", "set"] = Field(description="one code, or a set of codes")
    refs: list[str] = Field(min_length=1, description="the bound code dcids, sorted")
    window: YearSpan | None = Field(
        default=None,
        description=(
            "the years the option sets as the requested window, first and last: on a "
            "published donor total over a range or every year, the latest run of years "
            "every donor holds the other total in, when they hold fewer than the part "
            "asks for; on one asking for the latest year, the one year the pool's read of "
            "the other total elects, whether or not it is the part's own; None when the "
            "option keeps the part's window"
        ),
    )


class EntitiesBinding(StrictModel):
    """An option that adds entities to one role of the identity, beside its members."""

    kind: Literal["entities"] = "entities"
    role: RoleAxis = Field(description="the role the entities join")
    add: list[str] = Field(
        description="the entity dcids the option adds, sorted; [] for the members alone"
    )


class ShapeBinding(StrictModel):
    """An option that sets the identity's measure and netting basis."""

    kind: Literal["shape"] = "shape"
    measured_property: str = Field(description="the measured property dcid")
    netting_basis: str | None = Field(
        description="the netting basis code dcid; None when the measure carries none"
    )
    provenance: str | None = Field(
        default=None,
        description=(
            "the composite provenance the option binds as the identity's source, which serves "
            "the measure from its declared components (the OECD headline: net flows to 2017, "
            "grant equivalents from 2018); None for a measure served from one table"
        ),
    )


class ProviderBinding(StrictModel):
    """An option that sets whose spending the answer counts."""

    kind: Literal["provider"] = "provider"
    scope: ProviderScope = Field(
        description=(
            "bilateral flows alone, with imputed shares of multilateral spending, with core "
            "contributions to multilaterals, or the core contributions alone, as a published "
            "donor total counts them"
        )
    )
    window: YearSpan | None = Field(
        default=None,
        description=(
            "the years the option sets as the requested window, first and last: the latest "
            "run of years both tables of the inclusive scope cover, when they cover fewer "
            "than the part asks for, or the one latest year both cover for a part asking for "
            "the latest year; None when the option keeps the part's window"
        ),
    )
    provenance: str | None = Field(
        default=None,
        description=(
            "the composite provenance the option binds as the identity's source: for the "
            "inclusive scope, the part's bilateral flows stacked on the imputed multilateral "
            "line of its own table; for the bilateral scope on DAC2a's total ODA, its "
            "bilateral destinations alone; None for every other option"
        ),
    )


class SideBinding(StrictModel):
    """An option that sets what one flow side of the identity names: the parties as posted,
    or the side's whole, its published total or, with no total, the side left open."""

    kind: Literal["side"] = "side"
    role: str = Field(description="the identity's role key on the side")
    refs: list[str] = Field(
        description="the dcids the side names, sorted; [] for the side left open"
    )


OptionBinding = Annotated[
    SlotBinding | EntitiesBinding | ShapeBinding | ProviderBinding | SideBinding,
    Field(discriminator="kind"),
]


class OptionAvailability(StrictModel):
    """Whether an option can be served, and why not."""

    status: OptionStatus = Field(description="available, partial or unavailable")
    years: list[YearSpan] | None = Field(
        default=None,
        description="the years a partial option covers, as closed spans; None otherwise",
    )
    code: ScopeReasonCode | None = Field(
        default=None, description="why the option is partial or unavailable; None when available"
    )
    detail: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "the code's parameters: `why` for provider_not_offered, with `slot`, the "
            "property at fault, where why is slot_not_served, `pointer`, the identity "
            "member at fault, where why is composite_not_servable, `source` for "
            "source_excluded, the table the part excludes that the option's composite "
            "reads, `dataset` for "
            "basis_not_published and contributions_counted, `destination` for "
            "multilateral_destination, the multilateral agency the part names as recipient, "
            "whose flows are core contributions, `entry` and `cause` for conflicts_with"
        ),
    )


class Option(StrictModel):
    """One value a scope choice can take."""

    option_id: OptionId = Field(description="the option's id")
    label: str = Field(description="the option for a reader")
    binding: OptionBinding = Field(description="what the option binds in the identity")
    availability: OptionAvailability = Field(description="whether a switch to it can be served")


class ScopeChoice(StrictModel):
    """How one axis of the part was counted, and the options it could take."""

    id: str = Field(description="'<PartScope.id>:<axis>'")
    axis: ScopeAxis = Field(description="the axis")
    rule: str = Field(description="the declared rule that settled the axis")
    provenance: ChoiceProvenance = Field(description="what settled the active option")
    active: OptionId = Field(description="the option the compiled identity holds")
    options: list[Option] = Field(min_length=1, description="every option, in declared order")


class DroppedEntry(StrictModel):
    """An entry left out because it cannot apply to this part: a carried entry, or an entry
    the request's words stated, read on a fresh search or from a posted question record."""

    entry: Entry = Field(description="the entry left out")
    code: Literal["carried_choice_not_applied", "stated_choice_not_applied"] = Field(
        default="carried_choice_not_applied",
        description=(
            "carried_choice_not_applied for a carried entry, stated_choice_not_applied for "
            "an entry the request's words stated"
        ),
    )
    cause: str = Field(
        description=(
            "why the entry cannot apply: entry_on_axis (another entry settles the axis), "
            "axis_absent, option_unknown, the option's unavailability reason (a "
            "ScopeReasonCode), not_served when the option is available but the answer "
            "serves another, provider_not_offered for a provider option the request's "
            "words state that the part's table lacks or on an aid part with no provider "
            "table, or, where compile weighs the entry, option_unavailable, "
            "conflicts_with_entry or the conflict that blocks it"
        )
    )


class Component(StrictModel):
    """One series the compiled identity is served from."""

    role: ComponentRole = Field(description="what the component holds")
    periods: list[YearSpan] | None = Field(
        default=None, description="the years the component serves; None for every year"
    )
    provenance: str | None = Field(
        default=None, description="the component's provenance dcid; None when unbound"
    )
    content_version: str | None = Field(
        default=None,
        description="the content version of the component's frame; None until it is minted",
    )
    stat_vars: int | None = Field(
        default=None,
        description=(
            "how many StatVars a mint of the component serves, whose rows the composite sums "
            "with the other components'; None for a plain Spec, or where the code index does "
            "not settle the component's members"
        ),
    )
    identity: WireIdentity = Field(description="the component's own identity")


class CompiledScope(StrictModel):
    """The identity the active options compile to."""

    spec_id: DatasetRef = Field(description="the spec_id of `identity`")
    identity: WireIdentity = Field(description="the compiled identity")
    components: list[Component] = Field(
        min_length=1, description="one for a plain Spec, one per series of a composite"
    )


class LedgerStep(StrictModel):
    """One switch: the entry it replaced and the entry it applied.

    Search answers with `ledger: []`. A client that records its switches fills it, and can
    undo one by posting the prior entry back.
    """

    axis: ScopeAxis = Field(description="the axis switched")
    prior: Entry | None = Field(description="the entry the switch replaced; None for a default")
    applied: Entry = Field(description="the entry the switch applied")
    revision: int = Field(ge=0, description="the plan revision the switch was made on")


class DerivedSide(StrictModel):
    """One figure of a derived pair: its spec_id, the option it holds on the derived axis
    and on the provider axis, and the parties each flow side names."""

    spec_id: DatasetRef = Field(description="the figure's spec_id")
    option_id: OptionId = Field(description="the option the figure holds on the derived axis")
    provider: OptionId | None = Field(
        default=None,
        description="the provider option the figure counts; None where the part has no provider axis",
    )
    populations: dict[str, list[str]] = Field(
        description="the dcids each flow side names, by role key; a side left open is absent"
    )


class DerivedWhole(StrictModel):
    """A whole Search derived from a part (`scope.whole.derive_whole`): the part as its base
    and entries compile, and the whole, every choice the part settled held and one axis
    switched to the whole's option."""

    axis: ScopeAxis = Field(description="the axis the whole opens")
    kind: Literal["option", "published_total", "sum_of_members"] = Field(
        description=(
            "a provider option that counts every stream the part counts, a side's published "
            "total, or a side left open and summed over its members"
        )
    )
    part: DerivedSide = Field(description="the part, compiled from its base and entries")
    whole: DerivedSide = Field(
        description="the whole: the part's choices held and the axis switched to its option"
    )
    years: list[YearSpan] | None = Field(
        default=None,
        description=(
            "the years both figures serve, where both compile to composites stating their "
            "periods; None unless both state them"
        ),
    )
    members: list[str] | None = Field(
        default=None,
        description=(
            "for a sum_of_members whole, the dcids of the parties the open side sums: every "
            "party and residual its dataset publishes there, its totals left out; None for "
            "any other kind"
        ),
    )
    alternatives: list[OptionId] = Field(
        default_factory=list,
        description=(
            "the other options on the axis whose whole derives, which a client may post as "
            "whole.option_id (DAC2a's provider:inclusive beside total ODA)"
        ),
    )
    rebind: OptionId | None = Field(
        default=None,
        description=(
            "the recipient side option the whole takes beside its provider option, where "
            "the dataset declares that its provider whole reads another recipient total "
            "(DAC2a's recipient:DACAllRecipients beside total ODA); None where the whole "
            "keeps the part's recipients"
        ),
    )


class PartScope(StrictModel):
    """Every scope choice of one part, the entries that settled them and the identity they
    compile to."""

    id: DatasetRef = Field(description="the scope's id: the spec_id of `base`")
    base: SpecDefinition = Field(
        description="the identity the part resolved; its bindings carry the constraints"
    )
    rule_version: str = Field(description="the hash of the declaration tables compiled against")
    entries: list[Entry] = Field(
        description="the explicit and carried entries applied, the input a switch posts back"
    )
    dropped_entries: list[DroppedEntry] = Field(
        default_factory=list,
        description=(
            "the entries left out, each with its code and cause: carried entries the part "
            "cannot take, and the stated entries it cannot serve, read on a fresh search or "
            "from the question record a dataset_resubmit posts (AskedQuestion.stated_scope)"
        ),
    )
    choices: list[ScopeChoice] = Field(description="one per axis the part settles")
    compiled: CompiledScope = Field(description="what the active options compile to")
    ledger: list[LedgerStep] = Field(
        default_factory=list,
        description="the switches made, newest last; the server keeps none, so [] on the wire",
    )
    derived: DerivedWhole | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="the part this answer is the whole of, where the request asked for its whole",
    )
