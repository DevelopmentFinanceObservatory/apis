"""Response models document Presentation routes in OpenAPI. Handlers build response bodies.
`response_model` validates them, while `responses` documents already-built `Response` objects.
"""

from __future__ import annotations

from typing import Literal, Self

from dfo_frame_grammar import DeflationBasis
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from dfo_apis.datasets.wire.models.manifest import RetentionModel

__all__ = [
    "AppliedDefaultModel",
    "CapabilitiesResponse",
    "ChangedFieldModel",
    "ComponentReadResponse",
    "ComposedUnitModel",
    "ConvertedUnitModel",
    "CountedStatVarModel",
    "CreateReplyResponse",
    "FactSummaryModel",
    "FactSummaryOrderModel",
    "FactSummarySeriesEntry",
    "FrameDimensionMatch",
    "FrameDimensionSummary",
    "FrameDimensionValuesResponse",
    "FrameFilteredViewResponse",
    "FrameStructuralViewResponse",
    "FrameViewResponse",
    "NewestFrameDimensionValuesResponse",
    "NewestFrameFilteredViewResponse",
    "NewestFrameStructuralViewResponse",
    "NewestFrameViewResponse",
    "ReleaseDocumentResponse",
    "ReleaseLimits",
    "ShareCardModel",
    "ShareFrameModel",
    "ShareHistoryResponse",
    "ShareImportResponse",
    "ShareReadResponse",
    "ShareRetentionModel",
    "ShareSampleModel",
    "ShareSampleResponse",
    "ShareServedModel",
    "ShareSlotCardResponse",
    "ShareSlotDataResponse",
    "ShareSlotModel",
    "ShareWriteResponse",
    "SharedResponse",
    "WindowModel",
    "WriteReplyResponse",
]

# -- fact summary (dfo_data_tools.assembler.intents.reply) -----------------------------------------


class FactSummarySeriesEntry(BaseModel):
    """One `fact_summary.series[]` entry. It reports one visible series'
    identity, point count and formatted boundary values."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(description="this series' own id, null when none could be assigned")
    label: str = Field(description="this series' own display label")
    coordinates: dict[str, object] = Field(description="this series' own dimension coordinates")
    point_count: int = Field(description="how many of this series' points carry an observed value")
    first_value: str | None = Field(
        description="this series' earliest observed value, formatted, null when it has none"
    )
    last_value: str | None = Field(
        description="this series' latest observed value, formatted, null when it has none"
    )


class WindowModel(BaseModel):
    """A period window, its two boundary labels at the frame's grain."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(description="this window's own start period label")
    end: str = Field(description="this window's own end period label")


class AppliedDefaultModel(BaseModel):
    """One `fact_summary.defaults[]` entry: a choice the component made where its intent
    left one open. An entity-mode bar_chart whose select lists no values draws every value
    of its one varying dimension, largest first unless the intent has an `order`."""

    model_config = ConfigDict(extra="forbid")

    pointer: str = Field(description="a JSON Pointer to the intent field this default fills")
    detail: str = Field(
        description="what the component chose and how to narrow it, in plain language"
    )


class ConvertedUnitModel(BaseModel):
    """A converted unit, as the frame's `unit` cell states it."""

    model_config = ConfigDict(extra="forbid")

    currency: str = Field(description="the ISO 4217 code of the currency the values are in")
    prices: Literal["current", "constant"] = Field(description="the price basis of the values")
    base_year: int | None = Field(
        default=None, description="the base year of constant prices, absent for current prices"
    )
    deflation_basis: DeflationBasis | None = Field(
        default=None,
        description=(
            "whose prices deflated constant-price values: the donor's, the recipient's, or "
            "the national prices of the place a series is about. Absent for current prices "
            "and for a conversion that names none"
        ),
    )

    @model_validator(mode="after")
    def _prices_govern_base_year_and_basis(self) -> Self:
        """Has the frame grammar's `validate_unit_request` rules: `base_year` is present
        exactly when prices are constant, and `deflation_basis` only when they are."""
        constant = self.prices == "constant"
        if constant and self.base_year is None:
            raise PydanticCustomError("base_year_missing", "prices 'constant' requires 'base_year'")
        if not constant and self.base_year is not None:
            raise PydanticCustomError(
                "base_year_without_constant_prices",
                "'base_year' is only valid when prices are 'constant'",
            )
        if not constant and self.deflation_basis is not None:
            raise PydanticCustomError(
                "deflation_basis_without_constant_prices",
                "'deflation_basis' is only valid when prices are 'constant'",
            )
        return self


class CountedStatVarModel(BaseModel):
    """One side of a composed unit whose measure declares no unit, named by its StatVar."""

    model_config = ConfigDict(extra="forbid")

    stat_var: str = Field(description="the StatVar's `dcid:`-prefixed ref, as the frame holds it")
    label: str = Field(
        description="the StatVar's graph name, or its ref without `dcid:` when the graph has none"
    )


class ComposedUnitModel(BaseModel):
    """The unit of a quotient of two measures, read `<numerator> per <denominator>`.

    Each side is a unit's graph name (its ref when the graph has none), a converted unit, or
    the StatVar a unit-less side counts."""

    model_config = ConfigDict(extra="forbid")

    numerator: str | ConvertedUnitModel | CountedStatVarModel = Field(
        description="the unit of the measure divided"
    )
    denominator: str | ConvertedUnitModel | CountedStatVarModel = Field(
        description="the unit of the measure divided by"
    )


class FactSummaryOrderModel(BaseModel):
    """The order a chart or table drew its series in, from the intent's `order`. The order
    moves whole series: a table's rows keep their period order within a series. A render that
    cannot rank as the intent asks still draws, and `detail` says what it did instead."""

    model_config = ConfigDict(extra="forbid")

    direction: Literal["ascending", "descending"] = Field(
        description="whether the series run from the smallest value or the largest"
    )
    period: str | None = Field(
        description="the period label whose values ranked the series, null when the series "
        "were drawn unranked, which `detail` then explains"
    )
    detail: str | None = Field(
        description="null when the series were ranked as the intent's `order` asks, otherwise "
        "one sentence saying what the draw did instead: ranked at another period because no "
        "drawn series holds the stated one, or drew a table whose series are in more than one "
        "unit, or whose series hold no value, unranked in the order the select resolves to"
    )


class FactSummaryModel(BaseModel):
    """The closed, token-capped fact summary a revision reports."""

    model_config = ConfigDict(extra="forbid")

    changed: list[str] = Field(
        description="the patch's own changed field names, empty for a create or a no-op write"
    )
    series: list[FactSummarySeriesEntry] = Field(
        description="every visible series this revision resolves, capped"
    )
    series_cut: int = Field(
        description="how many series the series cap and the token cap together dropped from "
        "this summary"
    )
    window: WindowModel | None = Field(
        description="this component's own [start, end] period window, null where its type "
        "defines none"
    )
    unit: str | ConvertedUnitModel | ComposedUnitModel | None = Field(
        description="this component's own unit, the value its resolved payload carries: a "
        "unit's graph name (its ref when the graph has none), a converted unit, or a composed "
        "unit. A line_chart or bar_chart reports its first series' unit and a table the unit "
        "every row shares. Null where the type defines none, the rows declare none, or a "
        "table's rows differ."
    )
    change: dict[str, object] | None = Field(
        description="the stat_card's derived comparison between its two basis periods, null "
        "for every other member, for a stat_card whose intent carries no change, and for a "
        "stat_card that leaves out the change its intent asks for, which its envelope names "
        "in a change_left_out warning or caveat"
    )
    source_refs: list[str] | None = Field(
        description="every distinct raw provenance ref a source_card's frame carries. It is "
        "null for every other member."
    )
    order: FactSummaryOrderModel | None = Field(
        description="the order the series were drawn in, null when the intent has no `order` "
        "or the component drew fewer than two series. The order moves whole series, and a "
        "refresh that cannot rank as asked still draws and says so in `detail`"
    )
    defaults: list[AppliedDefaultModel] = Field(
        description="the choices this component made where its intent left one open, empty "
        "when it made none"
    )


# -- write reply (dfo_apis.presentation.doors.components) -----------------------

_RESOLVED_PAYLOAD_DESCRIPTION = (
    "the revision's stored resolved payload, verbatim: the catalogue envelope "
    "{schema_version, catalog_version, component_id, revision, provenance, component}, "
    "validated against the catalogue release's envelope schema (dfo-spec-kit "
    "envelope.schema.json) when minted. GET /api/presentation/release serves the pinned "
    "release's envelope_schema and the component_schemas its component field $refs by $id; "
    "every payload this door serves carries that pinned catalog_version."
)


_PERIOD_MODE_DESCRIPTION = (
    "whether the span of periods this revision draws stays put when the card "
    "is drawn on newer data. A stat card with a change follows its change basis alone: "
    "rolling when the basis states a relative period or the card leaves its change out, "
    "and fixed otherwise. "
    "Any other card is rolling when its window states a relative period or omits a side, "
    "when it has no window, when it picks one period from the data (a stat card without a "
    "change, an entity-mode bar chart) short of its window's end, or when its last drawn "
    "value falls before its window's end, and fixed otherwise. A note and a source card "
    "are fixed. Values and the series shown can change inside a fixed span"
)

_PERIOD_START_DESCRIPTION = (
    "the first period of the window the card draws, a period label in the frame's own grain: "
    "a line or period-mode bar chart's resolved axis window, a table's first row period, an "
    "entity-mode bar chart's one period, a stat card's period or the earlier of its change's "
    "basis periods. Null for a note and a source card"
)

_PERIOD_END_DESCRIPTION = (
    "the last period of the window the card draws, in the same grain as `period_start`. Null "
    "exactly when `period_start` is null"
)

_LATEST_PERIODS_DESCRIPTION = (
    "how many periods the card draws when its window is the latest N periods: both window "
    "sides relative, the end at offset 0, on a line chart, a period-mode bar chart or a table "
    "that draws a value, or a window from offset 0 to 0 on a stat card or an entity-mode bar "
    "chart, which is 1. It counts periods of `period_grain`, so a window from offset -4 to 0 "
    "is 5. A table states it only when its rows span exactly that many periods. Null for any "
    "other card, including a window with a stated or omitted side, no "
    "window, and a stat card or entity-mode bar chart over a wider window"
)

_PERIOD_GRAIN_DESCRIPTION = (
    "the grain of `period_start` and `period_end`: year, month or day. Null when the card "
    "draws no period or its two sides differ in grain"
)


class ChangedFieldModel(BaseModel):
    """One entry of `changed[]`. `prior` and `new` are present only for a
    scalar field the write set changed. An array or object field carries
    `field` alone."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(description="the intent field this entry reports")
    prior: object | None = Field(
        default=None, description="the field's value before the write, for a disclosed scalar"
    )
    new: object | None = Field(
        default=None, description="the field's value after the write, for a disclosed scalar"
    )


class WriteReplyResponse(BaseModel):
    """`PATCH /api/presentation/components/{component_id}`'s 200 body. A
    create reply carries this same shape plus `affordance`
    (`CreateReplyResponse` below). A revise reply carries no `affordance`
    key."""

    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(description="the revised component's own id")
    revision: int = Field(description="the revision this write minted, or the head left unchanged")
    catalog_version: str = Field(description="the catalogue release this revision minted under")
    composition_id: str | None = Field(
        description="the composition this component belongs to, null outside one"
    )
    composition_revision: int | None = Field(
        description="the composition's current head revision, null outside one"
    )
    changed: list[ChangedFieldModel] = Field(
        description="the patch's own fields, each paired with its prior and new value. This "
        "array is empty when the write was a no-op."
    )
    fact_summary: FactSummaryModel = Field(
        description="the closed, token-capped fact summary this revision reports"
    )
    resolved_payload: dict[str, object] = Field(description=_RESOLVED_PAYLOAD_DESCRIPTION)
    period_mode: Literal["fixed", "rolling"] = Field(description=_PERIOD_MODE_DESCRIPTION)
    period_start: str | None = Field(description=_PERIOD_START_DESCRIPTION)
    period_end: str | None = Field(description=_PERIOD_END_DESCRIPTION)
    latest_periods: int | None = Field(ge=1, description=_LATEST_PERIODS_DESCRIPTION)
    period_grain: Literal["year", "month", "day"] | None = Field(
        description=_PERIOD_GRAIN_DESCRIPTION
    )


class CreateReplyResponse(WriteReplyResponse):
    """`POST /api/presentation/components`'s 201 body. It carries
    `WriteReplyResponse`'s fields plus this door's own `affordance` line
    naming the freshly minted component's revise and read routes."""

    component_id: str = Field(description="the newly minted component's own id")
    revision: int = Field(description="the first revision a create mints, always 1")
    changed: list[ChangedFieldModel] = Field(
        description="always empty, since a create carries no prior intent to compare against"
    )
    affordance: str = Field(
        description="this door's own line naming the revise and read routes for this component"
    )
    write_token: str = Field(
        description="the cmw_ token that grants revising this component, sent back as the "
        "x-dfo-write-token header. A server-minted token appears only in this reply; a token "
        "the create sent as write_token is echoed, and a replayed create returns it again."
    )
    composition_write_token: str | None = Field(
        default=None,
        description="the cpw_ token that grants creating components into the composition "
        'this create started with composition_id "new", sent back as the x-dfo-write-token '
        "header. Present only on that create.",
    )
    retention: RetentionModel | None = Field(
        default=None,
        description="how long the frame the new card draws can still be fetched, as a read "
        "states it. The frame is held for 30 days from when DFO stored it, until a share first "
        "includes the card. Null for a card that draws no frame, or one whose frame DFO holds no "
        "version record of",
    )


# -- component read (dfo_apis.presentation.doors.components) --------------------


class ComponentReadResponse(BaseModel):
    """`GET /api/presentation/components/{component_id}`'s 200 body."""

    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(description="the read component's own id")
    revision: int = Field(description="the revision this read reports")
    catalog_version: str = Field(description="the catalogue release this revision minted under")
    composition_id: str | None = Field(
        description="the composition this component belongs to, null outside one"
    )
    composition_revision: int | None = Field(
        description="the composition's current head revision, null outside one"
    )
    stored_intent: dict[str, object] = Field(
        description="this revision's own stored intent, exactly as minted"
    )
    fact_summary: FactSummaryModel = Field(
        description="the closed, token-capped fact summary this revision reports"
    )
    resolved_payload: dict[str, object] = Field(description=_RESOLVED_PAYLOAD_DESCRIPTION)
    period_mode: Literal["fixed", "rolling"] = Field(description=_PERIOD_MODE_DESCRIPTION)
    period_start: str | None = Field(description=_PERIOD_START_DESCRIPTION)
    period_end: str | None = Field(description=_PERIOD_END_DESCRIPTION)
    latest_periods: int | None = Field(ge=1, description=_LATEST_PERIODS_DESCRIPTION)
    period_grain: Literal["year", "month", "day"] | None = Field(
        description=_PERIOD_GRAIN_DESCRIPTION
    )
    retention: RetentionModel | None = Field(
        default=None,
        description="how long the frame this reply draws can still be fetched, counted from "
        "when DFO stored it. It is the stored frame on a read and the named frame on a render. "
        "A card's frame stays in the 30-day working tier until a share first includes the "
        "card. Once `held_until` has passed the frame can refuse `frame_unavailable`. Fetch "
        "the card's data with latest=True to draw from current data. Null for a card that draws no frame, "
        "or one whose frame DFO holds no version record of",
    )


# -- shares (dfo_apis.presentation.shares.door) ---------------------------------


class ShareWriteResponse(BaseModel):
    """`PUT /api/presentation/shares/{share_id}`'s 200 body: where the replaced share lives."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the share's id, 8 letters and digits")
    url: str = Field(description="the share's page on the public website, /s/<id>")
    embed_url: str = Field(description="the share's embeddable page, /embed/<id>")
    data_urls: list[str] = Field(
        description="one JSON data URL per slot, in slot order. A slot keeps its URL across "
        "replacements, so data_urls[0] always reads the share's first slot"
    )
    revision: int = Field(description="the share revision this write made, 1 on a create")
    latest: bool = Field(
        description="true for a live share, which follows new data, false for a snapshot, "
        "which keeps the versions its cards drew when it was made"
    )


class SharedResponse(ShareWriteResponse):
    """`POST /api/presentation/shares`'s 201 body."""

    write_token: str = Field(
        description="the shw_ token that grants replacing and deleting this share, sent back as "
        "the x-dfo-write-token header. It appears only in this reply, so keep it secret"
    )


class ShareImportResponse(BaseModel):
    """`PUT /api/presentation/shares/{share_id}/import`'s 201 and 200 body."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the share's id, 8 letters and digits, as the path names it")
    imported: bool = Field(
        description="true when this call stored the share, false when an earlier import had"
    )


class ShareSampleModel(BaseModel):
    """One share a sample drew."""

    model_config = ConfigDict(extra="forbid")

    share_id: str = Field(description="the share's id, 8 letters and digits")
    kind: Literal["card", "canvas", "search", "conversation"] = Field(
        description="what the share publishes"
    )
    mode: Literal["live", "snapshot"] = Field(description="the share's mode")
    created_at: str = Field(description="when the share was made, as an ISO 8601 timestamp")
    slots: int = Field(description="how many slots of the share's latest revision show a card")


class ShareSampleResponse(BaseModel):
    """`GET /api/presentation/share-sample`'s 200 body."""

    model_config = ConfigDict(extra="forbid")

    shares: list[ShareSampleModel] = Field(
        description="up to limit shares drawn at random from those not taken down, in no order"
    )


class ShareFrameModel(BaseModel):
    """The frame a slot's card revision draws."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the frame's spec_ or ops_ id")
    content_version: str = Field(description="the frame's cv_ or ocv_ content version")


class ShareCardModel(BaseModel):
    """The card revision a slot shows."""

    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(description="the card's cmp_ id")
    revision: int = Field(description="the card revision the slot shows")
    frame: ShareFrameModel | None = Field(
        description="the frame the card revision draws, null for a card that draws none or an "
        "imported slot whose frame was not recorded"
    )


class ShareSlotModel(BaseModel):
    """One numbered slot of a share."""

    model_config = ConfigDict(extra="forbid")

    slot: int = Field(description="the slot's number, from 1")
    card: ShareCardModel | None = Field(
        description="the card the slot shows, null for a slot a replacement with fewer cards "
        "left empty"
    )
    data_url: str = Field(description="the slot's JSON data URL")


class ShareReadResponse(BaseModel):
    """`GET /api/presentation/shares/{share_id}`'s 200 body. It omits the write token."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the share's id, 8 letters and digits")
    kind: Literal["card", "canvas", "search", "conversation"] = Field(
        description="what the share publishes"
    )
    mode: Literal["live", "snapshot"] = Field(
        description="live follows new data, snapshot keeps the versions its cards drew when it "
        "was made"
    )
    title: str | None = Field(description="the share's title, null when it has none")
    revision: int = Field(description="the share's latest revision")
    slots: list[ShareSlotModel] = Field(
        description="every slot the share has had, in order. A search share has none"
    )
    payload: object = Field(
        description="website-owned JSON stored with the share, null when there is none. A stored card on a "
        "withdrawn version is a text card that says so. A share that lost a card, or whose "
        "conversation once showed a card on a withdrawn version, has a notice in place of each "
        "text the assistant wrote"
    )
    created_at: str = Field(description="when the share was made, as an ISO 8601 timestamp")


class ShareSlotDataResponse(BaseModel):
    """`GET /api/presentation/shares/{share_id}/slots/{slot}/data`'s JSON body."""

    model_config = ConfigDict(extra="forbid")

    share_id: str = Field(description="the share's id")
    slot: int = Field(description="the slot's number, from 1")
    mode: Literal["live", "snapshot"] = Field(description="the share's mode")
    freshness: Literal["current", "stale", "pending"] = Field(
        description="current: the newest data DFO found at its last check, at most 15 minutes "
        "ago, a snapshot's own rows, or the rows of a named frame that is the slot's newest; "
        "pending: newer data is building and these rows are the last check's; stale: DFO could "
        "not check, the card cannot be drawn on the newer data, or the named frame is one the "
        "slot has served something after, and these rows are older"
    )
    component_id: str = Field(description="the card the slot shows")
    revision: int = Field(description="the card revision the slot shows")
    frame: ShareFrameModel = Field(description="the frame these rows come from")
    rows: list[dict[str, object]] = Field(
        description="the rows behind every value the card shows, one object per row, keyed by "
        "the columns of the card's data file"
    )


class ShareSlotCardResponse(ComponentReadResponse):
    """`GET /api/presentation/shares/{share_id}/slots/{slot}`'s body: the slot's card as a
    component read states it, drawn on the frame the slot serves."""

    retention: RetentionModel | None = Field(
        default=None,
        description="how long the frame the card is drawn on can still be fetched, counted "
        "from when DFO stored it. Null for a card that draws no frame, or one whose frame DFO "
        "holds no version record of",
    )
    frame: ShareFrameModel | None = Field(
        description="the frame the card is drawn on, the frame the slot's data route serves and "
        "the share's history lists. Send its spec_id and content_version, with this read's "
        "component_id and revision, to either slot route to read this card on this frame while "
        "the slot holds the card and DFO holds the frame. Null for a card that draws no frame"
    )
    freshness: Literal["current", "stale", "pending"] = Field(
        description="as the slot's data route states it: current, the newest data DFO found "
        "at its last check, a snapshot's own frame, or a named frame that is the slot's "
        "newest; pending, newer data is building and the card is drawn on the last check's "
        "frame; stale, DFO could not check, the card cannot be drawn on the newer data, or "
        "the named frame is one the slot has served something after, and the card is drawn "
        "on an older frame"
    )


class ShareRetentionModel(BaseModel):
    """How long a served frame can still be fetched."""

    model_config = ConfigDict(extra="forbid")

    pinned: bool = Field(description="whether the frame is in the pinned tier, with no expiry")
    held_until: str | None = Field(
        default=None,
        description="when a working-tier frame stops being guaranteed, 30 days after DFO "
        "stored it, and absent when pinned",
    )


class ShareServedModel(BaseModel):
    """One entry of what a share's slot showed: a frame it served, or no card."""

    model_config = ConfigDict(extra="forbid")

    slot: int = Field(description="the slot, from 1")
    component_id: str | None = Field(
        description="the card the slot showed, null when a replace left the slot empty"
    )
    revision: int | None = Field(
        description="the card revision the slot showed, null when the slot was empty"
    )
    frame: ShareFrameModel | None = Field(
        description="the frame served, null when the slot was empty"
    )
    rendering: dict[str, object] | None = Field(
        description="the rendering the card revision recorded for its frame, null when "
        "unrecorded or when the slot was empty"
    )
    first_served_at: str = Field(
        description="when the slot began to show this, ISO 8601: the write or the first read "
        "that served it"
    )
    retention: ShareRetentionModel | None = Field(
        description="the frame's retention, null when DFO holds no record of it or the slot "
        "was empty"
    )
    fetchable: bool = Field(
        description="whether the frame's retention still holds, false when the slot was empty"
    )


class ShareHistoryResponse(BaseModel):
    """`GET /api/presentation/shares/{share_id}/history`'s 200 body."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the share's id")
    served: list[ShareServedModel] = Field(
        description="what each slot showed, newest first, an entry each time it changed, up "
        "to the page's limit"
    )
    next: str | None = Field(
        description="the cursor of the next page, to send as before, or null on the last page"
    )


# -- meta (dfo_apis.presentation.doors.meta) -------------------------------------


class CapabilitiesResponse(BaseModel):
    """`GET /api/presentation/capabilities`'s body. It carries this
    surface's own hashed `capability_version` beside the unhashed
    `catalog_version`."""

    model_config = ConfigDict(extra="forbid")

    capability_version: str = Field(
        description="a content hash over every capability-bearing field of the release "
        "this deployment serves"
    )
    catalog_version: str = Field(description="the catalogue release this deployment serves")
    build: str = Field(
        description="the commit sha the image was built from, the same value the "
        "x-dfo-commit response header carries"
    )


# -- frame view (dfo_apis.presentation.doors.frames) -----------------------------


class FrameDimensionSummary(BaseModel):
    """One dimension of a frame's structural view (`GET .../frames/{...}`
    with neither `dimension` nor `query` given). Its values are capped to
    the per-dimension listing cap."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="this dimension's own column name")
    values: list[str] = Field(description="this dimension's own values, capped")
    total_count: int = Field(
        description=(
            "this dimension's own count of non-null values before capping; a null is no "
            "value, so where `holds_null` is true and a select leaves this dimension unbound, "
            "the rows holding a null resolve one series more than `total_count`, unless the "
            "dimension is a facet (`unit`, `measurementMethod`, `provenance`): an unbound "
            "facet never splits a series, so its null adds none"
        )
    )
    truncated: bool = Field(description="whether this dimension's values list was capped")
    plural: bool = Field(
        description=(
            "whether this frame's series hold more than one value of this dimension, a null "
            "counting as one; the estimates continuing a series hold its method, so they "
            "leave measurementMethod not plural"
        )
    )
    holds_null: bool = Field(
        description="whether any row of this frame holds a null in this dimension's column"
    )


class FrameDimensionMatch(BaseModel):
    """One dimension of a frame's query-filtered view (`?query=` given,
    `dimension` absent). Its values are filtered to those matching the
    query."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="this dimension's own column name")
    values: list[str] = Field(description="this dimension's own values matching the query")
    matched_count: int = Field(description="how many of this dimension's values matched the query")


class FrameStructuralViewResponse(BaseModel):
    """`GET /api/presentation/frames/{spec_id}/{content_version}`'s body
    with neither `dimension` nor `query` given. It reports the frame's own
    structural view, every dimension capped."""

    model_config = ConfigDict(extra="forbid")

    dimensions: list[FrameDimensionSummary] = Field(
        description="every dimension this frame declares"
    )
    period_grain: str = Field(description="this frame's own period grain")
    coverage: tuple[str, str] | None = Field(
        description="this frame's own [start, end] period coverage, null if it has none"
    )
    series_count: int = Field(description="how many distinct series this frame resolves")
    selects_per_period: bool = Field(
        description=(
            "whether this frame keeps a selection of entities in each period, as a rank over "
            "each period with a limit upstream keeps each period's top or bottom entities; "
            "a table over such a frame lists only the rows each period kept, plus a missing "
            "row per series in a period the frame holds no row in, and its row count must "
            "be read from the frame's rows"
        )
    )
    labels: dict[str, str] = Field(
        description=(
            "the label of each listed value that has one, by value; a value with no label is absent"
        ),
    )


class FrameDimensionValuesResponse(BaseModel):
    """`GET /api/presentation/frames/{spec_id}/{content_version}?dimension=`'s
    body. It reports one dimension's full value list, read fresh and
    uncapped. Given alongside `?query=`, `values` and `total_count`
    describe only the values matching the query."""

    model_config = ConfigDict(extra="forbid")

    dimension: str = Field(description="the dimension this response reports")
    values: list[str] = Field(
        description="every value this dimension carries, uncapped, or only the values "
        "matching `query` when it is given"
    )
    total_count: int = Field(
        description="how many values this dimension carries, or how many match `query` when "
        "it is given"
    )
    labels: dict[str, str] = Field(
        description=(
            "the label of each listed value that has one, by value; a value with no label is absent"
        ),
    )


class FrameFilteredViewResponse(BaseModel):
    """`GET /api/presentation/frames/{spec_id}/{content_version}?query=`'s
    body (`dimension` absent). It reports every dimension this frame
    declares, filtered to values matching the query, counts kept."""

    model_config = ConfigDict(extra="forbid")

    dimensions: list[FrameDimensionMatch] = Field(
        description="every dimension this frame declares, filtered"
    )
    period_grain: str = Field(description="this frame's own period grain")
    coverage: tuple[str, str] | None = Field(
        description="this frame's own [start, end] period coverage, null if it has none"
    )
    labels: dict[str, str] = Field(
        description=(
            "the label of each listed value that has one, by value; a value with no label is absent"
        ),
    )


FrameViewResponse = (
    FrameStructuralViewResponse | FrameDimensionValuesResponse | FrameFilteredViewResponse
)


class _NewestFrame(BaseModel):
    spec_id: str = Field(
        description="the served id of the dataset read, which differs from the requested id "
        "when that id now serves under another"
    )
    content_version: str = Field(description="the version of the dataset read, its newest")


class NewestFrameStructuralViewResponse(FrameStructuralViewResponse, _NewestFrame):
    """`GET /api/presentation/frames/{spec_id}`'s body with neither `dimension` nor `query`
    given: the structural view of the frame it resolved, and that frame's pair."""


class NewestFrameDimensionValuesResponse(FrameDimensionValuesResponse, _NewestFrame):
    """`GET /api/presentation/frames/{spec_id}?dimension=`'s body: one dimension's values in
    the frame it resolved, and that frame's pair."""


class NewestFrameFilteredViewResponse(FrameFilteredViewResponse, _NewestFrame):
    """`GET /api/presentation/frames/{spec_id}?query=`'s body: the filtered view of the frame
    it resolved, and that frame's pair."""


NewestFrameViewResponse = (
    NewestFrameStructuralViewResponse
    | NewestFrameDimensionValuesResponse
    | NewestFrameFilteredViewResponse
)


# -- release (dfo_apis.presentation.doors.release) -------------------------------


class ReleaseLimits(BaseModel):
    """The cap of each limit a chart's select and window can reach, keyed by limit name.
    The catalogue's schemas own `MAX_LINE_CHART_SERIES`, `MAX_TABLE_ROWS` and
    `MAX_POINTS_PER_SERIES`; a release builds only when its `line_chart` intent schema caps
    its select array, its `table` component schema caps `rows`, and its `line_chart` and
    `bar_chart` component schemas cap a series' `points` and their `series` alike. The
    assembler's policy owns `MAX_SERIES_PER_COMPONENT`, no looser than the chart schemas'
    `series` cap (`CatalogueRelease.chart_max_series`)."""

    model_config = ConfigDict(extra="forbid")

    MAX_LINE_CHART_SERIES: StrictInt = Field(
        gt=0,
        description="series a line chart draws, the `maxItems` of the select array in the "
        "catalogue's `line_chart` intent schema, which a release must state to build; "
        "checked where a write creates a line chart or changes its select",
    )
    MAX_SERIES_PER_COMPONENT: StrictInt = Field(
        gt=0,
        description="series any component may resolve, the assembler's policy; a release "
        "builds only when its `line_chart` and `bar_chart` component schemas hold at least "
        "this many `series`. It counts the series a select resolves, one per distinct key "
        "among the frame rows its bindings match, checked once every binding resolves on "
        "every write and render but a line chart's write held to MAX_LINE_CHART_SERIES",
    )
    MAX_TABLE_ROWS: StrictInt = Field(
        gt=0,
        description="rows a table lists, the `maxItems` of `rows` in the catalogue's `table` "
        "component schema, which a release must state to build: its series times the periods "
        "of its window, or, on a frame keeping a selection in each period, the points the "
        "selection keeps",
    )
    MAX_POINTS_PER_SERIES: StrictInt = Field(
        gt=0,
        description="periods a window spans at the frame's grain, for every component type, "
        "tables included: the `maxItems` of a series' `points` in the catalogue's "
        "`line_chart` and `bar_chart` component schemas, which a release must state alike "
        "to build",
    )


class ReleaseDocumentResponse(BaseModel):
    """`GET /api/presentation/release`'s body. It carries the pinned
    catalogue release's own identity and the vocabulary a client needs
    to mount tools without a second, out-of-band fetch of the catalogue
    bundle."""

    model_config = ConfigDict(extra="forbid")

    catalog_version: str = Field(description="the catalogue release this deployment serves")
    schema_version: int = Field(
        description="the envelope schema version this release resolves against"
    )
    member_types: list[str] = Field(
        description="every component type this release's catalogue defines"
    )
    constraint_ids: list[str] = Field(
        description="every constraint id this release's registry enforces"
    )
    retry_modes: dict[str, str] = Field(
        description="`retry_modes` is the headline mode per code, and the per-response "
        "`retryable` boolean is the authoritative value for every code. `schema_invalid` and "
        "`frame_unavailable` vary by cause, and `request_invalid` is always false although its "
        "headline mode is `correct_and_retry`."
    )
    envelope_schema: dict[str, object] = Field(
        description="the envelope JSON Schema this release's assembler validates a minted "
        "envelope against; every create/revise/read body's `resolved_payload` conforms to it"
    )
    component_schemas: dict[str, dict[str, object]] = Field(
        description="each member type's own component JSON Schema, keyed by member type. "
        "`envelope_schema`'s `component` field `$ref`s these schemas by their own `$id`, which "
        "otherwise resolves nowhere, so a client validating `resolved_payload` resolves those "
        "`$ref`s against this map"
    )
    intent_schemas_tolerant: dict[str, dict[str, object]] = Field(
        description="each member type's own tolerant intent schema"
    )
    minimal_intents: dict[str, dict[str, object]] = Field(
        description="each member type's own minimal legal intent"
    )
    limits: ReleaseLimits = Field(
        description="the chart limits a write is checked against, keyed by the `limit_name` "
        "a refusal of each states. A write over one is refused `resource_exhausted` with that "
        "`limit_name`"
    )
