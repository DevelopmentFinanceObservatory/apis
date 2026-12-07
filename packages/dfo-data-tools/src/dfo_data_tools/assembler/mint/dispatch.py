"""Builds and validates type-specific components, provenance, and versioned envelopes."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.core.ports import ResolvedFrame
from dfo_data_tools.assembler.intents.bind import BoundSeries
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.assembler.mint.builders import (
    _build_bar_chart,
    _build_line_chart,
    _build_note_narration,
    _build_source_card,
    _build_stat_card,
    _build_table,
)
from dfo_data_tools.assembler.mint.provenance import (
    ChangeLeftOut,
    _build_all_sources,
    _build_frameless_provenance,
    _build_provenance,
    _build_sources,
    card_derivation_steps,
    drawn_rows,
)
from dfo_data_tools.assembler.mint.source_refs import check_source_refs
from dfo_data_tools.assembler.mint.validate import COMPONENT_PATH, _validate, component_registry


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


@dataclass(frozen=True)
class MintedComponent:
    """Minted component and provenance. `description` is the card revision's description, and
    `None` for a card that includes none (`dfo_data_tools.assembler.mint.card_description`). `source_ids` maps
    the frame's source ref behind each `provenance.sources` entry, `None` for rows naming none,
    to the entry's id.
    `drawn` is the frame rows the card draws (`provenance.drawn_rows`), `None` for a card that
    binds no observation group and so draws the whole frame. `drawn_periods` is the periods behind those
    rows, keyed by bound observation group id (`_drawn_periods`). The description's lead is chosen from
    them, a stat card's narrowed to its headline period
    (`dfo_data_tools.assembler.mint.card_description.with_card_description`). `change_left_out` is the change a
    stat card's intent asks for and the card leaves out, which its description states as a
    caveat and its provenance otherwise as a warning (`dfo_data_tools.assembler.pipeline.candidate`)."""

    component: Mapping[str, object]
    provenance: Mapping[str, object]
    description: Mapping[str, object] | None = None
    source_ids: Mapping[str | None, str] = field(default_factory=dict)
    drawn: Sequence[Mapping[str, object]] | None = None
    drawn_periods: Mapping[str, frozenset[str]] = field(default_factory=dict)
    change_left_out: ChangeLeftOut | None = None


def mint_component(
    *,
    member: str,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame | None,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    release: CatalogueRelease,
    clock: Callable[[], datetime.datetime] = _utc_now,
) -> MintedComponent:
    if member == "note_narration":
        # No frame, no sources, nothing to pin -- the write-side grammar
        # has no `frame_ref` field for this member.
        component, _ = _build_note_narration(merged_intent=merged_intent)
        _validate(
            schema=release.component_schemas[member],
            instance=component,
            at=COMPONENT_PATH,
            legal_fields=tuple(
                sorted(
                    cast(
                        Mapping[str, object],
                        release.component_schemas[member].get("properties", {}),
                    )
                )
            ),
            registry=component_registry(release),
        )
        provenance = _build_frameless_provenance(clock=clock)
        return MintedComponent(component=component, provenance=provenance)

    assert resolved_frame is not None  # every member but note_narration resolves a frame

    if member == "source_card":
        # Every source the frame's rows include, not only the ones a
        # resolved observation group happened to reference -- source_card binds no
        # observation group.
        sources, source_id_by_raw_ref = _build_all_sources(resolved_frame=resolved_frame)
    else:
        sources, source_id_by_raw_ref = _build_sources(
            bound_series=bound_series, resolved_frame=resolved_frame
        )

    change_left_out: ChangeLeftOut | None = None
    if member == "line_chart":
        component, observed_periods = _build_line_chart(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "bar_chart":
        component, observed_periods = _build_bar_chart(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "table":
        component, observed_periods = _build_table(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "stat_card":
        component, observed_periods, change_left_out = _build_stat_card(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
        )
    elif member == "source_card":
        component, observed_periods = _build_source_card(sources=sources)
    else:
        raise AssertionError(f"mint_component has no builder for catalogue member {member!r}")

    _validate(
        schema=release.component_schemas[member],
        instance=component,
        at=COMPONENT_PATH,
        legal_fields=tuple(
            sorted(
                cast(Mapping[str, object], release.component_schemas[member].get("properties", {}))
            )
        ),
        registry=component_registry(release),
    )

    drawn_periods = _drawn_periods(
        member=member,
        component=component,
        bound_series=bound_series,
        observed_periods=observed_periods,
    )
    drawn = drawn_rows(series=series, periods=drawn_periods)
    provenance = _build_provenance(
        resolved_frame=resolved_frame,
        sources=sources,
        card_steps=card_derivation_steps(component),
        clock=clock,
        drawn=drawn,
    )
    return MintedComponent(
        component=component,
        provenance=provenance,
        source_ids=source_id_by_raw_ref,
        drawn=drawn,
        drawn_periods=drawn_periods,
        change_left_out=change_left_out,
    )


def _drawn_periods(
    *,
    member: str,
    component: Mapping[str, object],
    bound_series: Sequence[BoundSeries],
    observed_periods: frozenset[str],
) -> dict[str, frozenset[str]]:
    """The periods of each bound observation group the card draws. A stat card draws its headline period
    and its change's basis periods of its primary observation group alone. Any other card draws each
    observation group's points with a value among the periods its builder observed
    (`observed_periods`), such as an entity-mode bar chart's one shared period."""
    if member == "stat_card":
        change = cast("Mapping[str, object] | None", component.get("change"))
        basis = cast("Sequence[str]", change["basis"]) if change is not None else ()
        drawn = frozenset({cast(str, component["period"]), *basis})
        return {bound_series[0].id: drawn} if bound_series else {}
    return {
        bound.id: observed_periods
        & {cast(str, point["period"]) for point in bound.points if "value" in point}
        for bound in bound_series
    }


def stamp_envelope(
    *, minted: MintedComponent, component_id: str, revision: int, release: CatalogueRelease
) -> dict[str, object]:
    """The envelope of `minted` at `component_id` and `revision`, with its description where
    it includes one, validated against the release's envelope schema. Each component
    `source_ref` and `source_refs` entry must name a source the envelope lists
    (`check_source_refs`)."""
    envelope: dict[str, object] = {
        "schema_version": release.schema_version,
        "catalog_version": release.catalog_version,
        "component_id": component_id,
        "revision": revision,
        "provenance": minted.provenance,
        "component": minted.component,
    }
    if minted.description is not None:
        envelope["description"] = minted.description
    _validate(
        schema=release.envelope_schema,
        instance=envelope,
        at=(),
        legal_fields=tuple(
            sorted(cast("Mapping[str, object]", release.envelope_schema.get("properties", {})))
        ),
        registry=component_registry(release),
    )
    check_source_refs(envelope)
    return envelope
