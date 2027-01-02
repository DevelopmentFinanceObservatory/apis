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
    build_bar_chart,
    build_line_chart,
    build_note_narration,
    build_source_card,
    build_stat_card,
    build_table,
)
from dfo_data_tools.assembler.mint.provenance import (
    ChangeLeftOut,
    build_all_sources,
    build_frameless_provenance,
    build_provenance,
    build_sources,
    card_derivation_steps,
    drawn_rows,
)
from dfo_data_tools.assembler.mint.source_refs import check_source_refs
from dfo_data_tools.assembler.mint.validate import COMPONENT_PATH, component_registry, validate


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


@dataclass(frozen=True)
class MintedComponent:
    """Minted component and provenance.

    `source_ids` maps each source ref, `None` for rows naming none, to its entry id. `drawn` is
    `None` for a card that binds no observation group and draws the whole frame.
    """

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
        component, _ = build_note_narration(merged_intent=merged_intent)
        validate(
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
        provenance = build_frameless_provenance(clock=clock)
        return MintedComponent(component=component, provenance=provenance)

    assert resolved_frame is not None  # every member but note_narration resolves a frame

    if member == "source_card":
        # `source_card` binds no observation group, so it lists every source of the frame's rows.
        sources, source_id_by_raw_ref = build_all_sources(resolved_frame=resolved_frame)
    else:
        sources, source_id_by_raw_ref = build_sources(
            bound_series=bound_series, resolved_frame=resolved_frame
        )

    change_left_out: ChangeLeftOut | None = None
    if member == "line_chart":
        component, observed_periods = build_line_chart(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "bar_chart":
        component, observed_periods = build_bar_chart(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "table":
        component, observed_periods = build_table(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
            source_id_by_raw_ref=source_id_by_raw_ref,
        )
    elif member == "stat_card":
        component, observed_periods, change_left_out = build_stat_card(
            merged_intent=merged_intent,
            resolved_frame=resolved_frame,
            series=series,
            bound_series=bound_series,
        )
    elif member == "source_card":
        component, observed_periods = build_source_card(sources=sources)
    else:
        raise AssertionError(f"mint_component has no builder for catalogue member {member!r}")

    validate(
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

    drawn_periods = member_drawn_periods(
        member=member,
        component=component,
        bound_series=bound_series,
        observed_periods=observed_periods,
    )
    drawn = drawn_rows(series=series, periods=drawn_periods)
    provenance = build_provenance(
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


def member_drawn_periods(
    *,
    member: str,
    component: Mapping[str, object],
    bound_series: Sequence[BoundSeries],
    observed_periods: frozenset[str],
) -> dict[str, frozenset[str]]:
    """The periods of each bound observation group the card draws."""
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
    """The validated envelope of `minted`. Every source ref must name a listed source."""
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
    validate(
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
