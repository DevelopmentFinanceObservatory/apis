from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, PrivateAttr

from dfo_apis.search.models.terms.base import StrictModel
from dfo_apis.search.models.terms.dataset_ref import DatasetRef
from dfo_apis.search.models.terms.vocab import EntryPath
from dfo_data_tools.platform.wire.diagnostics import WarningSeverity

# QueryEcho, Warning, Timing, Diagnostics


class QueryEcho(StrictModel):
    """What the response was understood to be answering."""

    entry_path: EntryPath = Field(description="which input was used")
    raw_query: str | None = Field(
        default=None, description="the original query text, when one was supplied"
    )
    normalized_query: str | None = Field(
        default=None,
        description="normalised query text, when extraction ran",
    )
    extract_skipped: bool = Field(
        description="true when the extraction step was skipped for this request"
    )


type Menu = Literal["slot", "entity", "facet", "currency"]
"""A kind of option menu a part lists."""


def _is_none(value: object) -> bool:
    return value is None


class Warning(StrictModel):
    """A run-health signal. Note: this name shadows the Python builtin Warning.

    Only `observations_series_truncated`, `elected_shape_no_data`, `un_system_unavailable`,
    `whole_total_available`, `bilateral_reading_unavailable`, `currency_unmapped_omitted`,
    `deflator_missing_omitted`, `deflator_projected`, `role_scope_defaulted`,
    `stated_choice_not_applied`, `exchange_rate_direction`,
    `exchange_rate_currency_unsettled` and a
    `query_qualifier_dropped` warning about a requested exclusion, one naming an excluded
    organisation the answer counts as a party or one that removed nothing, set `params`. A `None` `params` is left out of every dump, so other codes' warnings stay
    exactly `{code, severity, message}` plus `spec_id` where one applies.
    """

    code: str = Field(
        description=(
            "stable machine code from the platform registry, lower snake_case, "
            "e.g. date_coverage_partial, binding_folded"
        )
    )
    severity: WarningSeverity = Field(description="the severity level")
    message: str = Field(description="human-readable explanation of the warning")
    spec_id: DatasetRef | None = Field(
        default=None,
        description=(
            "the spec_id this warning attaches to, when it concerns one returned "
            "spec specifically; omitted otherwise"
        ),
    )
    params: dict[str, int | str | list[str]] | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "the counts and labels the message states, for a client to compose its own "
            "text. observations_series_truncated: {shown, total, order}, the series shown, "
            "the confirmed series behind them, and how the shown series were chosen: "
            "'ranked' (the most recent and largest) or 'fixed' (a selection made before "
            "values were read, not ranked by value). elected_shape_no_data: {no_data, "
            "elected}, the labels of the readings with no data and of the readings "
            "answered instead. un_system_unavailable: {places, variables, variable_labels}, "
            "the place dcids the UN front door refused, the variables of the UN reads that "
            "failed, each empty when none, and each variable's graph name, in variables "
            "order, '' where the graph holds none; a warning without params says the UN "
            "search itself was "
            "unavailable. whole_total_available: {total, total_label, whole_of}, the dcid "
            "and label of the total the source publishes for the side the answer lists "
            "member by member, and the classes of party it covers, comma-joined (official, "
            "private, residual). bilateral_reading_unavailable: {why, slot}, why a DAC2a "
            "total ODA answer could not read its bilateral destinations alone, one of the "
            "reasons dfo-spec-kit's registries/warning-reasons.json lists for the code "
            "(destination_unclassified, option_not_covered, read_window_not_covered, "
            "scope_undecided, slot_not_served), and for slot_not_served alone the property "
            "of the slot the bilateral composite cannot serve. "
            "stated_choice_not_applied: {axis, stated, served?, cause, why?}, the axis and "
            "the option id the request's words state, the option the axis holds (absent "
            "where the part has no choice on the axis), the cause the answer leaves it out "
            "for, and for provider_not_offered alone why, one of the reasons "
            "dfo-spec-kit's registries/warning-reasons.json lists for the code. "
            "currency_unmapped_omitted: {count, entities, entity_labels}, "
            "how many entities the conversion left out, the dcids of the first ten, sorted, "
            "and each one's name, in entities order, '' where the conversion tables hold "
            "none, which is usual here, since an entity no currency names, such as a "
            "regional aggregate, is rarely in those tables; its dcid stays in entities. "
            "deflator_missing_omitted: the same with entity_years, the years each "
            "entity's rows were left out, as runs of consecutive years ('1990-2001, 2004'), "
            "in entities order; a warning without params says the loaded tables cannot tell "
            "which entities. deflator_projected: {count, examples}, how many rows took a "
            "projected rate or deflator, and at most ten distinct entity@year keys among them, "
            "sorted; count counts rows, not keys, and examples may leave keys out. "
            "role_scope_defaulted: {axis}, the open role axis the answer covers in full, "
            "origin or destination. exchange_rate_direction: {from_currency, from_label, "
            "to_currencies, to_labels}, the code and name of the currency the source converts "
            "from, and of each currency the question names that it converts into. "
            "exchange_rate_currency_unsettled: {cause, words?, currencies?, currency_labels?}, "
            "cause several_fit where words of the question name several currencies, with those "
            "words, the codes they fit, the likeliest first, and each one's name in the same "
            "order, or cause unread alone where the currencies the question names were not "
            "checked. query_qualifier_dropped, where the answer counts or may "
            "count an organisation the request left out as a source as a party to the flow: "
            "{exclusion, organisations, roles, evidence}, the requested exclusion as quoted, "
            "the organisations the reading counts or may count, each one's roles in "
            "organisations order, ' or '-joined (provider, recipient, creditor, debtor), and "
            "each one's evidence in the same order: counted where a total the reading binds "
            "is shown to hold it, eligible where the reading takes every party on a role its "
            "dataset publishes it on; an organisation counted on one role and eligible on "
            "another is listed twice, once with each; where a requested exclusion removed "
            "nothing from the answer: {exclusion}, the exclusion as quoted. Omitted for "
            "every other code and every other query_qualifier_dropped warning"
        ),
    )
    _lost_menu: Menu | None = PrivateAttr(default=None)

    @property
    def lost_menu(self) -> Menu | None:
        """The one kind of menu the lost read behind this warning fills, None when the read
        may touch more of the answer. It stays inside the process."""
        return self._lost_menu

    def losing(self, menu: Menu) -> Self:
        """This warning, marked as a lost read that fills `menu` alone."""
        self._lost_menu = menu
        return self


class Timing(StrictModel):
    """Latency breakdown, reused at two scopes: the envelope's own
    diagnostics.timing_ms, where total is the whole request's wall-clock
    elapsed time and by_step names the steps that run once per request,
    shared across every part (coverage; extract; cache_lookup on a raw-text
    request with the response cache active; entity_check on a request that
    runs the place check; sources on a resolution, the time its parts' sources took
    to mint), and a part's own timing_ms, where total sums
    that part's own by_step values and by_step names the steps that part
    ran plus a phase_<name> entry for each phase it ran, holding the time
    no step booked, excluding the shared steps already reported on the
    envelope. A part's shape_arcs, shape_probe, shape_probe_coverage,
    shape_labels, shape_groups, shape_admission, shape_denominators,
    shape_quantity, shape_rank and shape_availability steps are nested inside
    its shape step, so its total leaves them out.
    """

    total: int = Field(description="total latency in milliseconds, at whichever scope this sits")
    by_step: dict[str, int] | None = Field(default=None, description="per-step latency in ms")


class Diagnostics(StrictModel):
    """Run health, warnings, timing, and build stamp."""

    engine_build: str = Field(
        description="the commit sha the image was built from, the same value the "
        "x-dfo-commit response header carries; distinct from schema_version"
    )
    trace_id: str = Field(
        description=(
            "this request's trace_id, shared verbatim with every RFC 9457 "
            "problem-details body and the SSE stream's `done` event"
        )
    )
    warnings: list[Warning] = Field(
        description="degraded-mode, applied-signal, partial-graph signals"
    )
    timing_ms: Timing | None = Field(default=None, description="latency breakdown")
    llm_usage: dict[str, int] | None = Field(
        default=None,
        description=(
            "per-request LLM token counts {input_tokens, output_tokens, cached_tokens}, "
            "plus {jev_input_tokens, jev_output_tokens} when Jev answered a call, "
            "{decision_input_tokens, decision_output_tokens} when the decision model "
            "answered the house move's questions, and "
            "uncounted_calls, the calls sent whose tokens no response reported"
        ),
    )
    timed_out: bool | None = Field(
        default=None,
        description=(
            "True when the pipeline's soft deadline truncated this result to a "
            "partial response; False when it ran to completion. None on the SSE "
            "response event (whose `done` event carries the authoritative flag "
            "instead) -- only resolve_async's buffered ResolveResponse populates "
            "this, since a buffered caller has no `done` event of its own to read."
        ),
    )
