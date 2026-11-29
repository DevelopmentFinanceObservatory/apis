"""What a verb call returns beside its frame: `VerbResult`, its declared JSON
Schema, and each verb's declared implementation version.

`calls.call_verb` builds a `VerbResult` for every result and puts its JSON
form in the call's `summary`, so a service returning it and an MCP tool
declaring `VERB_OUTPUT_SCHEMA` as its output schema state one shape. A
refusal (`refusal.Refusal.as_json`) never goes through `VerbResult`.

`role_keys` and `stat_var_count` are read off the result frame via
`observed_shape` below. `dropped_key_count` and `right_dropped_key_count` are
the shape facts a frame cannot state, the keys a verb left out of it.
`stat_vars_summed` is a fact of the roots the call read, which the verb never
sees: the analysis answer states it beside the summary
(`datasets_api.doors.analysis.AnalysisReady.stat_vars_summed`), so the
summary leaves it out and a client of that answer fills it in.

Every verb declares version "1" until the toolkit's first release.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from pydantic import BaseModel, ConfigDict, Field

from dfo_analysis_engine.artifact import Exclusion, Observation, Time

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dfo_frame_grammar import Frame


class StatVarsSummed(BaseModel):
    """A root a call read summed over its StatVars into one series: the dataset version
    it summed into and how many StatVars with data the sum added (its `sum_variables`
    step's `summed.count`). A sum covers at least two StatVars.

    The model reads tolerantly (`extra="ignore"`): a client pinned to an older engine
    reads an answer whose entries carry a field added later, since the two services
    deploy apart. The analysis door builds each entry from typed fields of its own, so
    refusing extras there would catch nothing."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    spec_id: str
    content_version: str
    count: int = Field(ge=2)


class VerbResult(BaseModel):
    """What every verb tool returns as `structuredContent`.

    - `spec_id`/`content_version`: the `{spec_id, content_version}` pair the
      next chained call's own `frame_ref` binds to.
    - `frame_content_version`: the stored output frame's own frame-grammar `cv_`.
    - `rows`: the stored frame's own row count, including 0. Named `rows` to
      match `Exclusion.rows` and data-mcp's `Manifest.rows` -- one name for
      the same concept across both servers.
    - `role_keys`: the frame's own role columns, sorted as `Frame.build` sorts
      them -- `()` for a keyless verb output.
    - `stat_var_count`: distinct `stat_var`s the frame carries; 0 when
      `rows` is 0.
    - `dropped_key_count`: how many keys of the first input (`frame_ref`)
      the result holds no row for. For a keyed `quotient_of` or `share_of`,
      the numerator keys with no denominator group, those sharing no period
      with their group, and for `quotient_of` also those whose every
      matched cell has a zero denominator. For a `join` on role columns,
      the left side's entities that matched in no period. For a `compare`
      or `sum_of` paired by `on`, the left side's members with no partner or
      sharing no period with it. 0 for an un-keyed call and for every
      other verb.
    - `right_dropped_key_count`: how many of a `join`'s right-side
      (`right_frame_ref`) entities matched in no period, or of a paired
      `compare`'s or `sum_of`'s right-side members it dropped. 0 for a join
      on `time_period` alone, an unpaired call, and every other verb.
    - `ranked_before_limit`: how many entries a `rank` call with a `limit`
      ranked before the limit cut them to `rows`: entities, or entity
      periods with `per_period`. `None` for a call with no `limit` and for
      every other verb.
    - `exclusions`/`time`: as `Trace` carries them.
    - `stat_vars_summed`: each dataset version the call read summed over
      more than one StatVar, with how many it summed. Empty when the call
      summed none.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str
    frame_content_version: str
    rows: int = Field(ge=0)
    role_keys: tuple[str, ...] = ()
    stat_var_count: int = Field(ge=0)
    dropped_key_count: int = Field(default=0, ge=0)
    right_dropped_key_count: int = Field(default=0, ge=0)
    ranked_before_limit: int | None = Field(default=None, ge=0)
    exclusions: tuple[Exclusion, ...] = ()
    time: Time = Field(default_factory=Observation)
    stat_vars_summed: tuple[StatVarsSummed, ...] = ()


VERB_OUTPUT_SCHEMA: dict[str, Any] = VerbResult.model_json_schema(mode="serialization")

IMPLEMENTATION_VERSIONS: Mapping[str, str] = {
    "aggregate": "1",
    "compare": "1",
    "growth": "1",
    "rank": "1",
    "share_of": "1",
    "join": "1",
    "filter": "1",
    "sum_of": "1",
    "quotient_of": "1",
}


def observed_shape(frame: Frame) -> tuple[tuple[str, ...], int]:
    """`frame`'s own role columns and its distinct `stat_var` count, read off
    the built frame. `grammar.derive_columns` pins the column order as
    `stat_var`, the role columns, `time_period`, `value`, `unit`, the facet
    columns, `status`, so the role columns are every column between the
    first and `time_period`.
    """
    roles = frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]
    return roles, len(frame.table.column(0).unique())
