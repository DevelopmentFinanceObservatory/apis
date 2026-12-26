"""Recipes stored with calculated frames and limits shared by their producers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from dfo_data_tools.description.records.steps import (
    MAX_COMPUTED_STEPS,
)

MAX_CELL_CHARS = 1024
MAX_ROWS = 1_000_000
MAX_RECIPE_BYTES = 1_000_000
MAX_RECIPE_LEFT_OUT_SERIES = 2_000
"""The most dropped series a recipe lists. The recipe's byte bound, `MAX_RECIPE_BYTES`, cuts
the list shorter when this many series do not fit (`analysis.left_out_of`)."""
MAX_ECHO_CHARS = 80
MAX_STEPS = MAX_COMPUTED_STEPS

_NORMAL_FORM_HASH_PATTERN = r"^rnf_[0-9a-f]{32}$"
_REPLAY_KEY_PATTERN = r"^rpk_[0-9a-f]{32}$"

# Columns that name no observation groups. A left-out observation group's coordinates must have `stat_var` or a column
# outside these, the columns `dfo_data_tools.assembler.intents.bind.series_label` labels an observation group by.
_UNNAMING_COLUMNS = frozenset(
    {
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
        *FACET_IDENTITY_COLUMNS,
    }
)

ReplayKey = Annotated[str, Field(pattern=_REPLAY_KEY_PATTERN)]

_BoundedText = Annotated[str, Field(min_length=1, max_length=MAX_CELL_CHARS)]


class RecipeLeftOutSeries(BaseModel):
    """One series a rolling anchor left out: it holds no row at the anchor period.

    `coordinates` must name the series, since a reader labels it from them: they hold
    `stat_var`, or at least one entity-role column, which is any column other than the frame
    grammar's fixed columns (`stat_var`, `time_period`, `value`, `unit`, `status`) and its
    facet identity columns (`measurementMethod`, `provenance`). Empty coordinates, and
    coordinates of only those other columns, are refused."""

    model_config = ConfigDict(extra="forbid")

    root: int = Field(
        ge=0,
        description=(
            "index of the population the series belongs to, in the order of the recipe's "
            "populations: one per root dataset"
        ),
    )
    coordinates: dict[str, _BoundedText] = Field(
        description=(
            "the series' dimension values, column name to value. Holds `stat_var` or at "
            "least one entity-role column"
        )
    )
    label: _BoundedText | None = Field(
        default=None,
        description=(
            "the series' display name. Optional: a reader of the recipe resolves the name "
            "from `coordinates` when it is absent"
        ),
    )

    @field_validator("coordinates", mode="after")
    @classmethod
    def _name_the_series(cls, value: dict[str, str]) -> dict[str, str]:
        if STAT_VAR_COLUMN not in value and all(column in _UNNAMING_COLUMNS for column in value):
            raise ValueError(
                f"coordinates must hold {STAT_VAR_COLUMN!r} or an entity-role column; "
                f"{sorted(column[:80] for column in value)} name no series"
            )
        return value


class RecipeAnchor(BaseModel):
    """The period a rolling recipe's `latest` resolved to, and the series it left out."""

    model_config = ConfigDict(extra="forbid")

    period: _BoundedText = Field(description="a period label at the frame's grain")
    rule: Literal["half1"] = Field(
        description="the anchor rule: the newest period at least half of the series hold"
    )
    left_out: list[RecipeLeftOutSeries]


class RecipeStepRef(BaseModel):
    """A derived node of a recipe's `tree`: its verb and its index in depth-first order, the
    tree's top node first and each node before its inputs, slots in the tree's order."""

    model_config = ConfigDict(extra="forbid")

    verb: _BoundedText
    node: int = Field(ge=0)


class RecipeDroppedSeries(BaseModel):
    """One series a step of the recipe dropped for missing or unusable data (a data gap, such
    as a growth endpoint the series lacks or a key the other side holds no partner for)."""

    model_config = ConfigDict(extra="forbid")

    coordinates: dict[str, str] = Field(
        description="the series' dimension values, column name to value, as the step read them"
    )
    step: RecipeStepRef
    side: Literal["data", "other"] = Field(
        description="the step input the series came from, in the analysis call's words"
    )
    reason: _BoundedText = Field(description="the engine's exclusion reason")
    rows: int = Field(ge=1, description="the rows of the series the step left out")


class RecipeLeftOut(BaseModel):
    """Every series the recipe's steps dropped for a data gap, at most
    `MAX_RECIPE_LEFT_OUT_SERIES`, and whether that is all of them."""

    model_config = ConfigDict(extra="forbid")

    series: list[RecipeDroppedSeries] = Field(max_length=MAX_RECIPE_LEFT_OUT_SERIES)
    complete: bool = Field(description="false when the steps dropped more series than listed")


def recipe_body_bytes(body: Mapping[str, Any]) -> int:
    """The bytes of `body` as compact UTF-8 JSON, the size `MAX_RECIPE_BYTES` bounds."""
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2] = Field(
        description=(
            "recipe schema version: 2 for a recipe in the canonical form the analysis route "
            "stores, which the store refuses for any other recipe "
            "(`recipe_store.form_faults`), and 1 for a recipe in the form its writer sent"
        )
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def _schema_version_is_an_integer(cls, value: object) -> object:
        # Booleans and floats would coerce to 1 under `Literal[1, 2]`.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("schema_version must be the integer 1 or 2")
        return value

    normal_form_hash: str = Field(
        pattern=_NORMAL_FORM_HASH_PATTERN,
        description=(
            "hash of the recipe's normal form, in which every derived input is replaced by "
            "its own recipe, every root by its dataset spec_id and rendering, and every "
            "literal a rolling overlay governs is dropped. Two frames replayed from one "
            "recipe on different data share it"
        ),
    )
    replay_key: ReplayKey = Field(
        description=(
            "hash of the normal form hash, the root dataset pairs, and the execution "
            "identity. It names the one frame replayed from them"
        ),
    )
    execution_identity: _BoundedText = Field(
        description="the engine, grammar, and reduction versions that ran the recipe"
    )
    tree: dict[str, JsonValue] = Field(
        description="the op-spec tree, opaque here; analysis-mcp owns its shape"
    )
    roots: list[JsonValue] = Field(
        description="how each root dataset was minted, opaque here; analysis-mcp owns its shape"
    )
    anchor: RecipeAnchor | None = Field(
        default=None, description="the rolling anchor, or null for a recipe with no rolling period"
    )
    left_out: RecipeLeftOut | None = Field(
        default=None,
        description=(
            "the series each step dropped for a data gap, as the run that stored the recipe "
            "computed them; null for a recipe stored without them"
        ),
    )
    # `recipe_store.FROZEN_MARK`.
    frozen: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "on a schema version 1 recipe its owner accepted as never computed again, the "
            "reason the migration left it at that version; the analysis route then refuses to "
            "compute it again with recipe_frozen. Left out on every other recipe"
        ),
    )

    def stored_body(self) -> dict[str, Any]:
        """The recipe as the store keeps it: its JSON, without `left_out` when it has none and
        without `frozen` when it has no mark, so a recipe a client publishes is stored as
        posted."""
        exclude = {
            name
            for name, empty in (
                ("left_out", self.left_out is None),
                ("frozen", self.frozen is None),
            )
            if empty
        }
        return self.model_dump(mode="json", exclude=exclude or None)

    @model_validator(mode="after")
    def _bound_size(self) -> Self:
        size = recipe_body_bytes(self.stored_body())
        if size > MAX_RECIPE_BYTES:
            raise ValueError(
                f"recipe is {size} bytes of compact JSON, exceeding "
                f"MAX_RECIPE_BYTES={MAX_RECIPE_BYTES}"
            )
        return self
