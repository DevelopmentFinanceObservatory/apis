"""How a dataset root of an analysis is read, and the mint `options` a root record states.

`RootRendering` is a root's rendering: `without_party_totals`, the enrichment `columns` and a
`groupby` sum. `mint_options` writes it as the mint `options` the analysis route records and
mints with, its columns sorted and listed once and `groupby.by` sorted. `canonical_options`
reads stored options back through both, so options the route writes come back unchanged, and
`stated_options` is the form a recipe's root options take in the canonical recipe
(`recipe_store.form_faults`).

`DatasetRoot` is a dataset version read in a rendering, and `record_rendering` the rendering a
stored recipe's root record states, `None` when the analysis runner does not read it. A
recipe's verdict (`replay_verdict`) and the canonical form both read a root through it.
`read_options` are the mint options of the file a root record's frame was computed from, which
an archived replay reads where `options`, the request a refresh mints from, have moved since.

The analysis runner (`analysis`, `analysis_roots`) and the recipe store both read these, so
they live apart from either.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from datasets_api.mint_models import (
    PARTY_TOTALS,
    GroupbyOptions,
    fold_party_totals,
    party_totals_field,
    refuse_unfolded_party_totals,
    without_party_totals_field,
)
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_platform.wire import is_none

UNREADABLE_BODY: tuple[type[Exception], ...] = (
    LookupError,
    TypeError,
    AttributeError,
    ValueError,
    AnalysisRefused,
)
"""What reading a stored or sent recipe body that is no recipe raises: a member missing or an
index out of range (`LookupError`), a member of another type (`TypeError`,
`AttributeError`), a value a model or the frame grammar refuses (`ValueError`, which
`pydantic.ValidationError` and `dfo_frame_grammar.FrameError` are), or a tree the engine
refuses (`AnalysisRefused`). Every reader of a recipe body that must answer for a malformed one
catches these, and no other, so a store or programming fault still surfaces."""

# The bare frame-layout Parquet data-mcp mints a frame with.
BASE_OPTIONS: Mapping[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}

# The mint options a root is read with: the bare frame-layout Parquet, and the rendering.
ROOT_MINT_OPTIONS = frozenset(
    {"format", "bundle", "layout", "columns", "without_party_totals", "groupby"}
)


READ_OPTIONS = "read_options"
"""The member of a recipe root record holding the mint `options` it stated when its frame was
read, written by `maintenance normalise-recipes` on each root whose `options` it rewrites and on
no other. With the `dataset` version, `frame`, `enrichment_stamp` and `artifact_digest` it names
the file the stored frame was computed from. No hash reads it."""


def read_options(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The mint options of the file the recipe root record `record` read: its `READ_OPTIONS`
    where the sweep rewrote its request, else its `options`, which then still state that file.
    `null` or left out reads as `{}`, as every reader of a root's options reads it."""
    options = record[READ_OPTIONS] if READ_OPTIONS in record else record.get("options")
    return {} if options is None else cast("Mapping[str, Any]", options)


class RootRendering(BaseModel):
    # `columns` left out takes the enrichment the dataset's roles need (`default_enrichment`).
    # A frame-layout file holds the frame's `reporting_organisation` column when the frame has
    # one, whatever `columns` names, so a step can count the reporting organisations it adds.
    """How a dataset root's frame is read: with which extra columns, and summed or not."""

    model_config = ConfigDict(extra="forbid")

    without_party_totals: bool = without_party_totals_field()
    # Input only: folded into `without_party_totals` and left out of every dump, so the root's
    # identity is the same for either spelling.
    party_totals: bool | None = party_totals_field()
    _fold_party_totals = model_validator(mode="before")(fold_party_totals)
    _refuse_unfolded_party_totals = field_validator(PARTY_TOTALS)(refuse_unfolded_party_totals)
    columns: tuple[Annotated[str, Field(min_length=1, max_length=200)], ...] | None = Field(
        default=None,
        max_length=32,
        description="the extra columns to read with the frame, at most 32. Left out, the frame "
        "gets the columns its dataset's roles need. An empty list reads the stored frame alone",
    )
    groupby: GroupbyOptions | None = Field(
        default=None,
        description="how to sum the frame before reading it, as a dataset request's "
        "`options.groupby` sums it. Left out, the frame is read unsummed",
    )

    @classmethod
    def of_options(cls, options: Mapping[str, Any]) -> RootRendering:
        """The rendering a root record's mint `options` state, `columns` as listed."""
        return cls(
            without_party_totals=options.get("without_party_totals") is True,
            columns=tuple(options.get("columns") or ()),
            groupby=options.get("groupby"),
        )


ARTIFACT_DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"


def artifact_digest_field() -> Any:
    """A root's `artifact_digest`: the frame-layout file its version links for the rendering
    it names, pinned. Left out of every dump when unset, so an unpinned root's form states
    only its pair and rendering."""
    return Field(
        default=None,
        pattern=ARTIFACT_DIGEST_PATTERN,
        exclude_if=is_none,
        description="the digest of the frame-layout file the root's version links for the "
        "rendering the root names, the file data-mcp names its frame by. While that link "
        "holds it, the root reads, whatever file the run reads its rows from; once the link "
        "names another file or none that is served, the root refuses `artifact_expired`. "
        "Left out, the root reads whatever its version links",
    )


class DatasetRoot(BaseModel):
    """A dataset version read in one rendering, as a ref member names it."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(
        pattern=r"^spec_[0-9a-f]{32}$", description="the spec the dataset was built from"
    )
    content_version: str = Field(
        pattern=r"^cv_[0-9a-f]{32}$",
        description="the version to read, `cv_` plus a digest of its content",
    )
    rendering: RootRendering = Field(
        default_factory=RootRendering,
        description="how to read the version's frame. Left out, the frame gets the columns its "
        "dataset's roles need and is read unsummed",
    )
    artifact_digest: str | None = artifact_digest_field()


def record_rendering(record: object) -> RootRendering | None:
    """The rendering the recipe root record `record` states, as the analysis runner reads it:
    the rendering of the route's request for its mint `options` (`canonical_options`), which
    must be a mapping, `null` or left out reading as `{}`, with `columns` and `groupby.by` lists
    of names (`options_malformed`). So a record data-mcp wrote with no options, or with the
    rendering members alone, reads the bare frame-layout Parquet, and the sweep writes it as
    that request; one stating another file, as `format: "csv"`, does not read. `None` for any
    record the runner does not read, such as one whose options state a pivot. It reads `record`
    alone and raises nothing a record can cause."""
    if not isinstance(record, Mapping):
        return None
    options = record.get("options")
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or options_malformed(cast("Mapping[str, Any]", options)):
        return None
    canonical = canonical_options(cast("Mapping[str, Any]", options))
    return None if canonical is None else RootRendering.of_options(canonical)


def mint_options(rendering: RootRendering) -> dict[str, Any]:
    """The mint `options` a root of `rendering` is read with. A rendering that leaves `columns`
    to the default asks for `enrichment: "default"` in their place, which
    `analysis_roots.record_options` resolves against the version read, as the mint resolves it.

    `columns` are sorted and each listed once, the order `frame_ref_for` names the frame by, so
    the frame pair, the frame-layout file, the record and the recipe's normal form all see one
    order, and two roots that list the same columns in another order are one root. `groupby.by`
    is sorted for the same reason."""
    options: dict[str, Any] = dict(BASE_OPTIONS)
    if rendering.columns is None:
        options["enrichment"] = "default"
    elif rendering.columns:
        options["columns"] = sorted(set(rendering.columns))
    if rendering.without_party_totals:
        options["without_party_totals"] = True
    if rendering.groupby is not None:
        groupby = rendering.groupby.model_dump(mode="json", exclude_none=True)
        options["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    return options


_ROUTE_BASE_OPTIONS = mint_options(RootRendering(columns=()))
"""The members every root request the analysis route writes holds: the frame-layout Parquet
file of `BASE_OPTIONS`."""


def canonical_options(options: Mapping[str, Any]) -> dict[str, Any] | None:
    """`options` as the analysis route writes a root's request (`mint_options` of
    `RootRendering.of_options`): each frame-layout member `options` leave out taken from
    `_ROUTE_BASE_OPTIONS`, `columns` sorted, listed once and dropped when empty, and
    `groupby.by` sorted. `None` when they state a member outside `ROOT_MINT_OPTIONS` or a file
    other than the route's, which the route's request cannot say, or a rendering
    `RootRendering` refuses. This is the one place a stated root's options are defaulted, so
    the runner reads a root (`record_rendering`) exactly where the canonical form states it."""
    if (stated := filled_options(options)) is None:
        return None
    try:
        return mint_options(RootRendering.of_options(stated))
    except UNREADABLE_BODY:
        return None


def filled_options(options: Mapping[str, Any]) -> dict[str, Any] | None:
    """`options` with each frame-layout member they leave out taken from `_ROUTE_BASE_OPTIONS`,
    every member they state as stated, in its order: the mint options of the file a root of
    these options read. `None` when they state a member outside `ROOT_MINT_OPTIONS` or a file
    other than the route's."""
    if not set(options) <= ROOT_MINT_OPTIONS:
        return None
    stated = {**_ROUTE_BASE_OPTIONS, **options}
    if any(stated[key] != value for key, value in _ROUTE_BASE_OPTIONS.items()):
        return None
    return stated


def sorted_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """`options` with `columns` sorted and listed once and `groupby.by` sorted, as
    `mint_options` writes them, every other member as given, for options the route's request
    cannot say."""
    rewritten = dict(options)
    if isinstance(columns := rewritten.get("columns"), list):
        rewritten["columns"] = sorted({str(column) for column in columns})
    if isinstance(groupby := rewritten.get("groupby"), Mapping) and isinstance(
        groupby.get("by"), list
    ):
        rewritten["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    return rewritten


def options_malformed(options: Mapping[str, Any]) -> bool:
    """Whether `options` state `columns`, or a `groupby` and its `by`, that are no list of
    column names, which no reader of a root's options reads and no form of them sorts."""
    if "columns" in options and not _names(options["columns"]):
        return True
    if "groupby" not in options:
        return False
    groupby = options["groupby"]
    return not isinstance(groupby, Mapping) or ("by" in groupby and not _names(groupby["by"]))


def _names(value: object) -> bool:
    """Whether `value` is a list of column names."""
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def stated_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The form a recipe root's `options` take in the canonical recipe: the route's request for
    them (`canonical_options`) where it can say them, else their columns and `groupby.by`
    sorted (`sorted_options`)."""
    canonical = canonical_options(options)
    return sorted_options(options) if canonical is None else canonical
