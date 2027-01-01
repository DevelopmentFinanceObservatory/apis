"""How a dataset root of an analysis is read, and the mint `options` a root record states.

Options the v1 API wrote must come back unchanged, since they are part of a stored root's identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.models.options import (
    PARTY_TOTALS,
    GroupbyOptions,
    fold_party_totals,
    party_totals_field,
    refuse_unfolded_party_totals,
    without_party_totals_field,
)
from dfo_data_tools.platform.wire.response_model import is_none

UNREADABLE_BODY: tuple[type[Exception], ...] = (
    LookupError,
    TypeError,
    AttributeError,
    ValueError,
    AnalysisRefused,
)
"""What reading a stored or sent body that is no recipe raises. Every reader that must answer for a
malformed body catches these and no other, so a store or programming fault still surfaces.
"""

# The bare frame-layout Parquet data-mcp mints a frame with.
BASE_OPTIONS: Mapping[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}

# The mint options a root is read with: the bare frame-layout Parquet, and the rendering.
ROOT_MINT_OPTIONS = frozenset(
    {"format", "bundle", "layout", "columns", "without_party_totals", "groupby"}
)


READ_OPTIONS = "read_options"
"""The member of a recipe root record holding the mint `options` of the file its frame was read
from, where `maintenance normalise-recipes` has since rewritten `options`. No hash reads it.
"""


def read_options(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """`READ_OPTIONS` where the record has it, else `options`; `null` or absent reads as `{}`."""
    options = record[READ_OPTIONS] if READ_OPTIONS in record else record.get("options")
    return {} if options is None else cast("Mapping[str, Any]", options)


class RootRendering(BaseModel):
    """How a dataset root's frame is read. `columns` left out takes the enrichment its
    dataset's roles need (`default_enrichment`); `[]` reads the stored frame
    alone. A frame-layout file holds the frame's `reporting_organisation` column when the
    frame has one, whatever `columns` names, so a step can count the reporting organisations
    it adds. `groupby` reads the frame summed as a mint with that `options.groupby` sums it."""

    model_config = ConfigDict(extra="forbid")

    without_party_totals: bool = without_party_totals_field()
    # Input only and left out of every dump, so a root's identity is the same for either spelling.
    party_totals: bool | None = party_totals_field()
    _fold_party_totals = model_validator(mode="before")(fold_party_totals)
    _refuse_unfolded_party_totals = field_validator(PARTY_TOTALS)(refuse_unfolded_party_totals)
    columns: tuple[Annotated[str, Field(min_length=1, max_length=200)], ...] | None = Field(
        default=None, max_length=32
    )
    groupby: GroupbyOptions | None = None

    @classmethod
    def of_options(cls, options: Mapping[str, Any]) -> RootRendering:
        return cls(
            without_party_totals=options.get("without_party_totals") is True,
            columns=tuple(options.get("columns") or ()),
            groupby=options.get("groupby"),
        )


ARTIFACT_DIGEST_PATTERN = r"^sha256:[0-9a-f]{64}$"


def artifact_digest_field() -> Any:
    """Left out of every dump when unset, so an unpinned root's form states only its pair and
    rendering.
    """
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
    """A dataset version, as a ref member names it. `artifact_digest` pins the file its
    version links for its rendering (`artifact_digest_field`)."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^spec_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^cv_[0-9a-f]{32}$")
    rendering: RootRendering = Field(default_factory=RootRendering)
    artifact_digest: str | None = artifact_digest_field()


def record_rendering(record: object) -> RootRendering | None:
    """The rendering the analysis runner reads for a recipe root record, or `None` for one it does
    not read. It reads `record` alone and raises nothing a record can cause.
    """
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
    """The mint `options` a root of `rendering` is read with.

    `columns`, each listed once, and `groupby.by` are sorted so that roots listing them in another
    order are one root, with one frame name, record and normal form.
    """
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


def canonical_options(options: Mapping[str, Any]) -> dict[str, Any] | None:
    """`options` as the v1 API wrote a root's request, or `None` when that request cannot say them.

    This is the one place a stated root's options are defaulted, so the runner reads a root exactly
    where the canonical form states it.
    """
    if (stated := filled_options(options)) is None:
        return None
    try:
        return mint_options(RootRendering.of_options(stated))
    except UNREADABLE_BODY:
        return None


def filled_options(options: Mapping[str, Any]) -> dict[str, Any] | None:
    """`options` with absent frame-layout members defaulted and stated ones untouched, or `None`
    when they name a file other than the v1 API's.
    """
    if not set(options) <= ROOT_MINT_OPTIONS:
        return None
    stated = {**_ROUTE_BASE_OPTIONS, **options}
    if any(stated[key] != value for key, value in _ROUTE_BASE_OPTIONS.items()):
        return None
    return stated


def sorted_options(options: Mapping[str, Any]) -> dict[str, Any]:
    rewritten = dict(options)
    if isinstance(columns := rewritten.get("columns"), list):
        rewritten["columns"] = sorted({str(column) for column in columns})
    if isinstance(groupby := rewritten.get("groupby"), Mapping) and isinstance(
        groupby.get("by"), list
    ):
        rewritten["groupby"] = {**groupby, "by": sorted(groupby["by"])}
    return rewritten


def options_malformed(options: Mapping[str, Any]) -> bool:
    if "columns" in options and not _names(options["columns"]):
        return True
    if "groupby" not in options:
        return False
    groupby = options["groupby"]
    return not isinstance(groupby, Mapping) or ("by" in groupby and not _names(groupby["by"]))


def _names(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def stated_options(options: Mapping[str, Any]) -> dict[str, Any]:
    canonical = canonical_options(options)
    return sorted_options(options) if canonical is None else canonical
