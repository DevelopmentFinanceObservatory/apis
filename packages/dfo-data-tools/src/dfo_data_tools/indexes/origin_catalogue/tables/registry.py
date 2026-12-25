"""The registry of admitted upstream sources, shipped as package data.

`data/registry.toml` has one `[[base]]` entry per base Data Commons
`Source` node and one `[[un_system]]` entry per UN agency. On the UN deployment every agency sits
under the single source `undata/s/UN`, so a UN entry names the agency
provenance, which serves as its source, and the id segment its variables
include (`undata/<segment>/...`, `undata/topic/<segment>/...`). DFO does not need
entries: every provenance with rows in our Spanner is admitted.

A base entry may exclude named provenances, each with a reason. An entry
whose `exclusions` key is absent has not been reviewed for overlap with DFO,
and an empty list states that it has. No excluded provenance is admitted. A
provenance `superseded_by_dfo` is an upstream copy of something DFO imports.
A provenance `superseded_by_un_system` names its `successor`, the registered
UN agency from which to read replacement variables, and how to map the old
variable ids: after `variable_prefix` a variable id has its indicator
code, then after `code_delimiter` its constraint pairs, separated by
`pair_delimiter`, each a dimension and a value separated by
`value_delimiter`. The successor agency's variable ids follow the same form
after the agency's prefix.

A base entry may also exclude single series of a provenance it keeps, in
`series_exclusions`: each names the provenance, the variables and what is wrong
with their figures. The exclusion is of the pair, so every other variable of the
provenance is admitted, and so is the same variable under another admitted
provenance. Serving reads the pairs from the registry in its own image
(`Registry.excluded_series`), so they hold with a catalogue build older than the
registry.

A UN entry may exclude indicator, each `superseded_by_dfo` and naming the DFO
provenance that has the data the indicator derives from. It may also declare facts of
its indicator that the UN graph does not state. `side` names the end of a one-way flow
the indicator's place sits on: `provider` for finance a country provides, `recipient` for
finance it receives. `measurement_qualifier` names the price basis of an indicator whose
values are at constant prices, as a `measurementQualifier` value. An absent fact is
undeclared, and an excluded indicator declares none.

A national source identifies its country. An
entry may name a `scan_type`, the place type where its indicator sit, inside its
country when it names one (the first subnational level, or deeper where the
data is), anywhere otherwise (Eurostat's NUTS 2 regions). The catalogue job
scans those places as well as every country, Earth and the regional
aggregates.

An `[[alias]]` entry gives a source's other names, the abbreviations and
short forms users write that the catalogue's names do not already yield. Its
`refs` are one or more references, each a provenance, a catalogue Dataset or a
Source, none written twice. Several refs make a collection that stands for all
of them (`DAC` for the OECD's DAC tables and its Creditor Reporting System). No
name is blank or written by two entries, ignoring case and extra whitespace. An
alias name takes the place of any key the catalogue's names derive from the
same words.

The runtime image ships only the wheel, so the file loads through
`importlib.resources`.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import tomllib
from collections import Counter
from collections.abc import Mapping
from functools import cache
from importlib.resources.abc import Traversable
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.schema import ScanLevel

_PACKAGE = __package__
_DATA_DIR = "data"
_REGISTRY_FILENAME = "registry.toml"

_UN_RESERVED_SEGMENTS: Final[frozenset[str]] = frozenset(
    {"p", "g", "s", "topic", "sdgf", "theme", "abas"}
)
"""Path segments the UN deployment uses for provenances, groups, sources and
topics, and for the topic families that group indicators across agencies
(`undata/topic/sdgf/...`). No agency segment may shadow one."""

type ExclusionReason = Literal["superseded_by_dfo", "superseded_by_un_system"]
type SeriesFault = Literal["archive_copies_summed", "wrong_at_source"]
type SeriesSide = Literal["provider", "recipient"]
type SeriesMeasurementQualifier = Literal["Nominal", "PurchasingPowerParity", "RealValue"]

_BaseProvenance = Annotated[str, Field(pattern=r"^dc/base/[A-Za-z0-9_.-]+$")]
_SourceDcid = Annotated[str, Field(pattern=r"^dc/s/[A-Za-z0-9_.-]+$")]
_CountryDcid = Annotated[str, Field(pattern=r"^country/[A-Z]{3}$")]
_PlaceType = Annotated[str, Field(pattern=r"^[A-Z][A-Za-z0-9]*$")]
_UnProvenance = Annotated[str, Field(pattern=r"^undata/p/[A-Z][A-Z0-9_]*$")]
_UnSegment = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*$")]
_UnSeries = Annotated[
    str,
    Field(pattern=rf"^{UN_ID_PREFIX}[a-z][a-z0-9]*/[A-Za-z0-9_.-]+$"),
]
_DfoProvenance = Annotated[str, Field(pattern=r"^provenance/[A-Za-z0-9_.-]+$")]
_Dcid = Annotated[str, Field(pattern=r"^\S+$")]
_VariablePrefix = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/$")]
_Delimiter = Annotated[str, Field(pattern=r"^[^A-Za-z0-9/\s]+$")]

type ConstraintKey = tuple[str, frozenset[tuple[str, str]]]
"""A variable id read as its series code and its constraint pairs, order ignored."""
_Label = Annotated[str, Field(min_length=1)]
_Sentence = Annotated[str, Field(pattern=r"^\S+ .*\S\.$")]
_Ref = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*(/[A-Za-z0-9_.-]+)+$")]
_AliasName = Annotated[str, Field(pattern=r"\S")]


class RegistryError(ValueError):
    """The registry file is not valid TOML or fails validation."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _BaseExclusion(_Model):
    provenance: _Dcid

    @model_validator(mode="after")
    def _is_base_provenance(self) -> Self:
        if self.provenance.startswith(UN_ID_PREFIX):
            raise ValueError(f"exclusion {self.provenance!r} is a UN provenance, not a base one")
        return self


class DfoSupersededProvenance(_BaseExclusion):
    """A base provenance that is an upstream copy of something DFO imports.
    None of it is admitted."""

    reason: Literal["superseded_by_dfo"]


class UnSupersededProvenance(_BaseExclusion):
    """A base provenance a UN agency's series replace. None of it is
    admitted. `successor` is the agency's provenance. A variable of the
    provenance has an id `<variable_prefix><code>`, or
    `<variable_prefix><code><code_delimiter><pairs>`, where `<pairs>` joins
    `<dimension><value_delimiter><value>` pairs with `pair_delimiter`. The
    successor agency's variable ids take the same form after its own
    prefix."""

    reason: Literal["superseded_by_un_system"]
    successor: _UnProvenance
    variable_prefix: _VariablePrefix
    code_delimiter: _Delimiter
    pair_delimiter: _Delimiter
    value_delimiter: _Delimiter

    @model_validator(mode="after")
    def _delimiters_are_distinct(self) -> Self:
        delimiters = (self.code_delimiter, self.pair_delimiter, self.value_delimiter)
        if any(
            a in b for i, a in enumerate(delimiters) for j, b in enumerate(delimiters) if i != j
        ):
            raise ValueError(
                f"exclusion {self.provenance!r} declares delimiters {delimiters!r}; none may "
                "equal or hold another, or one id would read two ways"
            )
        return self

    def variable_suffix(self, variable: str) -> str | None:
        """What follows `variable_prefix` in `variable`, or `None` for a
        variable that does not start with it or has nothing after it."""
        if not variable.startswith(self.variable_prefix):
            return None
        return variable[len(self.variable_prefix) :] or None

    def constraint_key(self, suffix: str) -> ConstraintKey:
        """A variable id after its prefix, read as its indicator code and the
        set of its constraint pairs. A pair with no `value_delimiter` is
        kept whole as its dimension, with an empty value."""
        code, _, rest = suffix.partition(self.code_delimiter)
        pairs = frozenset(
            (dimension, value)
            for pair in (rest.split(self.pair_delimiter) if rest else ())
            for dimension, _, value in (pair.partition(self.value_delimiter),)
        )
        return code, pairs


type Exclusion = Annotated[
    DfoSupersededProvenance | UnSupersededProvenance, Field(discriminator="reason")
]
"""A provenance a base source holds that the API does not admit, because
another origin supersedes it."""


class BaseSeriesExclusion(_Model):
    """Variables whose figures under one admitted base provenance are wrong. The API admits
    none of their facets under it. `reason` says what is wrong: `archive_copies_summed`, the
    publisher's file adds up one copy of each figure per archived release, or
    `wrong_at_source`, any other fault, which `cause` then states in a sentence. The sentence
    is for the registry's readers, and no response has it."""

    provenance: _BaseProvenance
    reason: SeriesFault
    cause: _Sentence | None = None
    series: tuple[_Dcid, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _states_the_cause_of_a_general_fault(self) -> Self:
        if (self.reason == "wrong_at_source") != (self.cause is not None):
            raise ValueError(
                f"{self.provenance!r} excludes series as {self.reason!r}: 'wrong_at_source' "
                "needs a `cause`, and no other reason takes one"
            )
        return self

    @model_validator(mode="after")
    def _names_no_un_series(self) -> Self:
        un = sorted(variable for variable in self.series if variable.startswith(UN_ID_PREFIX))
        if un:
            raise ValueError(f"{self.provenance!r} is a base provenance and excludes UN {un!r}")
        return self


class SeriesExclusion(_Model):
    """A UN series the API does not admit because it derives from data DFO
    imports. `dfo_provenance` is the DFO provenance that holds that data."""

    series: _UnSeries
    reason: Literal["superseded_by_dfo"]
    dfo_provenance: _DfoProvenance


class SeriesDeclaration(_Model):
    """Facts of one UN series the UN graph does not state. `side` is the end of a one-way
    flow its place sits on, and `measurement_qualifier` the price basis of its values.
    A declaration states at least one."""

    series: _UnSeries
    side: SeriesSide | None = None
    measurement_qualifier: SeriesMeasurementQualifier | None = None

    @model_validator(mode="after")
    def _declares_a_fact(self) -> Self:
        if self.side is None and self.measurement_qualifier is None:
            raise ValueError(f"declaration of {self.series!r} states no fact")
        return self


class BaseSource(_Model):
    """A base Data Commons `Source` node whose provenances are admitted."""

    source: _SourceDcid
    label: _Label
    exclusions: tuple[Exclusion, ...] | None = None
    series_exclusions: tuple[BaseSeriesExclusion, ...] = ()
    country: _CountryDcid | None = None
    scan_type: _PlaceType | None = None

    @property
    def scan_level(self) -> ScanLevel | None:
        """The level the catalogue job scans for this source beyond the
        global levels, or `None` when it scans only those."""
        if self.scan_type is None:
            return None
        return ScanLevel(place_type=self.scan_type, within=self.country)

    @model_validator(mode="after")
    def _excludes_no_series_of_an_excluded_provenance(self) -> Self:
        whole = {exclusion.provenance for exclusion in self.exclusions or ()}
        both = sorted({e.provenance for e in self.series_exclusions} & whole)
        if both:
            raise ValueError(f"{self.source!r} excludes both {both!r} and series of them")
        return self


class UnAgency(_Model):
    """A UN agency on the UN System Data Commons: its provenance and id segment."""

    provenance: _UnProvenance
    segment: _UnSegment
    label: _Label
    exclusions: tuple[SeriesExclusion, ...] = ()
    declarations: tuple[SeriesDeclaration, ...] = ()

    @property
    def id_prefix(self) -> str:
        """The prefix of the agency's variable and indicator ids: `undata/<segment>/`."""
        return f"{UN_ID_PREFIX}{self.segment}/"

    @model_validator(mode="after")
    def _segment_is_an_agency_segment(self) -> Self:
        if self.segment in _UN_RESERVED_SEGMENTS:
            raise ValueError(
                f"{self.provenance!r} names segment {self.segment!r}, which the UN deployment "
                "reserves for another id family"
            )
        return self

    @model_validator(mode="after")
    def _names_its_own_series(self) -> Self:
        own = self.id_prefix
        for verb, entries in (("excludes", self.exclusions), ("declares", self.declarations)):
            foreign = sorted(entry.series for entry in entries if not entry.series.startswith(own))
            if foreign:
                raise ValueError(
                    f"{self.provenance!r} {verb} {foreign!r}, outside its own series ({own}...)"
                )
        return self

    @model_validator(mode="after")
    def _declares_no_excluded_series(self) -> Self:
        excluded = {exclusion.series for exclusion in self.exclusions}
        declared = sorted(d.series for d in self.declarations if d.series in excluded)
        if declared:
            raise ValueError(f"{self.provenance!r} declares excluded series {declared!r}")
        return self


class Alias(_Model):
    """Other names for the sources `refs` name, each a provenance, a Dataset or a
    Source. One ref names that source; several name a collection that stands for the
    union of them, and its label is the first name."""

    refs: tuple[_Ref, ...] = Field(min_length=1)
    names: tuple[_AliasName, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _refs_are_distinct(self) -> Self:
        _refuse_duplicates("alias ref", list(self.refs))
        return self


class Registry(_Model):
    """Every admitted upstream source and the other names of any source. Duplicate
    sources, provenances, segments, exclusions, excluded pairs of a base provenance and a
    variable, series declarations, refs within an alias and alias names (ignoring case and
    extra whitespace) are refused, and a UN supersession names a registered agency. One source
    alone excludes series of a provenance."""

    base: tuple[BaseSource, ...]
    un_system: tuple[UnAgency, ...]
    alias: tuple[Alias, ...] = ()

    @model_validator(mode="after")
    def _no_duplicates(self) -> Self:
        _refuse_duplicates("base source", [entry.source for entry in self.base])
        _refuse_duplicates("UN provenance", [agency.provenance for agency in self.un_system])
        _refuse_duplicates("UN segment", [agency.segment for agency in self.un_system])
        _refuse_duplicates(
            "excluded provenance",
            [exclusion.provenance for entry in self.base for exclusion in entry.exclusions or ()],
        )
        _refuse_duplicates(
            "superseded variable prefix",
            [
                exclusion.variable_prefix
                for entry in self.base
                for exclusion in entry.exclusions or ()
                if isinstance(exclusion, UnSupersededProvenance)
            ],
        )
        _refuse_duplicates(
            "excluded series",
            [exclusion.series for agency in self.un_system for exclusion in agency.exclusions],
        )
        _refuse_duplicates(
            "excluded base series",
            [
                f"{exclusion.provenance} {variable}"
                for entry in self.base
                for exclusion in entry.series_exclusions
                for variable in exclusion.series
            ],
        )
        _refuse_duplicates(
            "source of a provenance with excluded series",
            [
                provenance
                for entry in self.base
                for provenance in {e.provenance for e in entry.series_exclusions}
            ],
        )
        _refuse_duplicates(
            "declared series",
            [d.series for agency in self.un_system for d in agency.declarations],
        )
        _refuse_duplicates(
            "alias name",
            [" ".join(name.casefold().split()) for entry in self.alias for name in entry.names],
        )
        return self

    @model_validator(mode="after")
    def _successors_are_registered(self) -> Self:
        registered = {agency.provenance for agency in self.un_system}
        for entry in self.base:
            for exclusion in entry.exclusions or ():
                if (
                    isinstance(exclusion, UnSupersededProvenance)
                    and exclusion.successor not in registered
                ):
                    raise ValueError(
                        f"exclusion {exclusion.provenance!r} names successor "
                        f"{exclusion.successor!r}, which is not a registered UN provenance"
                    )
        return self

    def un_supersessions(self) -> tuple[tuple[UnSupersededProvenance, UnAgency], ...]:
        """Each base provenance a UN agency supersedes, with that agency."""
        agencies = {agency.provenance: agency for agency in self.un_system}
        return tuple(
            (exclusion, agencies[exclusion.successor])
            for entry in self.base
            for exclusion in entry.exclusions or ()
            if isinstance(exclusion, UnSupersededProvenance)
        )

    def excluded_series(self) -> dict[str, frozenset[str]]:
        """Each variable a base entry excludes under a provenance it keeps, mapped to those
        provenances."""
        found: dict[str, frozenset[str]] = {}
        for entry in self.base:
            for exclusion in entry.series_exclusions:
                for variable in exclusion.series:
                    found[variable] = found.get(variable, frozenset()) | {exclusion.provenance}
        return found

    def series_declarations(self) -> dict[str, SeriesDeclaration]:
        """Each declared UN indicator's declaration, keyed by indicator."""
        return {d.series: d for agency in self.un_system for d in agency.declarations}

    def scan_levels(self) -> dict[str, tuple[ScanLevel, ...]]:
        """Each base source's scan level, keyed by source, for sources that
        name one. A catalogue build records these as its `scan_levels`."""
        return {
            entry.source: (level,) for entry in self.base if (level := entry.scan_level) is not None
        }


def _refuse_duplicates(kind: str, values: list[str]) -> None:
    duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate {kind}(s): {duplicates!r}")


def packaged_registry() -> Traversable:
    """The packaged `data/registry.toml`, readable from an installed wheel."""
    return importlib.resources.files(_PACKAGE) / _DATA_DIR / _REGISTRY_FILENAME


def parse_registry(raw: bytes) -> Registry:
    """Parses and validates registry TOML. Raises `RegistryError`."""
    try:
        payload = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise RegistryError(f"registry is not valid UTF-8 TOML: {exc}") from exc
    try:
        return Registry.model_validate(payload)
    except ValidationError as exc:
        raise RegistryError(f"registry failed validation: {exc}") from exc


def registry_hash(raw: bytes) -> str:
    """SHA-256 of the registry file's bytes, part of a catalogue build's identity."""
    return hashlib.sha256(raw).hexdigest()


def load_registry() -> Registry:
    """Parses the packaged registry. Raises `RegistryError`."""
    return parse_registry(packaged_registry().read_bytes())


@cache
def base_series_exclusions() -> Mapping[str, frozenset[str]]:
    """Each variable the packaged registry excludes, with the provenances it is excluded under
    (`Registry.excluded_series`)."""
    return load_registry().excluded_series()


__all__ = [
    "Alias",
    "BaseSeriesExclusion",
    "BaseSource",
    "ConstraintKey",
    "DfoSupersededProvenance",
    "Exclusion",
    "ExclusionReason",
    "Registry",
    "RegistryError",
    "SeriesDeclaration",
    "SeriesExclusion",
    "SeriesFault",
    "SeriesMeasurementQualifier",
    "SeriesSide",
    "UnAgency",
    "UnSupersededProvenance",
    "base_series_exclusions",
    "load_registry",
    "packaged_registry",
    "parse_registry",
    "registry_hash",
]
