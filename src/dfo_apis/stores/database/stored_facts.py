"""The stored form of a version's facts: a `datasets.v2_version` row's `facts` column.

`stored_facts` makes the document, and every writer goes through it: the build of a base version
(`facts.version_facts`), the build of a derived one (`build.derived_facts`) and the import of a v1
pin (`pin_migration.pinned_facts`). Publication adds the one member that only its transaction
knows, `data_built_at`.

The document holds `facts_format`, the members that routes 8 and 10 serve, and one member, `build`,
that no route serves: what a build records for later builds and checks (`BuildFacts`).
`public_facts` is the document without it, and `build_facts` reads it. Both refuse a document in
another format.

A new private member is a field of `BuildFacts`. Its writer sets the field and its reader takes it
from `build_facts`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import RateCurrency, SeriesAmount

FACTS_FORMAT = 2
"""The `facts_format` of every stored document."""

BUILD_RULES = 1
"""The version of the rules by which a build makes rows. It is raised with a change of code that can
give a dataset other rows from the same reads. Each version states the one it was made under
(`BuildFacts.rules`): the latest version of a dataset with a lower one is built again
(`staleness.StaleReason.RULES`), and a rebuild of one by its id builds under today's. The rules of
the check for a double count, which change no rows, have a number of their own
(`memberships.SHARED_AMOUNTS_RULES`)."""

AMOUNT_COLUMNS = ("part_value", "whole_value")
"""The names by which a version of the rows of a share has the two amounts of each, in its
preview and in the files that a reader gets. They are no dimension of the rows."""

BUILD = "build"
"""The member of the document that holds `BuildFacts`."""

type ReportedYears = Mapping[str, Mapping[str, Sequence[Sequence[int]]]]
"""The years in which donors reported aid, as the first and last year of each run, by the base
version that has the amounts, then by the ids of the donors, an empty name for every donor. An
entry by the ids of codes has the years in which any donor has an amount under them. An entry by
`absent_years.RECEIVED` and the id of a recipient has the first and last year of aid to it, empty
where the tables do not list it."""


class StoredFactsError(ValueError):
    """Stored facts are not in the form `FACTS_FORMAT`."""


class _Member(BaseModel):
    """A part of `build`. An unknown member is ignored on read, so an instance that predates one
    reads the rows of an instance that writes it."""

    model_config = ConfigDict(frozen=True)

    @property
    def document(self) -> dict[str, object]:
        """The JSON form, without the members that are not stated."""
        return self.model_dump(mode="json", exclude_defaults=True)


class CheckFacts(_Member):
    """How the check that no value counts an amount twice ended (`amounts_check.AmountsCheck`).
    `rules` is the version of the rules it was made under. `tries` is how many builds left it open
    for a cause that a later one may not meet, 0 where the last one settled it. `tried_under` and
    `tried_at` are the rules and the time of the last try that failed."""

    rules: int
    tries: int = 0
    tried_under: int | None = None
    tried_at: datetime | None = None


type Kind = Literal["amount", "ratio", "position"]
"""What a calculation makes of the values of a variable: amounts, a share, a quotient or a relative
change, or a position in a ranking, 1 being first."""


class VariableFacts(_Member):
    """A variable of the rows of a calculation: the `step` of this version's definition that wrote
    it, `None` where a version under it did or its source has it, the `kind` of its values, `None`
    where the steps do not tell, and the `amount` they are, `None` for one computed from amounts of
    several kinds, or of a kind not known."""

    step: str | None = None
    kind: Kind | None = None
    amount: SeriesAmount | None = None


type Prices = Literal["current", "constant"]


class SeriesFacts(_Member):
    """A series of money: its `name` (`price_basis.native_prices`), and the `sources` it is from."""

    name: str
    sources: tuple[str, ...]


class DeclaredFacts(_Member):
    """The `variables` for whose series `amount` is declared."""

    variables: tuple[str, ...]
    amount: SeriesAmount


class RateFacts(_Member):
    """A native `unit` of no money, and the currency that the exchange rate in it converts `into`."""

    unit: str | None = None
    into: RateCurrency | None = None


class StatedFacts(_Member):
    """The prices that the `measurementQualifier` of a base version's variables states: `prices`
    for every variable but those of `variables`, which has each one's own."""

    prices: Prices | None = None
    variables: Mapping[str, Prices | None] = {}


class AmountsFacts(_Member):
    """What is known of the native units of money of the rows, as `price_basis.NativePrices` has it.
    Each list is sorted. A series is known by its dataset where no variable is."""

    prices: tuple[Prices | None, ...] = ()
    series: tuple[SeriesFacts | str, ...] = ()
    amounts: tuple[SeriesAmount | None, ...] = ()
    in_dollars: tuple[str | None, ...] = ()
    in_constant_dollars: tuple[str | None, ...] = ()
    places: tuple[str | None, ...] = ()
    unnamed: bool = False
    in_percent: bool = False
    unsaid: tuple[SeriesFacts | str, ...] = ()
    rates: tuple[RateFacts, ...] = ()
    by_variable: tuple[DeclaredFacts, ...] = ()
    unsure_at: tuple[str, ...] = ()
    not_amounts: tuple[str, ...] = ()
    stated: StatedFacts | None = None


class FindingFacts(_Member):
    """What a build or a check found that one warning of the version states (`Caution`). `kind` says
    what it is, by the warning's `code` where that tells. `cause` is the refusal that a new
    calculation with the same steps meets, and `places` are those a warning names in words alone."""

    kind: str
    cause: str | None = None
    places: tuple[str, ...] = ()


class BuildFacts(_Member):
    """What a build records and no route serves. A base version records its `rules`, `declared` and
    `amounts` alone.

    - `rules`: the `BUILD_RULES` the version was made under, 0 for an import of a v1 version.
    - `declared`: the digest of what the declared tables of prices, wrong figures and exclusions had
      for the series under the version (`series_prices.declared_digest`).
    - `check`: how the check of its amounts ended.
    - `amounts`: what is known of the native units of money of its rows. A reader names the units by
      it, and a calculation over the version starts from it (`frame_facts`).
    - `variables`: every variable of a calculation's rows, by id.
    - `names`: the label of each id that the rows and their units have and a calculation wrote, and
      of each other variable or code that the version calls otherwise than the graph, by id
      (`variable_names.written_labels`). Its files have them too, and another build of the same
      rows can word them otherwise.
    - `years_reported`: the years that a mean, a lowest value, a total over years or a growth
      counts as zero where a line has no row, empty where no step counts such a year.
    - `findings`: what each of the version's `warnings` states, in their order. It is empty where
      the code of each tells its kind, as of a base version (`cautions_of`).
    """

    rules: int = 0
    declared: str = ""
    check: CheckFacts | None = None
    amounts: AmountsFacts | None = None
    variables: Mapping[str, VariableFacts] = {}
    names: Mapping[str, str] = {}
    years_reported: ReportedYears = {}
    findings: tuple[FindingFacts, ...] = ()

    @property
    def written_by(self) -> dict[str, str]:
        """The step that wrote each variable, by the variable's id."""
        return {ref: each.step for ref, each in self.variables.items() if each.step is not None}

    @property
    def written_amounts(self) -> dict[str, SeriesAmount]:
        """What the values of each variable are amounts in, by the variable's id."""
        return {ref: each.amount for ref, each in self.variables.items() if each.amount is not None}


def stored_facts(
    *,
    rows_sha256: str,
    coverage: Mapping[str, object],
    series: Sequence[Mapping[str, object]],
    unit: Mapping[str, object] | None,
    files: Mapping[str, object],
    release: str | None = None,
    sentence: str | None = None,
    preview: Sequence[Mapping[str, object]] | None = None,
    citation: Sequence[Mapping[str, object]] | None = None,
    dimensions: Sequence[Mapping[str, object]] | None = None,
    warnings: Sequence[Mapping[str, object]] = (),
    resolved_periods: Mapping[str, object] | None = None,
    party_totals_left_out: Sequence[Mapping[str, object]] | None = None,
    has_amounts: bool = False,
    amounts_unit: Mapping[str, object] | None = None,
    build: BuildFacts,
) -> dict[str, object]:
    """The document a version stores. A member given as `None`, and `warnings` with none, is left
    out, but for `unit`, whose `None` says that the rows are in several units or name none.
    `amounts_unit` is stated, `None` included, where the version `has_amounts`
    (`AMOUNT_COLUMNS`)."""
    members: dict[str, object] = {
        "release": release,
        "sentence": sentence or None,
        "rows_sha256": rows_sha256,
        "coverage": coverage,
        "series": series,
        "series_total": len(series),
        "preview": preview,
        "citation": citation,
        "files": files,
        "dimensions": dimensions,
        "warnings": warnings or None,
        "resolved_periods": resolved_periods,
        "party_totals_left_out": party_totals_left_out,
    }
    return {
        "facts_format": FACTS_FORMAT,
        **{name: value for name, value in members.items() if value is not None},
        "unit": unit,
        **({"amounts_unit": amounts_unit} if has_amounts else {}),
        BUILD: build.document,
    }


_OF_THE_STATEMENT = ("rules", "check", "findings")
"""The members of `BuildFacts` that a `Statement` has."""


@dataclass(frozen=True, slots=True)
class Caution:
    """A caution of a version: the `warning` that a route serves, and the `finding` it words. A
    rule reads the finding, and the `code`, `params` and `inputs` of the warning."""

    warning: Mapping[str, Any]
    finding: FindingFacts

    @classmethod
    def of(cls, warning: Mapping[str, Any]) -> Caution:
        """The caution of a `warning` whose code tells its kind."""
        return cls(warning, FindingFacts(kind=warning["code"]))


def cautions_of(facts: Mapping[str, object]) -> list[Caution]:
    """The cautions of the version with the stored `facts`."""
    warnings = cast("Sequence[Mapping[str, Any]]", facts.get("warnings") or ())
    findings = build_facts(facts).findings
    if not findings:
        return [Caution.of(warning) for warning in warnings]
    return [Caution(*each) for each in zip(warnings, findings, strict=True)]


def findings_of(cautions: Sequence[Caution]) -> tuple[FindingFacts, ...]:
    """The `BuildFacts.findings` of a version whose `warnings` are those of `cautions`."""
    told = all(each == Caution.of(each.warning) for each in cautions)
    return () if told else tuple(each.finding for each in cautions)


@dataclass(frozen=True, slots=True)
class Statement:
    """What a version states of its figures that another build of the same rows can state
    otherwise: its `cautions`, the period that its `resolved_periods` show, the `rules` of that
    build, and how the check of its amounts ended. Every other member is bound to the rows or to
    the files, which print it."""

    cautions: Sequence[Caution] = ()
    resolved_periods: Mapping[str, object] | None = None
    rules: int = 0
    check: CheckFacts | None = None

    @classmethod
    def of(cls, facts: Mapping[str, object]) -> Statement:
        """The statement of the stored `facts`."""
        build = build_facts(facts)
        return cls(
            cautions=cautions_of(facts),
            resolved_periods=cast("Mapping[str, object] | None", facts.get("resolved_periods")),
            rules=build.rules,
            check=build.check,
        )

    def over(self, facts: Mapping[str, object]) -> dict[str, object]:
        """The stored `facts` with this statement in place of theirs. A member that this instance
        does not know stays."""
        of_build = BuildFacts(
            rules=self.rules, check=self.check, findings=findings_of(self.cautions)
        )
        build = cast("Mapping[str, object]", _in_format(facts).get(BUILD, {}))
        warnings = [each.warning for each in self.cautions]
        stated = {"warnings": warnings or None, "resolved_periods": self.resolved_periods}
        return {
            **{name: value for name, value in facts.items() if name not in stated},
            **{name: value for name, value in stated.items() if value is not None},
            BUILD: {
                **{name: value for name, value in build.items() if name not in _OF_THE_STATEMENT},
                **of_build.document,
            },
        }


def bound_facts(facts: Mapping[str, object]) -> BuildFacts:
    """What the build with the stored `facts` recorded of its rows and files, which name their units
    by it: all but the members of its `Statement` and the `names`, which the files of a version have
    as its first build worded them."""
    blank = BuildFacts()
    return build_facts(facts).model_copy(
        update={name: getattr(blank, name) for name in (*_OF_THE_STATEMENT, "names")}
    )


def _in_format(facts: Mapping[str, object]) -> Mapping[str, object]:
    if (found := facts.get("facts_format")) != FACTS_FORMAT:
        raise StoredFactsError(f"the stored facts have facts_format {found}, not {FACTS_FORMAT}")
    return facts


def public_facts(facts: Mapping[str, object]) -> dict[str, object]:
    """The members of the stored `facts` that a route may serve.

    Raises:
        StoredFactsError: `facts` are not in the form `FACTS_FORMAT`.
    """
    return {name: value for name, value in _in_format(facts).items() if name != BUILD}


def build_facts(facts: Mapping[str, object]) -> BuildFacts:
    """What the build of the version with the stored `facts` recorded for later ones.

    Raises:
        StoredFactsError: `facts` are not in the form `FACTS_FORMAT`.
    """
    return BuildFacts.model_validate(_in_format(facts).get(BUILD, {}))


__all__ = [
    "AMOUNT_COLUMNS",
    "BUILD",
    "BUILD_RULES",
    "FACTS_FORMAT",
    "AmountsFacts",
    "BuildFacts",
    "Caution",
    "CheckFacts",
    "DeclaredFacts",
    "FindingFacts",
    "Kind",
    "Prices",
    "RateFacts",
    "ReportedYears",
    "SeriesFacts",
    "StatedFacts",
    "Statement",
    "StoredFactsError",
    "VariableFacts",
    "bound_facts",
    "build_facts",
    "cautions_of",
    "findings_of",
    "public_facts",
    "stored_facts",
]
