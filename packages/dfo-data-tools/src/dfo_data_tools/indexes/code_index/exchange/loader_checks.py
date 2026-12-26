from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import re
from collections.abc import Mapping, Sequence
from typing import cast, get_args

from dfo_data_tools.indexes.code_index.model.declarations import (
    PARTY_KIND_OVERRIDES,
    CodeSystemConfig,
)
from dfo_data_tools.indexes.code_index.model.types import (
    PARTY_CLASSES,
    PARTY_KINDS,
    AbsentObservation,
    BroadReading,
    CodeSystemDeclaration,
    CompositeDeclaration,
    CompositeRead,
    DatasetDeclaration,
    DeclaredDefault,
    HouseDefaultCase,
    ImpliedValue,
    IndexFormatError,
    IndexStamp,
    MeasureClassDeclaration,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyRow,
    Quantity,
    ShapeSlotDefault,
    StatTypeWordDeclaration,
    StatVarRow,
    WholeMarker,
    YearPeriod,
    composite_read,
    covered_class,
    declared_composite_reads,
    invalid_when_named_entry,
    misplaced_when_open,
)
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, FlowAccount

ABSENT_OBSERVATION_VALUES: frozenset[AbsentObservation] = frozenset({"zero", "unknown"})


FLOW_ACCOUNTS: frozenset[FlowAccount] = frozenset(get_args(FlowAccount.__value__))


HOUSE_DEFAULT_CASES: frozenset[HouseDefaultCase] = frozenset(get_args(HouseDefaultCase))


_LEGACY_PARTY_KEYS = frozenset({"datasets", "axes"})


class ServedCompositeUndeclared(IndexFormatError):
    """A composite the index serves that party reads take otherwise: `served` is the
    `CompositeRead` of the served declaration's components (`composite_read`), and `read` the
    one `dfo_data_tools.indexes.code_index.model.composites.DECLARED_COMPOSITES` gives its provenance, or `None` where it
    declares none. A party cell on its rows would read other tables, or a whole marker under
    another destination binding, than the rows it is served from."""

    def __init__(
        self, *, provenance: str, served: CompositeRead, read: CompositeRead | None
    ) -> None:
        super().__init__(
            f"composite {provenance!r} is served as {served!r}, but party reads take it as "
            f"{'itself' if read is None else repr(read)}"
        )
        self.provenance = provenance
        self.served = served
        self.read = read


class ContentHashMismatch(IndexFormatError):
    """A code index document whose data blocks hash to something other than the
    `content_hash` its stamp states, because the body was edited or cut short after export."""

    def __init__(self, *, stated: object, computed: str, source: object) -> None:
        super().__init__(
            f"code index {source!r} states content_hash {stated!r} but its blocks hash to "
            f"{computed!r}"
        )
        self.stated = stated
        self.computed = computed


def content_hash(blocks: Mapping[str, object]) -> str:
    """SHA-256 of canonical JSON for a code index document's data blocks, every key but
    `stamp`. The export writes it to the stamp and `check_content_hash` recomputes it."""
    encoded = json.dumps(blocks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_content_hash(document: Mapping[str, object], *, source: object = "<document>") -> None:
    """Raises `ContentHashMismatch` unless `document`'s data blocks hash (`content_hash`) to
    the `content_hash` its stamp states. A document with no stamp, or a stamp with no
    `content_hash`, states none to match and refuses alike."""
    stamp = document.get("stamp")
    stated = stamp.get("content_hash") if isinstance(stamp, Mapping) else None
    computed = content_hash({key: value for key, value in document.items() if key != "stamp"})
    if stated != computed:
        raise ContentHashMismatch(stated=stated, computed=computed, source=source)


def with_code_system_rules(
    declarations: Sequence[CodeSystemDeclaration], code_systems: Sequence[CodeSystemConfig]
) -> list[CodeSystemDeclaration]:
    """`declarations`, each with the `table_local` flag, `nested_within` pairs and `not_stated`
    codes its system's entry of `code_systems` declares. A system `code_systems` does not list
    has none of them."""
    rules = {config.code_system: config for config in code_systems}
    return [
        dataclasses.replace(
            declaration,
            table_local=config.table_local,
            nested_within=config.nested_within,
            not_stated=config.not_stated,
        )
        if (config := rules.get(declaration.code_system)) is not None
        else declaration
        for declaration in declarations
    ]


def check_quantities(
    quantities: Sequence[Quantity], datasets: Sequence[DatasetDeclaration]
) -> tuple[Quantity, ...]:
    """`quantities`, each with only the datasets `datasets` declares, less any left with
    fewer than two.

    Raises `IndexFormatError` for a quantity naming one dataset twice, and for two quantities
    sharing an id or a dataset. A release that drops a dataset loads, with the dataset, its
    caveats and its scope left out of its quantity."""
    declared = {dataset.id for dataset in datasets}
    ids: set[str] = set()
    grouped: set[str] = set()
    served: list[Quantity] = []
    for quantity in quantities:
        members = quantity.datasets
        if len(set(members)) != len(members):
            raise IndexFormatError(f"quantity {quantity.id!r} declares datasets {list(members)!r}")
        if quantity.id in ids:
            raise IndexFormatError(f"quantity {quantity.id!r} is declared twice")
        if shared := grouped & set(members):
            raise IndexFormatError(
                f"quantity {quantity.id!r} repeats datasets {sorted(shared)!r} of another"
            )
        ids.add(quantity.id)
        grouped.update(members)
        kept = tuple(dataset for dataset in members if dataset in declared)
        if len(kept) >= 2:
            served.append(
                dataclasses.replace(
                    quantity,
                    datasets=kept,
                    caveats={d: c for d, c in quantity.caveats.items() if d in kept},
                    scopes={d: c for d, c in quantity.scopes.items() if d in kept},
                )
            )
    return tuple(served)


def check_composites(
    composites: Sequence[CompositeDeclaration],
    datasets: Sequence[DatasetDeclaration],
    statvars: Sequence[StatVarRow],
) -> tuple[CompositeDeclaration, ...]:
    """The `composites` whose component tables `datasets` all declare, each checked.

    Raises `IndexFormatError` for a composite whose provenance a dataset declares, with no
    component or two of one role, a recipe setting both a measured property and a basis, a
    stacked component limited to periods, a spliced component with none, or spliced periods
    that overlap or leave a year between them. A served stacked composite whose component
    tables' rows declare different role sets is refused too, since the composed frame has
    one set of role columns. A composite naming a table `datasets` does not declare is not served."""
    declared = {dataset.id for dataset in datasets}
    role_sets: dict[str, set[tuple[str, ...]]] = {}
    for row in statvars:
        for dataset_id in row.datasets:
            role_sets.setdefault(dataset_id, set()).add(row.observation_properties)
    served: list[CompositeDeclaration] = []
    for composite in composites:
        _check_composite_declaration(composite, declared)
        tables = {recipe.dataset for recipe in composite.components}
        if not tables <= declared:
            continue
        _check_declared_read(composite)
        if composite.kind == "stacked":
            signatures = {frozenset(role_sets.get(table, set())) for table in sorted(tables)}
            if len(signatures) > 1:
                raise IndexFormatError(
                    f"stacked composite {composite.provenance!r} reads tables {sorted(tables)!r} "
                    "whose rows declare different role sets"
                )
        served.append(composite)
    return tuple(served)


def _check_declared_read(composite: CompositeDeclaration) -> None:
    """Raise `ServedCompositeUndeclared` for a served composite whose component tables, marker
    table or bound destination total differ from those a `PartyRow` reads its provenance by
    (`declared_composite_reads`), or that declares none, so a party cell on its rows reads the
    tables and destination binding the index serves it from."""
    served = composite_read(composite)
    read = declared_composite_reads().get(composite.provenance)
    if read != served:
        raise ServedCompositeUndeclared(provenance=composite.provenance, served=served, read=read)


def _check_composite_declaration(composite: CompositeDeclaration, declared: set[str]) -> None:
    """Refuse a malformed composite declaration (`check_composites`)."""
    name = composite.provenance
    if name in declared:
        raise IndexFormatError(f"composite {name!r} is also declared as a dataset")
    roles = [recipe.role for recipe in composite.components]
    if not roles or len(set(roles)) != len(roles):
        raise IndexFormatError(f"composite {name!r} declares components {roles!r}")
    for recipe in composite.components:
        if recipe.measured_property is not None and recipe.basis is not None:
            raise IndexFormatError(
                f"composite {name!r} component {recipe.role!r} sets both a measured property "
                "and a basis"
            )
        if (recipe.periods is None) != (composite.kind == "stacked"):
            raise IndexFormatError(
                f"composite {name!r} is {composite.kind} and its component {recipe.role!r} "
                f"declares periods {recipe.periods!r}"
            )
        # A spliced component's zeros would fill the other components' years, which it
        # does not cover.
        if recipe.zero_absent and composite.kind == "spliced":
            raise IndexFormatError(
                f"spliced composite {name!r} component {recipe.role!r} reads absence as zero"
            )
    if composite.kind == "spliced":
        _check_spliced_periods(composite)


def _check_spliced_periods(composite: CompositeDeclaration) -> None:
    """Refuse spliced periods that overlap or leave a year out between them. Ordered by first
    year, each period must begin the year after the one before it ends."""
    periods = sorted(
        (cast("YearPeriod", recipe.periods) for recipe in composite.components),
        key=lambda period: -1 if period.first is None else period.first,
    )
    for earlier, later in itertools.pairwise(periods):
        if earlier.last is None or later.first is None or later.first != earlier.last + 1:
            raise IndexFormatError(
                f"spliced composite {composite.provenance!r} declares periods {earlier!r} and "
                f"{later!r}, which overlap or leave a year out"
            )


def parse_shape_slot_default(row: Mapping) -> ShapeSlotDefault:
    return ShapeSlotDefault(
        population_type=row["population_type"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def parse_broad_reading(row: Mapping) -> BroadReading:
    return BroadReading(
        property_dcid=row["property"],
        value_dcid=row["value"],
        reads_as=row["reads_as"],
        unless_bound=row["unless_bound"],
        held_with=row["held_with"],
        note=row["note"],
    )


def parse_partly_stated_value(row: Mapping) -> PartlyStatedValue:
    return PartlyStatedValue(
        provenance=row["provenance"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def parse_implied_value(row: Mapping) -> ImpliedValue:
    return ImpliedValue(
        population_type=row["population_type"],
        measured_property=row["measured_property"],
        property_dcid=row["property"],
        value_dcid=row["value"],
    )


def parse_measure_class(row: Mapping) -> MeasureClassDeclaration:
    """One `measure_classes` row, its pattern compiled, refusing a pattern that does not
    compile and a `fallback` that is not a boolean."""
    try:
        pattern = re.compile(row["pattern"])
    except re.error as exc:
        raise IndexFormatError(
            f"measure class {row['class']!r} pattern {row['pattern']!r} does not compile: {exc}"
        ) from exc
    fallback = row.get("fallback", False)
    if not isinstance(fallback, bool):
        raise IndexFormatError(f"measure class fallback {fallback!r} is not a boolean")
    return MeasureClassDeclaration(measure_class=row["class"], pattern=pattern, fallback=fallback)


def parse_stat_type_word(row: Mapping) -> StatTypeWordDeclaration:
    """One `stat_type_words` row, its pattern compiled, refusing a pattern that does not
    compile."""
    try:
        pattern = re.compile(row["pattern"])
    except re.error as exc:
        raise IndexFormatError(
            f"stat type {row['stat_type']!r} pattern {row['pattern']!r} does not compile: {exc}"
        ) from exc
    return StatTypeWordDeclaration(pattern=pattern, stat_type=row["stat_type"])


def parse_variable_aliases(payload: Mapping) -> dict[str, str]:
    """The `variable_aliases` block, refusing an alias that is not a non-empty lowercase
    string and an empty expansion."""
    aliases = dict(payload)
    invalid = invalid_when_named_entry(list(aliases))
    if invalid is not None:
        raise IndexFormatError(
            f"variable alias {list(aliases)[invalid]!r} must be a non-empty lowercase string"
        )
    for alias, expansion in aliases.items():
        if not isinstance(expansion, str) or not expansion.strip():
            raise IndexFormatError(f"variable alias {alias!r} expands to {expansion!r}")
    return aliases


def parse_slot_plain_names(payload: Mapping) -> dict[str, str]:
    """The `slot_plain_names` block, refusing a name that is not a non-empty string without
    surrounding space."""
    names = dict(payload)
    for prop, name in names.items():
        if not isinstance(name, str) or not name or name != name.strip():
            raise IndexFormatError(f"slot {prop!r} has plain name {name!r}")
    return names


def parse_party_types(rows: Sequence[Mapping]) -> dict[str, PartyKind | None]:
    """Each `party_types` row's type and kind, refusing a kind outside `PartyKind` other than
    `null` and a type declared twice."""
    kinds: dict[str, PartyKind | None] = {}
    for row in rows:
        type_, kind = row["type"], row["kind"]
        if kind is not None and kind not in PARTY_KINDS:
            raise IndexFormatError(
                f"party type {type_!r} carries kind {kind!r}, outside {sorted(PARTY_KINDS)!r}"
            )
        if type_ in kinds:
            raise IndexFormatError(f"party type {type_!r} is declared more than once")
        kinds[type_] = kind
    return kinds


def parse_party(row: Mapping) -> PartyRow:
    """One `parties` row, refusing a row without `published` or `types`, or with the
    `datasets` and `axes` keys of release format 1, a kind outside `PartyKind`, an axis outside
    the flow axes, a `totals` or `residuals` on a party that is not a total, and a false
    `sums_members` on a party that has no group or that counts residuals. `whole` markers are
    parsed by `_parse_whole_marker` and checked by `_check_whole_markers`, the dataset kinds by
    `_check_dataset_kinds`, and the class by `_check_party_class`. `published` and `types` are
    required and may be empty, and `types` must be a list of strings. `residuals`,
    `sums_members`, `label`, `whole`, `dataset_kinds` and `parent` are optional, a row
    without `sums_members` reads it as true, and `parent` must be a non-empty string.
    `party_class` is required on a `party` and a residual and may be absent on a total."""
    if legacy := sorted(_LEGACY_PARTY_KEYS & row.keys()):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries {legacy!r}, which release format 1 wrote; "
            "a party row lists its `published` dataset and axis pairs"
        )
    if "published" not in row:
        raise IndexFormatError(f"party {row.get('dcid')!r} carries no `published` list")
    if "types" not in row:
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries no `types` list; the release predates party "
            "types and needs a rebuild"
        )
    types = row["types"]
    if not isinstance(types, list) or not all(isinstance(type_, str) for type_ in types):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries `types` {types!r}, which is not a list of strings"
        )
    parent = row.get("parent")
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise IndexFormatError(
            f"party {row.get('dcid')!r} carries `parent` {parent!r}, which is not a dcid"
        )
    party = PartyRow(
        dcid=row["dcid"],
        kind=row["kind"],
        party_class=row.get("party_class") or _declared_class(row),
        totals=row["totals"],
        residuals=tuple(row.get("residuals", ())),
        sums_members=row.get("sums_members", True),
        label=row.get("label"),
        published=tuple(sorted((entry["dataset"], entry["axis"]) for entry in row["published"])),
        whole=tuple(
            sorted(
                (_parse_whole_marker(marker) for marker in row.get("whole", ())),
                key=lambda marker: marker.dataset,
            )
        ),
        dataset_kinds=tuple(
            sorted((entry["dataset"], entry["kind"]) for entry in row.get("dataset_kinds", ()))
        ),
        types=tuple(sorted(types)),
        parent=parent,
    )
    if party.kind not in PARTY_KINDS:
        raise IndexFormatError(
            f"party {party.dcid!r} carries kind {party.kind!r}, outside {sorted(PARTY_KINDS)!r}"
        )
    if unknown := sorted({axis for _, axis in party.published} - AXIS_LABELS):
        raise IndexFormatError(
            f"party {party.dcid!r} names axes {unknown!r}, outside {sorted(AXIS_LABELS)!r}"
        )
    if (party.totals is not None or party.residuals) and party.kind != "total":
        raise IndexFormatError(
            f"party {party.dcid!r} of kind {party.kind!r} names a group or residuals; "
            "only a total holds them"
        )
    if not party.sums_members and (party.totals is None or party.residuals):
        raise IndexFormatError(
            f"party {party.dcid!r} claims no sum of members but holds no group or counts "
            "residuals; only a total that holds a group and counts no residual makes no claim"
        )
    _check_dataset_kinds(party)
    _check_whole_markers(party)
    _check_party_class(party)
    return party


def _check_dataset_kinds(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a `dataset_kinds` list the row cannot include: a kind outside
    `PartyKind` or equal to the row's `kind`, a dataset the party is not published in or named
    twice, entries naming every dataset that publishes the party, whose kind is then one kind
    and belongs in `kind`, or any entry on a total that has a group or counts residuals, whose
    group has in every dataset."""
    publishing = {dataset for dataset, _ in party.published}
    named: set[str] = set()
    for dataset, kind in party.dataset_kinds:
        if kind not in PARTY_KINDS or kind == party.kind:
            raise IndexFormatError(
                f"party {party.dcid!r} takes kind {kind!r} in {dataset!r}; a dataset kind is one "
                f"of {sorted(PARTY_KINDS)!r} other than the row's kind {party.kind!r}"
            )
        if dataset not in publishing:
            raise IndexFormatError(
                f"party {party.dcid!r} takes a kind in {dataset!r}, which does not publish it"
            )
        if dataset in named:
            raise IndexFormatError(f"party {party.dcid!r} takes two kinds in {dataset!r}")
        named.add(dataset)
    if named and named >= publishing:
        raise IndexFormatError(
            f"party {party.dcid!r} takes a dataset kind in every dataset that publishes it; "
            "one kind in every dataset is its kind"
        )
    if party.dataset_kinds and (party.totals is not None or party.residuals):
        raise IndexFormatError(
            f"party {party.dcid!r} holds a group or residuals and takes a kind per dataset; a "
            "total that holds a group is a total in every dataset"
        )


def _parse_whole_marker(row: Mapping) -> WholeMarker:
    """One `whole` entry: its dataset, the classes it covers (sorted) and its optional window,
    which must be two years in order. `_check_whole_markers` checks the rest."""
    years = row.get("years")
    if years is not None:
        years = tuple(years)
        if len(years) != 2 or not all(isinstance(year, int) for year in years):
            raise IndexFormatError(f"whole marker years {years!r} is not a first and last year")
        if years[0] > years[1]:
            raise IndexFormatError(f"whole marker years {years!r} are out of order")
    return WholeMarker(dataset=row["dataset"], covers=tuple(sorted(row["covers"])), years=years)


def _check_whole_markers(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a `whole` marker list the row cannot include: on a party
    that is not a total, on other than exactly one published axis, for a dataset the party is
    not published in, takes another kind in (`PartyRow.kind_in`) or is marked twice for, or
    covering no class, a class outside `PartyClass` or one class twice."""
    if not party.whole:
        return
    if party.kind != "total":
        raise IndexFormatError(
            f"party {party.dcid!r} of kind {party.kind!r} carries a whole marker; only a total "
            "holds a population"
        )
    try:
        axis = party.sole_axis()
    except ValueError as error:
        raise IndexFormatError(
            f"party {party.dcid!r} carries a whole marker; a whole total stands on exactly one "
            f"published axis: {error}"
        ) from error
    marked: set[str] = set()
    for marker in party.whole:
        if not party.publishes(axis, (marker.dataset,)):
            raise IndexFormatError(
                f"party {party.dcid!r} is marked whole in {marker.dataset!r}, which does not "
                "publish it"
            )
        if (kind := party.kind_in(marker.dataset)) != "total":
            raise IndexFormatError(
                f"party {party.dcid!r} is marked whole in {marker.dataset!r}, where it takes the "
                f"kind {kind!r}; only a total holds a population"
            )
        if marker.dataset in marked:
            raise IndexFormatError(
                f"party {party.dcid!r} carries two whole markers for {marker.dataset!r}"
            )
        marked.add(marker.dataset)
        if not marker.covers:
            raise IndexFormatError(f"party {party.dcid!r} covers no class in {marker.dataset!r}")
        if unknown := sorted(set(marker.covers) - PARTY_CLASSES):
            raise IndexFormatError(
                f"party {party.dcid!r} covers classes {unknown!r} in {marker.dataset!r}, outside "
                f"{sorted(PARTY_CLASSES)!r}"
            )
        if len(set(marker.covers)) != len(marker.covers):
            raise IndexFormatError(
                f"party {party.dcid!r} names a covered class more than once in {marker.dataset!r}"
            )


def _check_party_class(party: PartyRow) -> None:
    """Raises `IndexFormatError` for a class the row cannot include: a `party` reading other
    than `official` or `private`, a residual reading other than `residual`, or a total whose
    markers name different classes or whose class is not the one they name (`covered_class`),
    or, for a total with no marker, not the one its kind override declares (`_declared_class`),
    `None` where it declares none. An index exported before parties included a class therefore
    refuses to load."""
    if party.kind == "party":
        if party.party_class not in ("official", "private"):
            raise IndexFormatError(
                f"party {party.dcid!r} carries class {party.party_class!r}; a party is "
                "official or private"
            )
        return
    if party.kind == "residual":
        if party.party_class != "residual":
            raise IndexFormatError(
                f"residual {party.dcid!r} carries class {party.party_class!r}; a residual is "
                "residual"
            )
        return
    classes = {covered_class(marker.covers) for marker in party.whole}
    if len(classes) > 1:
        raise IndexFormatError(
            f"total {party.dcid!r} has whole markers that name different classes "
            f"{sorted(map(str, classes))!r}"
        )
    declared = _declared_class({"dcid": party.dcid, "kind": "total"})
    expected = classes.pop() if classes else declared
    if party.party_class != expected:
        source = (
            "kind override gives" if not classes and declared is not None else "whole markers give"
        )
        raise IndexFormatError(
            f"total {party.dcid!r} carries class {party.party_class!r}, but its {source} "
            f"{expected!r}"
        )


def _declared_class(row: Mapping) -> PartyClass | None:
    """The class `PARTY_KIND_OVERRIDES` declares for `row`, a total that applies its override
    in every dataset (`KindOverride.party_class`), else `None`. A release exported before
    overrides included a class reads it here, so the Postcode Lottery Group is `private` in
    every release."""
    override = PARTY_KIND_OVERRIDES.get(row["dcid"])
    if override is None or override.datasets is not None or row["kind"] != "total":
        return None
    return override.party_class


def parse_stamp(payload: Mapping) -> IndexStamp:
    return IndexStamp(
        graph_endpoint=payload["graph_endpoint"],
        code_counts=dict(payload["code_counts"]),
        statvar_shape_counts=dict(payload["statvar_shape_counts"]),
        content_hash=payload["content_hash"],
        statvars_without_coverage=payload["statvars_without_coverage"],
    )


def parse_declared_defaults(
    code_system: str, rows: Sequence[Mapping]
) -> tuple[DeclaredDefault, ...]:
    """Parses a declaration's `defaults` list in order, refusing a default that fires on
    every open slot before the last (`misplaced_when_open`), since the defaults after it
    could never fire."""
    defaults = tuple(_parse_declared_default(row) for row in rows)
    misplaced = misplaced_when_open(defaults)
    if misplaced is not None:
        raise IndexFormatError(
            f"declaration for {code_system!r} lists the default {defaults[misplaced].code!r}, "
            "which fires on every open slot, before its last default"
        )
    return defaults


def _parse_declared_default(payload: Mapping) -> DeclaredDefault:
    """Parses a default block, requiring non-empty lowercase `when_named` terms, a boolean
    `when_open` and a non-empty `note`, and a note on a default that fires on an open slot.
    `when_open` and `note` read as false and none where absent.

    Matching casefolds terms and checks whole words."""
    when_named = tuple(payload["when_named"])
    invalid = invalid_when_named_entry(when_named)
    if invalid is not None:
        raise IndexFormatError(
            f"declared default when_named entry {when_named[invalid]!r} must be a "
            "non-empty lowercase string"
        )
    when_open = payload.get("when_open", False)
    note = payload.get("note")
    if not isinstance(when_open, bool):
        raise IndexFormatError(f"declared default when_open {when_open!r} is not a boolean")
    if note is not None and (not isinstance(note, str) or not note.strip()):
        raise IndexFormatError(f"declared default note {note!r} is not a non-empty string")
    if when_open and note is None:
        raise IndexFormatError(
            f"declared default {payload['code']!r} fires on an open slot and carries no note"
        )
    return DeclaredDefault(
        code=payload["code"],
        when_bound_under=tuple(payload["when_bound_under"]),
        when_named=when_named,
        when_open=when_open,
        note=note,
    )
