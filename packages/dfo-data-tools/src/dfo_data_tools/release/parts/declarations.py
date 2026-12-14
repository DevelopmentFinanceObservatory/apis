"""DFO's hand-written declarations, the one input of the DFO layer beside the platform parts.

`Declarations` has what `dfo_data_tools.release.parts.dfo` and `dfo_data_tools.release.parts.platform` pass on: the
code-index declarations `dfo_data_tools.indexes.code_index.exchange.export` takes as arguments, the quantities and concepts
among them, `ROLE_AXES` and the authored rows. `declarations_json` serialises them with the
tables read by `dfo_data_tools.indexes.code_index.exchange.export`, `dfo_data_tools.datacommons.graph.visible_arcs` and `dfo_apis.search.scope` from their
modules (the synonym tables, short names, composites, measure value texts, slot plain names, the
scope conventions and `IMPORT_ADDED_CONSTRAINT_PROPERTIES`), so the declarations hash moves when
any input of the DFO layer does.

`withhold_datasets` derives the declarations a release is built with when opt-in datasets are
withheld: the declarations less those datasets and everything declared for them alone. The
builder reads the datasets to withhold from `WITHHOLD_DATASETS_ENV`
(`dfo_data_tools.release.jobs.job.JobSettings.withhold_datasets`), so a graph that does not yet have a dataset
builds a release, with its declarations hash, before its import lands.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Final, cast

from dfo_data_tools.datacommons.graph.visible_arcs import IMPORT_ADDED_CONSTRAINT_PROPERTIES
from dfo_data_tools.indexes.code_index.model import declarations as code_index_declarations
from dfo_data_tools.indexes.code_index.model import (
    declared_words,
    multilaterals,
    scope_conventions,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CodeSystemConfig,
    KindOverride,
    TotalGroup,
    WholePopulationTotal,
)
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    CompositeDeclaration,
    Concept,
    ConceptMember,
    DatasetDeclaration,
    ImpliedValue,
    MeasureAxis,
    MeasureClassDeclaration,
    MeasurePartitionLabel,
    PartlyStatedValue,
    PartyKind,
    Quantity,
    ShapeSlotDefault,
    StatTypeWordDeclaration,
    UnitPin,
    WholeTotalSet,
)
from dfo_data_tools.platform.vocabulary.roles import ROLE_AXES, RoleAxis
from dfo_data_tools.release.parts.authored import AUTHORED, Authored

_MODULE_TABLES: Final[tuple[tuple[ModuleType, str], ...]] = (
    (declared_words, "CODE_ALSO_CALLED"),
    (declared_words, "CODE_SHORT_NAMES"),
    (declared_words, "CODE_SYNONYMS"),
    (code_index_declarations, "COMPOSITES"),
    (code_index_declarations, "CONTAINING_TOTALS"),
    (code_index_declarations, "DAC_RECIPIENT_LIST_DATASETS"),
    (declared_words, "DECLARED_MEASURE_VALUES"),
    (declared_words, "MEASURE_VALUE_TEXT"),
    (declared_words, "MEASURE_WORD_SYNONYMS_KEPT"),
    (declared_words, "SLOT_PLAIN_NAMES"),
    (multilaterals, "ORGANIZATION_TYPE"),
    (scope_conventions, "BASIS_MEASURES"),
    (scope_conventions, "BASIS_RESTRICTIONS"),
    (scope_conventions, "BILATERAL_SOURCES"),
    (scope_conventions, "CONVENTION_CURRENCY"),
    (scope_conventions, "COUNTRY_TYPE"),
    (scope_conventions, "DAC_ALL_MULTILATERAL_RECIPIENTS"),
    (scope_conventions, "DAC_ALL_RECIPIENTS"),
    (scope_conventions, "DAC_BILATERAL_ORGANISATIONS"),
    (scope_conventions, "DAC_BILATERAL_RESIDUAL_TYPE"),
    (scope_conventions, "DAC_DEVELOPING_COUNTRIES"),
    (scope_conventions, "DAC_MULTILATERAL_RESIDUAL_TYPE"),
    (scope_conventions, "DONOR_ORGANISATIONS"),
    (scope_conventions, "INCLUSIVE_SOURCES"),
    (scope_conventions, "MEASURE_BASIS_CONVENTIONS"),
    (scope_conventions, "OFFICIAL_DONOR_MEASURES"),
    (scope_conventions, "OPTION_LABELS"),
    (scope_conventions, "PROVIDER_CONVENTIONS"),
    (scope_conventions, "PROVIDER_SCOPE_RULES"),
    (scope_conventions, "PUBLISHED_PROVIDER_SCOPES"),
    (scope_conventions, "REDISTRIBUTED_PROVIDERS"),
    (scope_conventions, "REGION_NAMES"),
    (scope_conventions, "REGION_READINGS"),
    (scope_conventions, "SECTOR_GROUPINGS"),
)
"""The tables read from their modules rather than passed as arguments, each with its module: the
`dfo_data_tools.indexes.code_index.model.declarations` tables `dfo_data_tools.indexes.code_index.exchange.export` reads, the composites
`dfo_data_tools.indexes.code_index.model.composites` serves (`COMPOSITES`), the totals `search` binds on an open flow side (`CONTAINING_TOTALS`), the datasets that read the
DAC's developing countries as every recipient they hold (`DAC_RECIPIENT_LIST_DATASETS`), the
graph type `dfo_data_tools.indexes.code_index.model.multilaterals` reads a multilateral by, and the
`dfo_data_tools.indexes.code_index.model.scope_conventions` tables `dfo_apis.search.scope` reads. Every name is
unique across modules, since `declarations_json` keys each table by its name alone."""


@dataclass(frozen=True)
class Withheld:
    """What `withhold_datasets` left out: the withheld datasets as the full declarations declare
    them, and the code systems it removed with them. `dfo_data_tools.release.parts.dfo.dfo_inputs` reads both,
    so the build has no indicator of a withheld dataset's members and no `StatVar` binding a
    removed system's property."""

    datasets: tuple[DatasetDeclaration, ...]
    code_systems: tuple[str, ...]


@dataclass(frozen=True)
class Declarations:
    """The declarations one release is built with. `DECLARATIONS` has the committed ones, and
    `withhold_datasets` derives them less some opt-in datasets, recording those in `withheld`.
    A test may replace fields to build from a smaller graph."""

    code_systems: Sequence[CodeSystemConfig]
    datasets: Sequence[DatasetDeclaration]
    listed_datasets: Sequence[str]
    source_code_units: Mapping[tuple[str, str], UnitPin]
    party_type_kinds: Mapping[str, PartyKind | None]
    party_kind_overrides: Mapping[str, KindOverride]
    total_groups: Mapping[str, TotalGroup]
    private_providers: Mapping[int, str]
    whole_totals: Mapping[str, WholePopulationTotal]
    whole_total_sets: Sequence[WholeTotalSet]
    measure_axes: Sequence[MeasureAxis]
    measure_partition_labels: Sequence[MeasurePartitionLabel]
    measure_nouns: Sequence[MeasurePartitionLabel]
    shape_slot_defaults: Sequence[ShapeSlotDefault]
    broad_readings: Sequence[BroadReading]
    partly_stated_values: Sequence[PartlyStatedValue]
    implied_values: Sequence[ImpliedValue]
    measure_classes: Sequence[MeasureClassDeclaration]
    variable_aliases: Mapping[str, str]
    stat_type_words: Sequence[StatTypeWordDeclaration]
    quantities: Sequence[Quantity]
    concepts: Sequence[Concept]
    role_axes: Mapping[str, RoleAxis]
    authored: Authored
    withheld: Withheld | None = None

    def declarations_json(self) -> bytes:
        """Every declaration as JSON with sorted keys: the code-index declarations under
        `dfo_data_tools.indexes.code_index`, keyed by their constant names in lower case, then `role_axes`,
        `import_added_constraint_properties`, `authored` and, where datasets are withheld,
        `withheld`. Declarations withholding nothing serialise as they did before `withheld`
        existed, so their hash is unchanged."""
        code_index = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if field.name not in {"role_axes", "authored", "withheld"}
        }
        code_index.update({name.lower(): getattr(module, name) for module, name in _MODULE_TABLES})
        document: dict[str, object] = {
            "code_index": code_index,
            "role_axes": self.role_axes,
            "import_added_constraint_properties": IMPORT_ADDED_CONSTRAINT_PROPERTIES,
            "authored": self.authored,
        }
        if self.withheld is not None:
            document["withheld"] = self.withheld
        text = json.dumps(_plain(document), sort_keys=True, ensure_ascii=False, indent=1)
        return (text + "\n").encode("utf-8")

    def declarations_hash(self) -> str:
        """The SHA-256 hex digest of `declarations_json`."""
        return hashlib.sha256(self.declarations_json()).hexdigest()


def _plain(value: object) -> object:
    """`value` as JSON values: a dataclass as an object of its fields, a mapping as an object
    (an integer key as its decimal text, a tuple of strings as its JSON array text), a set as
    a sorted array, a compiled pattern as its pattern and flags. Raises `TypeError` for
    anything else that JSON cannot represent, and for a mapping key of any other type."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)
        }
    if isinstance(value, re.Pattern):
        return {"pattern": value.pattern, "flags": int(value.flags)}
    if isinstance(value, Mapping):
        keys = [key for key in value if not _plain_key(key)]
        if keys:
            raise TypeError(
                "declaration mapping keys must be strings, integers or tuples of strings; "
                f"got {keys[:5]!r}"
            )
        return {
            json.dumps(list(key)) if isinstance(key, tuple) else str(key): _plain(item)
            for key, item in value.items()
        }
    if isinstance(value, frozenset | set):
        return sorted(cast("list[str]", [_plain(item) for item in value]))
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, str | int | float):
        return value
    raise TypeError(f"cannot serialise a declaration of type {type(value).__name__}")


def _plain_key(key: object) -> bool:
    """Whether `_plain` writes `key` as an object key: a string, an integer or a tuple of
    strings."""
    if isinstance(key, tuple):
        return all(isinstance(part, str) for part in key)
    return isinstance(key, str | int)


DECLARATIONS: Final[Declarations] = Declarations(
    code_systems=code_index_declarations.CODE_SYSTEMS,
    datasets=code_index_declarations.DATASETS,
    listed_datasets=code_index_declarations.LISTED_DATASETS,
    source_code_units=code_index_declarations.SOURCE_CODE_UNITS,
    party_type_kinds=code_index_declarations.PARTY_TYPE_KINDS,
    party_kind_overrides=code_index_declarations.PARTY_KIND_OVERRIDES,
    total_groups=code_index_declarations.TOTAL_GROUPS,
    private_providers=code_index_declarations.PRIVATE_PROVIDERS,
    whole_totals=code_index_declarations.WHOLE_POPULATION_TOTALS,
    whole_total_sets=code_index_declarations.WHOLE_TOTAL_SETS,
    measure_axes=code_index_declarations.MEASURE_AXES,
    measure_partition_labels=declared_words.MEASURE_PARTITION_LABELS,
    measure_nouns=declared_words.MEASURE_NOUNS,
    shape_slot_defaults=declared_words.SHAPE_SLOT_DEFAULTS,
    broad_readings=declared_words.BROAD_READINGS,
    partly_stated_values=declared_words.PARTLY_STATED_VALUES,
    implied_values=declared_words.IMPLIED_VALUES,
    measure_classes=declared_words.MEASURE_CLASSES,
    variable_aliases=declared_words.VARIABLE_ALIASES,
    stat_type_words=declared_words.STAT_TYPE_WORDS,
    quantities=code_index_declarations.QUANTITIES,
    concepts=declared_words.CONCEPTS,
    role_axes=ROLE_AXES,
    authored=AUTHORED,
)


WITHHOLD_DATASETS_ENV: Final[str] = "GRAPH_RELEASE_WITHHOLD_DATASETS"
"""The environment variable naming the datasets a release build withholds
(`withhold_datasets`), comma-separated, each by its id or its label. Unset or empty withholds
none."""


class WithholdRefused(ValueError):
    """A dataset named for withholding is not a declared opt-in dataset, a composite reads it,
    or withholding it removes a code system a remaining declaration names
    (`withhold_datasets`)."""


def withhold_datasets(declarations: Declarations, names: Collection[str]) -> Declarations:
    """`declarations` less the datasets `names` names, each by its id or its label
    (case-insensitive), and less every declaration that exists for them alone. Empty `names`
    returns `declarations` itself.

    Each code system's `declared_by_every_statvar_of` loses the withheld datasets. A system all
    of whose listed datasets are withheld goes too where it is `table_local`, the withheld
    table's codes. Any other such system stays with an empty listing, since a remaining
    dataset's statistical variables may state it without every one stating it, as CRS statistical variables state
    `crsCooperationModality`. Of the other declarations, a party kind override scoped to
    withheld datasets alone goes and a scoped one loses them, as do a whole total's datasets,
    a whole total set naming a total that went, a source code unit and a partly stated value
    of a withheld dataset, a quantity's datasets, caveats and scopes (the quantity going when
    fewer than two datasets remain, as `dfo_data_tools.indexes.code_index.exchange.loader` serves it), and a concept's members
    binding a removed system and its `absent` entries naming one, and a member's codes that
    only a withheld dataset defines (`MemberCodes.dataset_codes`), the member going when a code
    system is left with no code and the concept when no member remains.
    `Declarations.withheld` records the withheld datasets as `declarations` declares them and
    the code systems removed, added to any `declarations` already records.

    Raises `WithholdRefused` where a name matches no declared dataset, where it names a
    dataset that is not `opt_in`, so the core tables can never be withheld, where a declared
    composite (`dfo_data_tools.indexes.code_index.model.declarations.COMPOSITES`) reads a withheld dataset, since the
    export and every serving process read the composites from their module, where a remaining
    dataset's invariants, a composite's component or a remaining code system's default names
    a removed code system, and where a remaining quantity scopes a dataset to a concept that
    went."""
    if not names:
        return declarations
    by_name: dict[str, DatasetDeclaration] = {}
    for dataset in declarations.datasets:
        by_name[dataset.id.casefold()] = dataset
        by_name.setdefault(dataset.label.casefold(), dataset)
    unknown = sorted(name for name in names if name.casefold() not in by_name)
    if unknown:
        raise WithholdRefused(
            f"{WITHHOLD_DATASETS_ENV} names no declared dataset: {unknown}; declared: "
            f"{sorted(dataset.id for dataset in declarations.datasets)}"
        )
    named = {by_name[name.casefold()].id: by_name[name.casefold()] for name in names}
    if core := sorted(dataset.id for dataset in named.values() if not dataset.opt_in):
        raise WithholdRefused(
            f"{WITHHOLD_DATASETS_ENV} names datasets that are not opt-in, which a release "
            f"always holds: {core}"
        )
    withheld = frozenset(named)

    code_systems: list[CodeSystemConfig] = []
    removed: dict[str, CodeSystemConfig] = {}
    for config in declarations.code_systems:
        listed = tuple(d for d in config.declared_by_every_statvar_of if d not in withheld)
        if config.declared_by_every_statvar_of and not listed and config.table_local:
            removed[config.code_system] = config
        else:
            code_systems.append(dataclasses.replace(config, declared_by_every_statvar_of=listed))
    datasets = [dataset for dataset in declarations.datasets if dataset.id not in withheld]
    composites = code_index_declarations.COMPOSITES
    if read := sorted(
        f"{composite.provenance} reads {component.dataset}"
        for composite in composites
        for component in composite.components
        if component.dataset in withheld or component.provenance in withheld
    ):
        raise WithholdRefused(f"declared composites read withheld datasets: {read}")
    _refuse_removed_systems(removed, datasets, composites, code_systems)

    concepts = _concepts_without(declarations.concepts, frozenset(removed), withheld)
    whole_totals = {
        party: dataclasses.replace(
            total, datasets={d: w for d, w in total.datasets.items() if d not in withheld}
        )
        for party, total in declarations.whole_totals.items()
        if set(total.datasets) - withheld
    }
    return dataclasses.replace(
        declarations,
        code_systems=tuple(code_systems),
        datasets=tuple(datasets),
        source_code_units={
            key: pin
            for key, pin in declarations.source_code_units.items()
            if key[0] not in withheld
        },
        party_kind_overrides=_overrides_without(declarations.party_kind_overrides, withheld),
        whole_totals=whole_totals,
        whole_total_sets=tuple(
            total_set
            for total_set in declarations.whole_total_sets
            if not set(total_set.members) & (declarations.whole_totals.keys() - whole_totals.keys())
        ),
        partly_stated_values=tuple(
            value for value in declarations.partly_stated_values if value.provenance not in withheld
        ),
        quantities=_quantities_without(
            declarations.quantities,
            withheld,
            lost_concepts={concept.id for concept in declarations.concepts}
            - {concept.id for concept in concepts},
        ),
        concepts=concepts,
        withheld=Withheld(
            datasets=(
                *(declarations.withheld.datasets if declarations.withheld else ()),
                *(dataset for dataset in declarations.datasets if dataset.id in withheld),
            ),
            code_systems=(
                *(declarations.withheld.code_systems if declarations.withheld else ()),
                *removed,
            ),
        ),
    )


def withhold_setting(declarations: Declarations, setting: str) -> Declarations:
    """`declarations` less the datasets `setting` names (`withhold_datasets`): the value of
    `WITHHOLD_DATASETS_ENV`, comma-separated names, blanks ignored. The builder
    (`dfo_data_tools.release.jobs.job`) and `dfo_data_tools.release.jobs.rebuild` resolve the setting through this one
    function, so a rebuild with the builder's setting builds what the builder built."""
    names = [name.strip() for name in setting.split(",") if name.strip()]
    return withhold_datasets(declarations, names)


def _refuse_removed_systems(
    removed: Mapping[str, CodeSystemConfig],
    datasets: Sequence[DatasetDeclaration],
    composites: Sequence[CompositeDeclaration],
    code_systems: Sequence[CodeSystemConfig],
) -> None:
    """Raises `WithholdRefused` where a remaining declaration names a code system of
    `removed`: a dataset's invariant, a composite component's bound or dropped slot, or a code
    system's default bound under one of the removed system's declared codes."""
    if not removed:
        return
    needs: list[str] = [
        f"dataset {dataset.id} states {system}"
        for dataset in datasets
        for system in dataset.invariants
        if system in removed
    ]
    needs.extend(
        f"composite {composite.provenance} reads {system}"
        for composite in composites
        for component in composite.components
        for system in sorted({*component.bind, *component.drop_unbound})
        if system in removed
    )
    removed_codes = {
        code: system
        for system, config in removed.items()
        for code in (
            *config.uncoded,
            *(default.code for default in config.defaults),
            *(parent.dcid for parent in config.declared_parents),
            *(child for parent in config.declared_parents for child in parent.children),
        )
    }
    needs.extend(
        f"code system {config.code_system} defaults under {removed_codes[code]} code {code}"
        for config in code_systems
        for default in config.defaults
        for code in default.when_bound_under
        if code in removed_codes
    )
    if needs:
        raise WithholdRefused(
            f"withholding removes code systems {sorted(removed)} that remaining declarations "
            f"still name: {needs}"
        )


def _concepts_without(
    concepts: Sequence[Concept], removed: frozenset[str], withheld: frozenset[str]
) -> tuple[Concept, ...]:
    """`concepts` less each member binding a code system of `removed` and each `absent` entry
    naming one, each member's entries less the codes only `withheld` datasets define
    (`MemberCodes.dataset_codes`), less each member left binding no code of a system, and less
    every concept left with no member. The export accepts a concept with no member, so it goes
    here as a concept whose members all bind removed systems goes, and `_quantities_without`
    refuses a quantity still scoped to it."""
    kept: list[Concept] = []
    for concept in concepts:
        members: list[ConceptMember] = []
        for member in concept.members:
            if member.code_systems & removed:
                continue
            codes = tuple(entry.without_datasets(withheld) for entry in member.codes)
            if all(entry.codes for entry in codes):
                members.append(dataclasses.replace(member, codes=codes))
        if members:
            kept.append(
                dataclasses.replace(
                    concept,
                    members=tuple(members),
                    absent=tuple(system for system in concept.absent if system not in removed),
                )
            )
    return tuple(kept)


def _overrides_without(
    overrides: Mapping[str, KindOverride], withheld: frozenset[str]
) -> dict[str, KindOverride]:
    """`overrides` with the `withheld` datasets removed from each scope, and with every
    override scoped only to withheld datasets removed."""
    kept: dict[str, KindOverride] = {}
    for party, override in overrides.items():
        if override.datasets is None:
            kept[party] = dataclasses.replace(override, reviewed=override.reviewed - withheld)
        elif scoped := override.datasets - withheld:
            kept[party] = dataclasses.replace(
                override, datasets=scoped, reviewed=override.reviewed - withheld
            )
    return kept


def _quantities_without(
    quantities: Sequence[Quantity], withheld: frozenset[str], *, lost_concepts: Collection[str]
) -> tuple[Quantity, ...]:
    """`quantities`, each less the `withheld` datasets with their caveats and scopes, and less
    every quantity left with fewer than two datasets. Raises `WithholdRefused` where a kept
    quantity scopes a dataset to one of `lost_concepts`, the concepts withholding removed."""
    kept: list[Quantity] = []
    for quantity in quantities:
        datasets = tuple(d for d in quantity.datasets if d not in withheld)
        if len(datasets) < 2:
            continue
        scopes = {d: c for d, c in quantity.scopes.items() if d not in withheld}
        if lost := sorted(set(scopes.values()) & set(lost_concepts)):
            raise WithholdRefused(
                f"quantity {quantity.id!r} scopes datasets to concepts withholding removes: {lost}"
            )
        kept.append(
            dataclasses.replace(
                quantity,
                datasets=datasets,
                caveats={d: c for d, c in quantity.caveats.items() if d not in withheld},
                scopes=scopes,
            )
        )
    return tuple(kept)


__all__ = [
    "DECLARATIONS",
    "WITHHOLD_DATASETS_ENV",
    "Declarations",
    "Withheld",
    "WithholdRefused",
    "withhold_datasets",
    "withhold_setting",
]
