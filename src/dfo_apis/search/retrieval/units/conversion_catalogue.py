"""The facts behind every unit conversion offer, loaded once from the graph and the conversion
tables so that answers add no network reads.

A failed load keeps the last catalogue, or none, and is retried. A graph generation change reloads
it. Each request binds one catalogue for its lifetime.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType

from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.units.base_year import declared_base_year
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.source_facts.member_folds import dataset_recipe_id
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.materialise.conversion.convert import converted_facets, deflator_key
from dfo_data_tools.materialise.facets.candidates import unit_currency_code
from dfo_data_tools.materialise.facets.national_currency import read_national_currencies
from dfo_data_tools.materialise.rates.rate_tables import (
    RateTable,
    RateTableCache,
    RateTableInvalidError,
    RateTableKind,
    load_table,
)
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES, ConversionRecipe
from dfo_data_tools.materialise.rates.recipes import (
    DATASET_RECIPE_PROPERTIES,
    NodeArcs,
    RecipeNotDeclaredError,
    elect_recipe,
    recipe_datasets,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.platform.runtime.executor import submit_with_context

logger = logging.getLogger(__name__)

type _TableKey = tuple[RateTableKind, str, str]
_RECIPE_PROPERTY = "conversionRecipe"
_DATASET = "Dataset"
_RECIPE_NODE_PROPERTIES = (*DATASET_RECIPE_PROPERTIES, "isPartOf", "typeOf")
"""`typeOf` tells a Dataset from a provenance and keeps every live node from coming back with no
arcs.
"""
_MAX_SUBJECTS = 5000
"""The most subjects one reverse read lists; a truncated read fails the load."""


@dataclass(frozen=True, slots=True)
class RecipeTables:
    """Year coverage of one recipe's tables, counting only rates and deflators under
    `converted_facets`.
    """

    rate_years: Mapping[str, frozenset[int]]
    deflator_years: Mapping[str, frozenset[int]]
    base_year_min: int
    base_year_max: int
    currencies: tuple[str, ...] = field(init=False, compare=False, repr=False)
    years: frozenset[int] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        years = frozenset[int]().union(*self.rate_years.values(), *self.deflator_years.values())
        object.__setattr__(self, "currencies", tuple(sorted(self.rate_years)))
        object.__setattr__(self, "years", years)

    def deflator_years_of(self, entity: str, *, fallback: str | None) -> frozenset[int]:
        key = deflator_key(entity, fallback_entity=fallback, held=self.deflator_years)
        return self.deflator_years.get(key, frozenset())


@dataclass(frozen=True, slots=True)
class ConversionCatalogue:
    """Recipes by provenance, their tables, place currencies and names.

    `revision` digests these facts and keys the response cache. An entity with no name here is
    counted among the others.
    """

    recipes: Mapping[str, str]
    tables: Mapping[str, RecipeTables]
    national_currencies: Mapping[str, str]
    default_base_year: int
    entity_names: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    revision: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "revision", _revision(self))

    def recipe(self, provenance: str) -> ConversionRecipe | None:
        """The recipe `provenance` converts under, as a mint resolves it, or None."""
        recipe_id = dataset_recipe_id(provenance, recipe_of=self.recipes.get)
        return RECIPE_BODIES[recipe_id] if recipe_id is not None else None

    def served_recipe(self, provenances: Iterable[str]) -> ConversionRecipe | None:
        """The one recipe every provenance names, None when none or several."""
        recipes = {self.recipe(provenance) for provenance in provenances}
        return next(iter(recipes)) if len(recipes) == 1 else None


def _revision(catalogue: ConversionCatalogue) -> str:
    def years(by_key: Mapping[str, frozenset[int]]) -> list[tuple[str, list[int]]]:
        return [(key, sorted(found)) for key, found in sorted(by_key.items())]

    facts = (
        sorted(catalogue.recipes.items()),
        [
            (
                recipe_id,
                years(tables.rate_years),
                years(tables.deflator_years),
                tables.base_year_min,
                tables.base_year_max,
            )
            for recipe_id, tables in sorted(catalogue.tables.items())
        ],
        sorted(catalogue.national_currencies.items()),
        catalogue.default_base_year,
        sorted(catalogue.entity_names.items()),
    )
    return hashlib.sha256(repr(facts).encode()).hexdigest()


def load_conversion_catalogue(
    *,
    graph: EngineGraphClient,
    reader: GraphReader,
    sdmx: SdmxClient,
    cache: RateTableCache,
    deadline: float | None = None,
) -> ConversionCatalogue:
    """Read the catalogue, its independent reads in parallel.

    Raises the first failed read's error.

    Raises:
        RateTableInvalidError: a deflator table has no actual value.
        UpstreamResponseError: a listing was truncated.
    """
    table_keys = sorted({key for recipe in RECIPE_BODIES.values() for key in _table_keys(recipe)})

    def table(key: _TableKey) -> RateTable:
        kind, stat_var, provenance = key
        return load_table(
            kind=kind,
            stat_var=stat_var,
            provenance_id=provenance,
            sdmx=sdmx,
            graph=reader,
            cache=cache,
            deadline=deadline,
        )

    with ThreadPoolExecutor(max_workers=len(table_keys) + 3) as pool:
        table_futures = {key: submit_with_context(pool, table, key) for key in table_keys}
        recipes = submit_with_context(pool, _provenance_recipes, reader, deadline)
        currencies = submit_with_context(pool, read_national_currencies, reader, deadline=deadline)
        base_year = submit_with_context(pool, declared_base_year, graph, deadline=deadline)
        loaded = {key: future.result() for key, future in table_futures.items()}
        national = currencies.result()
        named = sorted(
            {
                entity
                for (kind, _stat_var, _provenance), table in loaded.items()
                if kind == "deflator"
                for entity in table.entities
            }
            | national.keys()
        )
        names = (
            reader.node_arcs_many(named, properties=("name",), deadline=deadline) if named else {}
        )
        return ConversionCatalogue(
            recipes=MappingProxyType(recipes.result()),
            tables=MappingProxyType(
                {
                    recipe.recipe_id: _recipe_tables(
                        recipe, *(loaded[key] for key in _table_keys(recipe))
                    )
                    for recipe in RECIPE_BODIES.values()
                }
            ),
            national_currencies=MappingProxyType(national),
            default_base_year=base_year.result(),
            entity_names=MappingProxyType(
                {
                    dcid: name
                    for dcid, arcs in names.items()
                    if arcs is not None and (name := label_or_self_name(arcs.get("name", ()), dcid))
                }
            ),
        )


def _table_keys(recipe: ConversionRecipe) -> tuple[_TableKey, _TableKey]:
    return (
        ("exchange_rate", recipe.exchange_rate_variable, recipe.table_provenance),
        ("deflator", recipe.deflator_variable, recipe.table_provenance),
    )


def _subjects(reader: GraphReader, dcid: str, prop: str, deadline: float | None) -> tuple[str, ...]:
    page = reader.node_subjects(dcid, property=prop, max_results=_MAX_SUBJECTS, deadline=deadline)
    if page.truncated:
        raise UpstreamResponseError(f"more than {_MAX_SUBJECTS} nodes name {dcid!r} by {prop}")
    return page.dcids


def _provenance_recipes(reader: GraphReader, deadline: float | None) -> dict[str, str]:
    """The recipe of each provenance and Dataset, elected as the materialiser elects it; one it
    would refuse has none.
    """
    naming = sorted(
        {
            subject
            for recipe_id in RECIPE_BODIES
            for subject in _subjects(reader, recipe_id, _RECIPE_PROPERTY, deadline)
        }
    )
    arcs = _read_missing(reader, {}, naming, deadline)
    candidates = {subject for subject in naming if _DATASET not in _types(arcs[subject])}
    for dataset in sorted(set(naming) - candidates):
        candidates.update(_subjects(reader, dataset, "isPartOf", deadline))
    arcs = _read_missing(reader, arcs, sorted(candidates), deadline)
    datasets = {dataset for node in candidates for dataset in recipe_datasets(arcs[node])}
    arcs = _read_missing(reader, arcs, sorted(datasets), deadline)
    recipes: dict[str, str] = {}
    for provenance in sorted(candidates | set(naming)):
        try:
            recipe = elect_recipe(
                provenance_id=provenance, provenance_arcs=arcs[provenance], dataset_arcs=arcs
            )
        except (RecipeNotDeclaredError, UpstreamResponseError) as exc:
            logger.error("%s elects no conversion recipe: %s", provenance, exc)
            continue
        recipes[provenance] = recipe.recipe_id
    return recipes


def _read_missing(
    reader: GraphReader,
    arcs: dict[str, NodeArcs],
    dcids: Sequence[str],
    deadline: float | None,
) -> dict[str, NodeArcs]:
    missing = [dcid for dcid in dcids if dcid not in arcs]
    if not missing:
        return arcs
    read = reader.node_arcs_many(missing, properties=_RECIPE_NODE_PROPERTIES, deadline=deadline)
    return arcs | {dcid: read.get(dcid) for dcid in missing}


def _types(arcs: NodeArcs) -> tuple[str, ...]:
    return arcs.get("typeOf", ()) if arcs is not None else ()


def _recipe_tables(
    recipe: ConversionRecipe, exchange_rates: RateTable, deflators: RateTable
) -> RecipeTables:
    years = [year for (_, year), (_, facet) in deflators.lookup.items() if facet == "actual"]
    if not years:
        raise RateTableInvalidError(
            f"deflator table {recipe.deflator_variable!r} holds no actual value"
        )
    converted = converted_facets(recipe.forecast_policy)
    rate_years: dict[str, set[int]] = {}
    for (entity, year), (_, facet) in exchange_rates.lookup.items():
        code = unit_currency_code(entity)
        if code in ISO_4217_CODES and facet in converted:
            rate_years.setdefault(code, set()).add(year)
    deflator_years: dict[str, set[int]] = {}
    for (entity, year), (_, facet) in deflators.lookup.items():
        held = deflator_years.setdefault(entity, set())
        if facet in converted:
            held.add(year)
    return RecipeTables(
        rate_years=MappingProxyType({code: frozenset(ys) for code, ys in rate_years.items()}),
        deflator_years=MappingProxyType(
            {entity: frozenset(ys) for entity, ys in deflator_years.items()}
        ),
        base_year_min=min(years),
        base_year_max=max(years),
    )


_UNBOUND = object()
_BOUND: ContextVar[ConversionCatalogue | object | None] = ContextVar(
    "conversion_catalogue", default=_UNBOUND
)


@contextmanager
def bound_conversion_catalogue(
    catalogue: ConversionCatalogue | None,
) -> Generator[ConversionCatalogue | None]:
    """Bind `catalogue` for the block; None binds a scope with nothing loaded."""
    token = _BOUND.set(catalogue)
    try:
        yield catalogue
    finally:
        _BOUND.reset(token)


def current_conversion_catalogue() -> ConversionCatalogue | None:
    bound = _BOUND.get()
    return bound if isinstance(bound, ConversionCatalogue) else None


def conversion_catalogue_unavailable() -> bool:
    """Whether this request's scope bound no catalogue. False outside any request scope."""
    return _BOUND.get() is None


_RETRY_DELAYS_S: tuple[float, ...] = (5.0, 15.0, 60.0, 300.0)
"""The last delay repeats."""


class ConversionCatalogueService:
    """The process's loaded `ConversionCatalogue`.

    One daemon thread runs loads one at a time, so the last load requested is the last to publish. A
    failed load keeps the previous catalogue and is retried until one succeeds.
    """

    def __init__(self, *, retry_delays_s: Sequence[float] = _RETRY_DELAYS_S) -> None:
        if not retry_delays_s:
            raise ValueError("retry_delays_s needs at least one delay")
        self._retry_delays_s = tuple(retry_delays_s)
        self._state = threading.Condition()
        self._attempted = threading.Event()
        self._catalogue: ConversionCatalogue | None = None
        self._loader: Callable[[], ConversionCatalogue] | None = None
        self._pending = False
        self._running = False
        self._closed = False

    def snapshot(self) -> ConversionCatalogue | None:
        return self._catalogue

    def stats(self) -> Mapping[str, int]:
        return {"loaded": int(self._catalogue is not None)}

    def start(self, loader: Callable[[], ConversionCatalogue]) -> None:
        with self._state:
            self._loader = loader
        self.reload_in_background()

    def reload_in_background(self) -> None:
        """Request a load, which also ends any retry delay."""
        with self._state:
            if self._loader is None or self._closed:
                return
            self._pending = True
            self._state.notify_all()
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._run, name="conversion-catalogue", daemon=True).start()

    def wait_first_load(self, timeout_s: float) -> bool:
        """Wait at most `timeout_s` for the first load to end; return whether a catalogue is loaded."""
        self._attempted.wait(timeout_s)
        return self._catalogue is not None

    def close(self) -> None:
        with self._state:
            self._closed = True
            self._state.notify_all()

    def _run(self) -> None:
        failures = 0
        while True:
            with self._state:
                if failures and not self._pending:
                    delay = self._retry_delays_s[min(failures, len(self._retry_delays_s)) - 1]
                    self._state.wait_for(lambda: self._pending or self._closed, timeout=delay)
                if self._closed or not (failures or self._pending):
                    self._running = False
                    return
                self._pending = False
                loader = self._loader
            assert loader is not None  # `reload_in_background` starts no thread without one
            failures = 0 if self._load(loader) else failures + 1
            self._attempted.set()

    def _load(self, loader: Callable[[], ConversionCatalogue]) -> bool:
        started = time.monotonic()
        try:
            catalogue = loader()
        except Exception:
            # A process boundary. Offers are an enrichment, so a failed load leaves the app running.
            logger.exception(
                "conversion catalogue load failed; answers state unit_conversion_unavailable "
                "until a load succeeds, and the load is retried"
            )
            return False
        self._catalogue = catalogue
        logger.info(
            "conversion catalogue loaded in %.2f s: %d provenances, %d places",
            time.monotonic() - started,
            len(catalogue.recipes),
            len(catalogue.national_currencies),
        )
        return True
