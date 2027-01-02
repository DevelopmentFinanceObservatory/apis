from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import threading
import time

import pytest

from dfo_apis.search.models.options import (
    OptionsFor,
    OptionsRequest,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingUnbound,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentitySlot,
    IdentityWindowAll,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs.definition_plan import DefinitionPlan
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import WalkPages
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.publication.jobs import Ingestion
from search.engine.options import population as population_module
from search.engine.options.population import OptionsPopulation
from search.engine.options.population_memo import (
    OptionsPopulationMemo,
    _population_key,
)
from search.engine.options.resolve import resolve_options_target
from tests.data_tools.indexes.code_index.aid_identity import (
    AID_TYPE,
    IMPUTED_MEMBER_COUNT,
    IMPUTED_PROVENANCE,
    imputed_education_aid_identity,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue
from tests.data_tools.indexes.statvar_members.conftest import (
    KENYA_LIFE_EXPECTANCY_ARCS,
    FakeMemberArcReader,
    kenya_reader,
)
from tests.data_tools.release.support import (
    KEYED_ALIKE_CHANGES,
    release_keyed_alike,
    release_of_import,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_walks_store_nothing",
)


@pytest.fixture
def _walks_store_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The enumerator's group and page caches would answer a repeat walk, hiding whether the memo
    derived.
    """
    enumerator = MemberEnumerator(max_weight=0, max_page_weight=0)
    monkeypatch.setattr(population_module, "shared_enumerator", lambda: enumerator)


_NON_INDEX_SHAPE = IdentityShapeSchema(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)


def _identity(*, entities: dict[str, list[str]] | None = None) -> BaseIdentity:
    return BaseIdentity(
        shape=_NON_INDEX_SHAPE,
        slots=[IdentitySlot(property="gender", binding=IdentityBindingUnbound())],
        entities=entities or {},
        requested_window=IdentityWindowAll(),
    )


def _graph_calls(graph: FakeMemberArcReader) -> int:
    return graph.calls["node_subjects"] + graph.calls["node_arcs_many"]


class _CountingReader:
    """With `generation`, a flip changes the enumerator's flight key along with the memo's."""

    def __init__(
        self,
        inner: FakeMemberArcReader,
        *,
        block_first: bool = False,
        generation: FakeGeneration | None = None,
    ) -> None:
        self._inner = inner
        self._generation = generation
        self.node_subjects_calls = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self._block_first = block_first

    def node_subjects(self, *args, **kwargs):
        self.node_subjects_calls += 1
        if self._block_first and self.node_subjects_calls == 1:
            self.started.set()
            assert self.release.wait(timeout=5), "test deadlocked waiting for release"
        return self._inner.node_subjects(*args, **kwargs)

    def node_arcs_many(self, *args, **kwargs):
        return self._inner.node_arcs_many(*args, **kwargs)

    def generation_stamp(self) -> GenerationStamp:
        if self._generation is not None:
            return self._generation.stamp()
        return self._inner.generation_stamp()

    def source_key(self) -> str:
        return self._inner.source_key()


class _FailFirstReader:
    def __init__(self, inner: FakeMemberArcReader) -> None:
        self._inner = inner
        self.node_subjects_calls = 0

    def node_subjects(self, *args, **kwargs):
        self.node_subjects_calls += 1
        if self.node_subjects_calls == 1:
            raise EngineInputError(
                "simulated transport failure", code="request_invalid", status=400
            )
        return self._inner.node_subjects(*args, **kwargs)

    def node_arcs_many(self, *args, **kwargs):
        return self._inner.node_arcs_many(*args, **kwargs)

    def generation_stamp(self) -> GenerationStamp:
        return self._inner.generation_stamp()

    def source_key(self) -> str:
        return self._inner.source_key()


def test_miss_derives_and_returns_the_real_population():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    graph = kenya_reader()

    result = memo.get_or_derive(_identity(), graph)

    assert isinstance(result, OptionsPopulation)
    assert result.source == "graph"
    assert result.stat_var_dcids == ("LifeExpectancy_Person",)
    assert _graph_calls(graph) > 0


def test_hit_within_ttl_makes_no_second_derivation():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    graph = kenya_reader()
    identity = _identity()

    first = memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)
    second = memo.get_or_derive(identity, graph)

    assert second == first
    assert _graph_calls(graph) == calls_after_first, "a hit must never touch the graph again"


def test_entry_lifetime_with_injected_clock_forces_a_fresh_derivation():
    clock = [0.0]
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, clock=lambda: clock[0])
    graph = kenya_reader()
    identity = _identity()
    max_age_s = GenerationStamp(token=None).max_age_s

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)

    clock[0] = max_age_s - 1  # still within the unknown stamp's own lifetime
    memo.get_or_derive(identity, graph)
    assert _graph_calls(graph) == calls_after_first, "still within lifetime: must stay a hit"

    clock[0] = max_age_s + 1  # past the unknown stamp's own lifetime
    memo.get_or_derive(identity, graph)
    assert _graph_calls(graph) > calls_after_first, "past the lifetime: must re-derive"


def test_concurrent_callers_for_the_same_key_single_flight_to_one_derivation():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    reader = _CountingReader(kenya_reader(), block_first=True)
    identity = _identity()
    results: list[OptionsPopulation] = []
    results_lock = threading.Lock()

    def worker():
        result = memo.get_or_derive(identity, reader)
        with results_lock:
            results.append(result)

    t1 = threading.Thread(target=contextvars.copy_context().run, args=(worker,))
    t1.start()
    assert reader.started.wait(timeout=5), "leader never reached the fake reader"
    t2 = threading.Thread(target=contextvars.copy_context().run, args=(worker,))
    t2.start()
    time.sleep(0.05)  # give t2 a chance to park on the in-flight slot
    reader.release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert reader.node_subjects_calls == 1, "two concurrent callers must share one derivation"
    assert len(results) == 2
    assert results[0] == results[1]


def test_a_follower_past_its_deadline_raises_promptly_while_the_owner_keeps_deriving():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    reader = _CountingReader(kenya_reader(), block_first=True)
    identity = _identity()

    def owner():
        memo.get_or_derive(identity, reader)

    t = threading.Thread(target=contextvars.copy_context().run, args=(owner,))
    t.start()
    assert reader.started.wait(timeout=5), "owner never reached the fake reader"

    before = time.monotonic()
    with pytest.raises(asyncio.TimeoutError):
        memo.get_or_derive(identity, reader, deadline=time.monotonic() + 0.05)
    assert time.monotonic() - before < 2, "the follower must not have waited for the owner"

    reader.release.set()
    t.join(timeout=5)

    calls_after_owner = reader.node_subjects_calls
    result = memo.get_or_derive(identity, reader)
    assert result.stat_var_dcids == ("LifeExpectancy_Person",)
    assert reader.node_subjects_calls == calls_after_owner, "a later call must hit, not re-derive"


def test_a_failed_derivation_is_not_cached_and_retries_on_the_next_call():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    reader = _FailFirstReader(kenya_reader())
    identity = _identity()

    with pytest.raises(EngineInputError):
        memo.get_or_derive(identity, reader)

    result = memo.get_or_derive(identity, reader)

    assert result.stat_var_dcids == ("LifeExpectancy_Person",)
    assert reader.node_subjects_calls == 2, "the failed attempt must not have been cached"


def test_a_waiter_on_a_failing_inflight_derivation_gets_the_same_failure():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    identity = _identity()
    started = threading.Event()
    release = threading.Event()

    class _FailingSlowReader:
        def generation_stamp(self) -> GenerationStamp:
            return GenerationStamp(token=None)

        def source_key(self) -> str:
            return "failing-slow-reader"

        def node_subjects(self, *args, **kwargs):
            started.set()
            assert release.wait(timeout=5), "test deadlocked waiting for release"
            raise EngineInputError("boom", code="request_invalid", status=400)

        def node_arcs_many(self, *args, **kwargs):
            raise AssertionError("node_arcs_many must not be reached after node_subjects raises")

    errors: list[BaseException] = []

    def worker():
        try:
            memo.get_or_derive(identity, _FailingSlowReader())
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=contextvars.copy_context().run, args=(worker,))
    t1.start()
    assert started.wait(timeout=5)
    t2 = threading.Thread(target=contextvars.copy_context().run, args=(worker,))
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert len(errors) == 2
    assert all(isinstance(exc, EngineInputError) for exc in errors)


def test_same_shape_and_slots_share_a_key_across_different_anchors():
    kenya = _identity(entities={"observationAbout": ["country/KEN"]})
    ghana = _identity(entities={"observationAbout": ["country/GHA"]})

    assert _population_key(kenya) == _population_key(ghana)

    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    graph = kenya_reader()

    memo.get_or_derive(kenya, graph)
    calls_after_first = _graph_calls(graph)
    memo.get_or_derive(ghana, graph)

    assert _graph_calls(graph) == calls_after_first, "a different anchor must still hit"


def test_plans_differing_only_in_party_totals_derive_one_population():
    query = _identity().model_dump(mode="json", exclude_none=True)
    kept, left_out = (
        DefinitionPlan(
            query=MemberQuery(query),
            family=None,
            composite_datasets=frozenset(),
            party_totals_left_out=left,
        )
        for left in (False, True)
    )
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    graph = kenya_reader()

    first = memo.get_or_derive(BaseIdentity.model_validate(kept.query.document), graph)
    calls_after_first = _graph_calls(graph)
    second = memo.get_or_derive(BaseIdentity.model_validate(left_out.query.document), graph)

    assert second == first
    assert _graph_calls(graph) == calls_after_first


def test_a_different_slot_binding_is_a_different_key():
    unbound = _identity()
    bound = BaseIdentity(
        shape=_NON_INDEX_SHAPE,
        slots=[IdentitySlot(property="gender", binding=IdentityBindingValue(ref="Male"))],
        entities={},
        requested_window=IdentityWindowAll(),
    )

    assert _population_key(unbound) != _population_key(bound)


@pytest.mark.parametrize(
    ("changed", "shared"), KEYED_ALIKE_CHANGES.values(), ids=KEYED_ALIKE_CHANGES
)
def test_the_bound_release_keys_the_population(changed: tuple[str, ...], shared: bool):
    identity = _identity()
    first = release_keyed_alike("rev-1")
    second = release_keyed_alike("rev-2", changed=changed)
    with bound_release(first):
        on_first = _population_key(identity)
        again = _population_key(identity)
    with bound_release(second):
        on_second = _population_key(identity)

    assert (on_first == on_second) is shared
    assert on_first == again


def _walk_table_catalogue(build_id: str) -> CatalogueSnapshot:
    ingestion = Ingestion(
        workflow_execution_id=current_release().manifest.import_execution_id,
        creation_timestamp="2026-12-02",
    )
    return dataclasses.replace(
        restrictive_catalogue(build_id=build_id),
        walk_pages=WalkPages(pages={}, ingestion=ingestion),
    )


@pytest.mark.parametrize("change", ["none", "import", "generation", "catalogue", "source"])
def test_a_population_serves_only_under_the_read_identity_it_was_derived_under(change: str):
    identity = _identity()
    generation = FakeGeneration(token="gen-a")
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, generation=generation)
    catalogue = _walk_table_catalogue("memo-walk")
    first = release_keyed_alike("rev-1")
    graph = _CountingReader(kenya_reader(), generation=generation)
    with bound_release(first), bound_catalogue(catalogue):
        memo.get_or_derive(identity, graph)

    release = first
    match change:
        case "import":
            release = release_of_import("import-next")
            assert release.content_key == first.content_key
        case "generation":
            generation.advance("gen-b")
        case "catalogue":
            catalogue = _walk_table_catalogue("memo-walk-next")
        case "source":
            graph = _CountingReader(
                FakeMemberArcReader(arcs=KENYA_LIFE_EXPECTANCY_ARCS, source_key="other"),
                generation=generation,
            )
    before = graph.node_subjects_calls
    with bound_release(release), bound_catalogue(catalogue):
        memo.get_or_derive(identity, graph)

    assert (graph.node_subjects_calls > before) is (change != "none")


def test_disabled_memo_derives_every_time_with_no_bookkeeping():
    memo = OptionsPopulationMemo(enabled=False)
    graph = kenya_reader()
    identity = _identity()

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)
    memo.get_or_derive(identity, graph)

    assert _graph_calls(graph) > calls_after_first, "a disabled memo must never cache a hit"


def test_max_entries_below_one_raises():
    with pytest.raises(ValueError, match="max_entries"):
        OptionsPopulationMemo(enabled=True, max_entries=0)


def test_max_entries_evicts_the_least_recently_used_key():
    memo = OptionsPopulationMemo(enabled=True, max_entries=1)
    graph = kenya_reader()
    slot_a = IdentitySlot(property="gender", binding=IdentityBindingUnbound())
    identity_a = BaseIdentity(
        shape=_NON_INDEX_SHAPE, slots=[slot_a], entities={}, requested_window=IdentityWindowAll()
    )
    identity_b = BaseIdentity(
        shape=_NON_INDEX_SHAPE,
        slots=[IdentitySlot(property="gender", binding=IdentityBindingValue(ref="Male"))],
        entities={},
        requested_window=IdentityWindowAll(),
    )

    memo.get_or_derive(identity_a, graph)
    memo.get_or_derive(identity_b, graph)  # evicts identity_a's entry (max_entries=1)
    calls_before_repeat = _graph_calls(graph)
    memo.get_or_derive(identity_a, graph)

    assert _graph_calls(graph) > calls_before_repeat, "identity_a's entry must have been evicted"


def test_two_memos_over_different_readers_never_share_a_population():
    identity = _identity(entities={"observationAbout": ["country/KEN"]})
    req = OptionsRequest(identity=identity, **{"for": OptionsFor(role="observationAbout")})
    graph = FakeGraph(nodes={"country/KEN": {"label": "Kenya", "type": "Country"}})

    reader_a = kenya_reader()
    memo_a = OptionsPopulationMemo(enabled=True, max_entries=10)
    reader_b = FakeMemberArcReader(
        arcs={
            "LifeExpectancy_Person_Alt": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("lifeExpectancy",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            }
        }
    )
    memo_b = OptionsPopulationMemo(enabled=True, max_entries=10)

    target_a = resolve_options_target(
        req, graph=graph, materialise_graph=reader_a, population_memo=memo_a
    )
    target_b = resolve_options_target(
        req, graph=graph, materialise_graph=reader_b, population_memo=memo_b
    )

    assert target_a.population.stat_var_dcids == ("LifeExpectancy_Person",)
    assert target_b.population.stat_var_dcids == ("LifeExpectancy_Person_Alt",)

    class _PoisonedReader:
        def node_subjects(self, *args, **kwargs):
            raise AssertionError("must not be called again: this key is already cached")

        def node_arcs_many(self, *args, **kwargs):
            raise AssertionError("must not be called again: this key is already cached")

        # The memo keys on the reader's backends and stamp, so it names the fake readers'.
        def source_key(self) -> str:
            return "fake"

        def generation_stamp(self) -> GenerationStamp:
            return GenerationStamp(token=None)

    repeat_a = resolve_options_target(
        req, graph=graph, materialise_graph=_PoisonedReader(), population_memo=memo_a
    )
    repeat_b = resolve_options_target(
        req, graph=graph, materialise_graph=_PoisonedReader(), population_memo=memo_b
    )
    assert repeat_a.population.stat_var_dcids == target_a.population.stat_var_dcids
    assert repeat_b.population.stat_var_dcids == target_b.population.stat_var_dcids


def test_a_repeat_call_under_the_same_token_is_a_hit():
    generation = FakeGeneration(token="gen-a")
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, generation=generation)
    graph = kenya_reader()
    identity = _identity()

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)
    memo.get_or_derive(identity, graph)

    assert _graph_calls(graph) == calls_after_first, "the same token must serve a hit"


def test_advancing_the_token_is_a_miss_for_an_identical_key():
    generation = FakeGeneration(token="gen-a")
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, generation=generation)
    graph = kenya_reader()
    identity = _identity()

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)

    generation.advance("gen-b")
    memo.get_or_derive(identity, graph)
    assert _graph_calls(graph) > calls_after_first, "a token change must re-derive"


def test_unknown_and_known_never_share_an_entry():
    generation = FakeGeneration()  # starts unknown
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, generation=generation)
    graph = kenya_reader()
    identity = _identity()

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)

    generation.advance("gen-a")  # unknown -> known, not itself a token "change"
    memo.get_or_derive(identity, graph)
    assert _graph_calls(graph) > calls_after_first, (
        "unknown and a known token must never share the identical key"
    )


def test_a_post_flip_caller_never_joins_a_pre_flip_in_flight_derivation():
    generation = FakeGeneration(token="gen-a")
    memo = OptionsPopulationMemo(enabled=True, max_entries=10, generation=generation)
    identity = _identity()
    owner_reader = _CountingReader(kenya_reader(), block_first=True, generation=generation)

    owner_thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: memo.get_or_derive(identity, owner_reader),),
    )
    owner_thread.start()
    assert owner_reader.started.wait(timeout=5), "owner never reached the fake reader"

    generation.advance("gen-b")
    follower_reader = _CountingReader(kenya_reader(), generation=generation)
    # This caller must not park behind the pre-flip owner.
    result = memo.get_or_derive(identity, follower_reader, deadline=time.monotonic() + 5)
    assert result.stat_var_dcids == ("LifeExpectancy_Person",)

    owner_reader.release.set()
    owner_thread.join(timeout=5)


def test_stats_counts_hits_misses_evictions_and_entries():
    memo = OptionsPopulationMemo(enabled=True, max_entries=1)
    identity_a = BaseIdentity(
        shape=_NON_INDEX_SHAPE,
        slots=[IdentitySlot(property="gender", binding=IdentityBindingUnbound())],
        entities={},
        requested_window=IdentityWindowAll(),
    )
    identity_b = BaseIdentity(
        shape=_NON_INDEX_SHAPE,
        slots=[IdentitySlot(property="gender", binding=IdentityBindingValue(ref="Male"))],
        entities={},
        requested_window=IdentityWindowAll(),
    )

    memo.get_or_derive(identity_a, kenya_reader())  # miss
    memo.get_or_derive(identity_a, kenya_reader())  # hit
    memo.get_or_derive(identity_b, kenya_reader())  # miss, evicts identity_a's entry

    assert memo.stats() == {"hits": 1, "misses": 2, "evictions": 1, "entries": 1}


def test_clear_drops_every_stored_entry():
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)
    graph = kenya_reader()
    identity = _identity()

    memo.get_or_derive(identity, graph)
    calls_after_first = _graph_calls(graph)

    memo.clear()
    memo.get_or_derive(identity, graph)
    assert _graph_calls(graph) > calls_after_first, "a cleared memo must re-derive on the next call"


@pytest.mark.parametrize("first_bound", [True, False], ids=["bound-first", "unbound-first"])
def test_an_identity_posted_with_or_without_its_pins_derives_one_population(first_bound: bool):
    bound = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)
    unbound = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)
    for slot in unbound["slots"]:
        if slot["property"] in ("crsTypeOfFlow", AID_TYPE):
            slot["binding"] = {"state": "unbound"}
    unbound["entities"] = bound["entities"] = {}
    posted = [bound, unbound] if first_bound else [unbound, bound]
    memo = OptionsPopulationMemo(enabled=True, max_entries=10)

    targets = [
        resolve_options_target(
            OptionsRequest(
                identity=BaseIdentity.model_validate(document),
                **{"for": OptionsFor(role="destination")},
            ),
            graph=FakeGraph(),
            materialise_graph=FakeMemberArcReader(arcs={}),
            population_memo=memo,
        )
        for document in posted
    ]

    first, second = (target.population for target in targets)
    assert first is second
    assert len(first.stat_var_dcids) == IMPUTED_MEMBER_COUNT
    assert memo.stats()["misses"] == 1
