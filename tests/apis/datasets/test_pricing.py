"""Every ledger ask comes from `dfo_apis.datasets.admission.pricing`: each price computed from its constants,
each verb classed, each refusal past a cap, and an AST check that no reservation in the
service takes an ask from anywhere else."""

from __future__ import annotations

import ast
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.verbs.join import JoinAmbiguousKeyError, run_join
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import (
    ByteLedger,
    CallerClass,
    CapacityOverCeiling,
    admitting_as,
)
from dfo_apis.datasets.admission.pricing import OperatorClass, PriceKind, RootRead, Step
from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.doors.computed import export_files as exports
from dfo_apis.datasets.doors.stored import files as files_door
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import (
    ARROW_FOLD_BYTES_PER_GROUP,
    ARROW_FOLD_BYTES_PER_ROW,
    FRAME1_DECODE_BYTES_PER_BYTE,
    STORED_RENDER_BASE_BYTES,
    STORED_RENDER_BYTES_PER_ROW,
    DatasetsBuildSettings,
)
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError

_MIB = 2**20
# The package that holds the ledger and most callers of it, and the maintenance modules that were
# part of it.
_SRC = Path(__file__).resolve().parents[3] / "src" / "dfo_apis" / "datasets"
_MAINTENANCE_SRC = _SRC.parent / "maintenance"


def _key(path: Path) -> str:
    """`path` relative to the Datasets package, or to `src/dfo_apis` for a maintenance module."""
    return path.relative_to(_SRC if path.is_relative_to(_SRC) else _SRC.parent).as_posix()


def _location(media_type: str, size_bytes: int = 1_000) -> StoredArtifactLocation:
    return StoredArtifactLocation(
        artifact_digest="sha256:" + "0" * 64,
        rendering_key="frame",
        rendering={"format": "frame"},
        media_type=media_type,
        size_bytes=size_bytes,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        stored_at=datetime(2026, 12, 1, tzinfo=UTC),
        tier="working",
        bucket="bucket",
        object_name="object",
    )


def _ledger() -> ByteLedger:
    return build_ledger(DatasetsBuildSettings.from_env())


# --- Prices from their constants -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("groups", "kept"),
    [
        pytest.param(40, 40, id="few-groups"),
        pytest.param(5_000, 600, id="many-groups-at-most-the-folded-rows"),
        pytest.param(None, 600, id="no-recorded-groups-one-a-folded-row"),
    ],
)
def test_a_render_is_priced_by_its_rows_and_groups_and_a_frame1_document_at_least_by_its_decode(
    groups: int | None, kept: int
) -> None:
    """A fold pays its share a row for the rows up to the fold ceiling and its share a group for
    the groups its records bound, at most one a folded row and one a folded row where they
    bound none."""
    canonical = pricing.render(
        _location(CANONICAL_FRAME_MEDIA_TYPE),
        rows=1_000,
        folds=True,
        fold_max_rows=600,
        ledger=None,
        groups=groups,
    )
    frame1 = pricing.render(
        _location(FRAME1_MEDIA_TYPE, size_bytes=4_000_000),
        rows=1_000,
        folds=False,
        fold_max_rows=0,
        ledger=None,
    )

    assert canonical == pricing.Price(
        STORED_RENDER_BASE_BYTES
        + 1_000 * STORED_RENDER_BYTES_PER_ROW
        + 600 * ARROW_FOLD_BYTES_PER_ROW
        + kept * ARROW_FOLD_BYTES_PER_GROUP,
        PriceKind.render,
    )
    assert frame1.bytes == STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * 4_000_000


@pytest.mark.parametrize(
    ("steps", "groups", "per_row"),
    [
        pytest.param([Step(Verb.SHARE_OF)], None, 2_130, id="row-growing"),
        pytest.param([Step(Verb.RANK, per_period=True)], None, 2_130, id="per-period-rank"),
        pytest.param([Step(Verb.FILTER), Step(Verb.COMPARE)], None, 2_130, id="mixed"),
        pytest.param([Step(Verb.AGGREGATE)], None, 825, id="reducer-unknown-groups"),
        pytest.param([Step(Verb.RANK)], 80_001, 825, id="reducer-many-groups"),
        pytest.param([Step(Verb.GROWTH)], 80_000, 504, id="reducer-few-groups"),
        pytest.param([], None, 0, id="no-verb"),
    ],
)
def test_an_analysis_run_is_priced_by_its_roots_and_its_verbs_class(
    steps: list[Step], groups: int | None, per_row: int
) -> None:
    """Base, each root's read, the root rows times the class's bytes a row: 2,130 for a tree
    with any row-growing verb, 825 for reducers, 504 for reducers over few groups."""
    roots = [
        RootRead(rows=100_000, held=7, groups=groups),
        RootRead(rows=50_000, held=11, groups=groups),
    ]

    price = pricing.analysis(roots=roots, steps=steps, max_join_rows=250_000, cap=None)

    assert price == pricing.Price(
        STORED_RENDER_BASE_BYTES + 7 + 11 + 150_000 * per_row, PriceKind.analysis
    )


@pytest.mark.parametrize(
    ("input_rows", "written"),
    [
        pytest.param((100_000, 10), 20, id="many-to-one-at-twice-the-one-side"),
        pytest.param((7_842, 116_880), 15_684, id="smaller-side-on-the-left"),
        pytest.param((300_000, 400_000), 250_000, id="many-to-many-at-the-cap"),
        pytest.param((None, 1_000), 2_000, id="one-side-bounds-it"),
        pytest.param((None, None), 250_000, id="unbounded-at-the-cap"),
        pytest.param((), 250_000, id="no-inputs-at-the-cap"),
    ],
)
def test_each_join_adds_twice_its_smaller_side_at_most_the_join_row_bound(
    input_rows: tuple[int | None, ...], written: int
) -> None:
    """A join writes two rows a matched key and matches each key once a side, so at most
    twice its smaller input's rows, up to `analysis_max_join_rows`."""
    roots = [RootRead(rows=10, held=0)]
    join = Step(Verb.JOIN, input_rows=input_rows)
    one = pricing.analysis_bytes(roots=roots, steps=[join], max_join_rows=250_000)
    two = pricing.analysis_bytes(roots=roots, steps=[join, join], max_join_rows=250_000)

    assert pricing.join_output_rows(join, max_join_rows=250_000) == written
    assert two - one == 1_750 * written


def test_the_engine_join_matches_each_key_once_a_side() -> None:
    """What `pricing.join_output_rows` rests on: the engine refuses a join whose key repeats on
    either side, here a donor's two recipients joined on the donor alone, and writes two rows
    a matched key, so a join writes at most twice its smaller side's rows."""

    def frame(stat_var: str, rows: list[tuple[str, str]]) -> Frame:
        return Frame.build(
            role_keys=["donor", "recipient"],
            rows=[
                {
                    "stat_var": stat_var,
                    "donor": donor,
                    "recipient": recipient,
                    "time_period": "2020",
                    "value": 1.0,
                }
                for donor, recipient in rows
            ],
        )

    many = frame("dcid:X", [("dcid:FRA", "dcid:KEN"), ("dcid:FRA", "dcid:TGO")])
    one = frame("dcid:Y", [("dcid:FRA", "dcid:KEN")])

    with pytest.raises(JoinAmbiguousKeyError):
        run_join(many, one, join_keys=("donor",))
    joined = run_join(many, one)
    assert joined.frame.num_rows == 2 * min(many.num_rows, one.num_rows)


def test_a_recorded_filter_and_join_prices_from_its_roots_rows() -> None:
    """A filter of each root joined on its roles, as an outside caller ran it on dev over
    116,880 and 7,842 recorded rows, writing 6,714 rows: its join is priced at twice the
    smaller side, which fits the outside cap, where the join row bound alone did not."""
    tree = {
        "op_spec": {"verb": "join", "parameters": {"join_keys": ["donor", "recipient"]}},
        "inputs": {
            side: {
                "op_spec": {"verb": "filter", "parameters": {"predicates": []}},
                "inputs": {"frame_ref": {"root": index}},
            }
            for index, side in enumerate(("frame_ref", "right_frame_ref"))
        },
    }
    rows = [116_880, 7_842]
    roots = [RootRead(rows=count, held=pricing.root_read_bytes(None, rows=count)) for count in rows]
    cap = _ledger().cap(CallerClass.outside)

    def price(steps: list[Step]) -> int:
        return pricing.analysis_bytes(roots=roots, steps=steps, max_join_rows=250_000)

    assert price(computing.tree_steps(tree, rows)) <= cap < price(computing.tree_steps(tree))
    assert price(computing.tree_steps(tree, rows)) - price(computing.tree_steps(tree)) == (
        1_750 * (2 * 7_842 - 250_000)
    )


def test_a_root_read_is_its_stored_render_or_a_frame1_decode() -> None:
    assert pricing.root_read_bytes(None, rows=1_000) == STORED_RENDER_BASE_BYTES + 160_000
    frame1 = _location(FRAME1_MEDIA_TYPE, size_bytes=10 * _MIB)
    assert pricing.root_read_bytes(frame1, rows=1_000) == STORED_RENDER_BASE_BYTES + 100 * _MIB


def test_recorded_groups_multiply_the_roles_and_stat_vars_but_not_the_years() -> None:
    dimensions = [("donor", 30), ("recipient", 150), ("years", 40)]

    assert pricing.recorded_groups(dimensions, stat_vars=3) == 30 * 150 * 3
    assert pricing.recorded_groups(dimensions, stat_vars=None) is None


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        pytest.param(lambda: pricing.build(480 * _MIB), (480 * _MIB, PriceKind.build), id="build"),
        pytest.param(
            lambda: pricing.party_totals_cut_build(480 * _MIB, rows=1_000, ledger=None),
            (480 * _MIB, PriceKind.build),
            id="party-totals-cut-under-the-build-charge",
        ),
        pytest.param(
            lambda: pricing.party_totals_cut_build(480 * _MIB, rows=2_000_000, ledger=None),
            (1_100 * 2_000_000, PriceKind.build),
            id="party-totals-cut-by-its-rows",
        ),
        pytest.param(
            lambda: pricing.xlsx_file(
                480 * _MIB, parquet_bytes=10 * _MIB, csv_bytes=20 * _MIB, ledger=None
            ),
            (480 * _MIB, PriceKind.build),
            id="xlsx-under-the-build-charge",
        ),
        pytest.param(
            lambda: pricing.xlsx_file(
                480 * _MIB, parquet_bytes=100 * _MIB, csv_bytes=200 * _MIB, ledger=None
            ),
            (3 * 300 * _MIB, PriceKind.build),
            id="xlsx-by-its-stored-bytes",
        ),
        pytest.param(
            lambda: pricing.export_shape(100 * _MIB, format="xlsx", bundle=True, ledger=None),
            (16 * _MIB + math.ceil(2.47 * 100 * _MIB), PriceKind.export_shape),
            id="export-shape",
        ),
        pytest.param(
            lambda: pricing.derived_render(
                format="csv", bundle=True, max_rows=250_000, ledger=None
            ),
            (1_283 * 250_000, PriceKind.derived_render),
            id="derived-render",
        ),
        pytest.param(
            lambda: pricing.observations(
                _location(CANONICAL_FRAME_MEDIA_TYPE), rows=1_000_000, series=40_000, ledger=None
            ),
            (128 * _MIB + 315 * 1_000_000 + 1_305 * 40_000, PriceKind.observations),
            id="observations",
        ),
        pytest.param(
            lambda: pricing.observations(
                _location(CANONICAL_FRAME_MEDIA_TYPE), rows=1_000, series=None, ledger=None
            ),
            (128 * _MIB + (315 + 1_305) * 1_000, PriceKind.observations),
            id="observations-of-unrecorded-series",
        ),
        pytest.param(
            lambda: pricing.publish(1_000_000, text_bytes_per_byte=2),
            (128 * _MIB + 7 * 1_000_000, PriceKind.publish),
            id="publish",
        ),
        pytest.param(
            lambda: pricing.stat_var_read(
                _location(CANONICAL_FRAME_MEDIA_TYPE), rows=1_000, ledger=None
            ),
            (STORED_RENDER_BASE_BYTES + 160_000, PriceKind.stat_var_read),
            id="stat-var-read",
        ),
        pytest.param(
            lambda: pricing.stored_frame_compare(
                [
                    _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=5_000),
                    _location(FRAME1_MEDIA_TYPE, size_bytes=2_000),
                ],
                rows=1_000,
                ledger=None,
            ),
            # The canonical copy's read of 1,000 rows beside the frame1 copy's recorded bytes.
            (2 * STORED_RENDER_BASE_BYTES + 160_000 + 2_000, PriceKind.stored_read),
            id="stored-frame-compare",
        ),
        pytest.param(
            lambda: pricing.stored_frame_compare(
                [
                    _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=5_000),
                    _location(FRAME1_MEDIA_TYPE, size_bytes=50_000),
                ],
                rows=1_000,
                ledger=None,
            ),
            # The frame1 copy's decode beside the canonical copy's recorded bytes.
            (2 * STORED_RENDER_BASE_BYTES + 500_000 + 5_000, PriceKind.stored_read),
            id="stored-frame-compare-decoding-its-frame1-copy",
        ),
        pytest.param(
            lambda: pricing.serial(ByteLedger.single(300 * _MIB)),
            (300 * _MIB, PriceKind.serial),
            id="serial",
        ),
    ],
)
def test_each_price_is_its_formula_over_its_constants(price, expected) -> None:
    got = price()

    assert (got.bytes, got.kind) == expected


def test_observations_retain_their_points_and_series() -> None:
    assert pricing.observations_retained_bytes(points=1_000, series=10) == 112_000 + 8_820


# --- Verb classes --------------------------------------------------------------------------------


def test_every_engine_verb_is_classed() -> None:
    """A verb added to the engine fails here until `pricing.VERB_CLASSES` classes it."""
    assert set(pricing.VERB_CLASSES) == set(Verb)
    assert {verb for verb, cls in pricing.VERB_CLASSES.items() if cls is OperatorClass.reducer} == {
        Verb.AGGREGATE,
        Verb.GROWTH,
        Verb.RANK,
        Verb.FILTER,
    }


# --- Bounds and refusals -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("caller", "operator", "roots", "joins", "rows"),
    [
        (CallerClass.outside, OperatorClass.reducer, 1, 0, 817_569),
        (CallerClass.outside, OperatorClass.row_growing, 1, 0, 351_662),
        (CallerClass.outside, OperatorClass.row_growing, 2, 1, 174_416),
        (CallerClass.studio, OperatorClass.reducer, 1, 0, 1_328_551),
        (CallerClass.studio, OperatorClass.row_growing, 2, 0, 527_493),
    ],
)
def test_the_root_rows_a_class_fits(
    caller: CallerClass, operator: OperatorClass, roots: int, joins: int, rows: int
) -> None:
    """The most root rows a tree fits at the default caps, from the constants alone."""
    cap = _ledger().cap(caller)

    fitting = pricing.analysis_rows_fitting(
        cap, operator=operator, roots=roots, joins=joins, max_join_rows=250_000
    )

    assert fitting == rows
    # Each join over two even sides writes a row a root row, within the 250,000 bound here.
    per_row = 160 + (2_130 if operator is OperatorClass.row_growing else 825) + joins * 1_750
    fixed = STORED_RENDER_BASE_BYTES * (1 + roots)
    assert fixed + rows * per_row <= cap < fixed + (rows + 1) * per_row


@pytest.mark.parametrize(
    "priced",
    [
        pytest.param(
            lambda ledger: pricing.analysis(
                roots=[RootRead(rows=1_000_000, held=0)],
                steps=[Step(Verb.SHARE_OF)],
                max_join_rows=0,
                cap=pricing.class_cap(ledger),
            ),
            id="analysis",
        ),
        pytest.param(
            lambda ledger: pricing.export_shape(
                2**30, format="parquet", bundle=False, ledger=ledger
            ),
            id="export-shape",
        ),
        pytest.param(
            lambda ledger: pricing.derived_render(
                format="csv", bundle=False, max_rows=10_000_000, ledger=ledger
            ),
            id="derived-render",
        ),
        pytest.param(
            lambda ledger: pricing.party_totals_cut_build(
                480 * _MIB, rows=2_000_000, ledger=ledger
            ),
            id="party-totals-cut-build",
        ),
        pytest.param(
            lambda ledger: pricing.xlsx_file(
                480 * _MIB, parquet_bytes=1 << 30, csv_bytes=1 << 30, ledger=ledger
            ),
            id="xlsx-file",
        ),
        pytest.param(
            lambda ledger: pricing.observations(
                _location(CANONICAL_FRAME_MEDIA_TYPE), rows=10_000_000, series=1, ledger=ledger
            ),
            id="observations",
        ),
        pytest.param(
            lambda ledger: pricing.render(
                _location(CANONICAL_FRAME_MEDIA_TYPE),
                rows=10_000_000,
                folds=False,
                fold_max_rows=0,
                ledger=ledger,
            ),
            id="render",
        ),
        pytest.param(
            lambda ledger: pricing.stat_var_read(
                _location(CANONICAL_FRAME_MEDIA_TYPE), rows=10_000_000, ledger=ledger
            ),
            id="stat-var-read",
        ),
        pytest.param(
            lambda ledger: pricing.stored_frame_compare(
                [_location(CANONICAL_FRAME_MEDIA_TYPE)], rows=10_000_000, ledger=ledger
            ),
            id="stored-frame-compare",
        ),
        pytest.param(
            lambda ledger: pricing.facts_refill(
                [_location(CANONICAL_FRAME_MEDIA_TYPE)],
                rows=10_000_000,
                file_bytes=1_000,
                fold_max_rows=10_000_000,
                ledger=ledger,
            ),
            id="facts-refill",
        ),
    ],
)
@pytest.mark.parametrize("caller", [CallerClass.outside, CallerClass.background])
def test_a_price_past_its_class_cap_refuses_before_any_reservation(priced, caller) -> None:
    """Past the outside cap, which a background caller is held to as well, every price refuses
    `over_ceiling` as a capacity refusal, which a comparison lets propagate, and the ledger
    holds nothing."""
    ledger = _ledger()

    with admitting_as(caller), pytest.raises(CapacityOverCeiling) as refused:
        priced(ledger)

    assert refused.value.code == "over_ceiling"

    assert sum(ledger.held_by_class().values()) == 0


def test_a_fold_of_2_000_000_rows_to_100_groups_is_admitted_where_one_a_row_refuses() -> None:
    """On a ledger whose outside class may hold 1,920 MiB, a render folding a 2,000,000-row frame
    to the 100 groups its records bound fits, and the same render priced one group a row, as a
    version recording no counts is, refuses `over_ceiling` on its rows."""
    ledger = ByteLedger(
        budget_bytes=2_400 * _MIB,
        studio_reserve_bytes=480 * _MIB,
        background_cap_bytes=480 * _MIB,
        build_charge=480 * _MIB,
        flat_charge=480 * _MIB,
    )
    location = _location(CANONICAL_FRAME_MEDIA_TYPE)

    def render(groups: int | None) -> pricing.Price:
        return pricing.render(
            location,
            rows=2_000_000,
            folds=True,
            fold_max_rows=2_000_000,
            ledger=ledger,
            groups=groups,
        )

    with admitting_as(CallerClass.outside):
        admitted = render(100)
        with pytest.raises(CapacityOverCeiling) as refused:
            render(None)

    assert admitted.bytes <= ledger.cap(CallerClass.outside)
    assert (refused.value.ceiling_kind, refused.value.count) == ("rows", 2_000_000)
    assert refused.value.cap is not None and refused.value.cap < 2_000_000


@pytest.mark.parametrize(
    ("rows", "cap_past_render", "facts_fold", "sums"),
    [
        pytest.param(500, 0, True, False, id="fold-past-the-cap-prices-the-render-alone"),
        pytest.param(500, None, True, True, id="fold-within-the-cap-adds-it"),
        pytest.param(500, None, False, False, id="no-summed-read-prices-the-render-alone"),
        pytest.param(601, None, True, False, id="rows-past-the-fold-ceiling-price-it-alone"),
    ],
)
def test_a_render_takes_its_facts_fold_only_where_the_sum_fits_its_class_cap(
    rows: int, cap_past_render: int | None, facts_fold: bool, sums: bool
) -> None:
    """A render whose file's facts read its frame summed adds that read's fold, 600 bytes a
    folded row and 800 a group its records bound, where the sum fits its class's cap, and says
    so (`RenderAsk.sums_facts`). Past the cap, or with no summed read, it is priced alone, and
    so is a frame of more rows than the fold ceiling, whose fold would refuse them."""
    location = _location(CANONICAL_FRAME_MEDIA_TYPE)
    alone = pricing.render(location, rows=rows, folds=False, fold_max_rows=600, ledger=None)
    fold = min(rows, 600) * ARROW_FOLD_BYTES_PER_ROW + 40 * ARROW_FOLD_BYTES_PER_GROUP
    # The outside cap: the render alone and `cap_past_render` bytes more, else room for both.
    room = alone.bytes + (fold if cap_past_render is None else cap_past_render)
    ledger = ByteLedger(
        budget_bytes=room + _MIB,
        studio_reserve_bytes=_MIB,
        background_cap_bytes=room,
        build_charge=room,
        flat_charge=room,
    )

    with admitting_as(CallerClass.outside):
        ask = pricing.render_with_facts(
            location,
            rows=rows,
            folds=False,
            fold_max_rows=600,
            ledger=ledger,
            facts_fold=facts_fold,
            facts_groups=40,
        )

    assert ask.sums_facts is sums
    assert ask.price.bytes == alone.bytes + (fold if sums else 0)
    assert ask.price.kind is PriceKind.render


def test_a_background_render_whose_facts_fold_passes_its_own_cap_reserves_alone() -> None:
    """A background render that fits its own class's cap alone, and not with its facts' fold,
    is priced alone with the facts deferred, though the outside class's cap would hold both,
    so its reservation is granted: no render declines for its facts' fold."""
    location = _location(CANONICAL_FRAME_MEDIA_TYPE)
    alone = pricing.render(location, rows=600, folds=False, fold_max_rows=600, ledger=None)
    fold = 600 * ARROW_FOLD_BYTES_PER_ROW + 40 * ARROW_FOLD_BYTES_PER_GROUP
    background = alone.bytes + fold - 1
    ledger = ByteLedger(
        budget_bytes=4 * background,
        studio_reserve_bytes=_MIB,
        background_cap_bytes=background,
        build_charge=background,
        flat_charge=background,
    )
    assert ledger.cap(CallerClass.outside) > alone.bytes + fold

    with admitting_as(CallerClass.background):
        ask = pricing.render_with_facts(
            location,
            rows=600,
            folds=False,
            fold_max_rows=600,
            ledger=ledger,
            facts_fold=True,
            facts_groups=40,
        )
    reservation = ledger.try_reserve(ask.price.bytes, caller=CallerClass.background)

    assert (ask.sums_facts, ask.price.bytes) == (False, alone.bytes)
    assert reservation is not None
    reservation.release()


class _Unread:
    """An artifact store that fails any read, and copies an object server-side for a renewal."""

    def __init__(self) -> None:
        self.renewed: list[tuple[str, int]] = []

    def get(self, **_: object) -> bytes:
        pytest.fail("a refused read reached the artifact store")

    def renewing(self, *, within: timedelta) -> _Unread:
        return self

    def renew(self, digest: str, *, size_bytes: int, within: timedelta = timedelta(0)) -> object:
        self.renewed.append((digest, size_bytes))
        return SimpleNamespace(deduplicated=False)


def _unread_deps(ledger: object, store: _Unread) -> SimpleNamespace:
    settings = SimpleNamespace(materialise_wait_seconds=0)
    return SimpleNamespace(
        materialise_ledger=ledger, artifact_store=store, settings=settings, deadline=None
    )


def test_an_export_shape_read_past_its_class_cap_refuses_before_the_store_is_read() -> None:
    """An export's shape read of a 1 GiB file prices it past the outside cap and refuses
    `over_ceiling` (`bytes`) with the store unread and nothing held."""
    ledger = _ledger()
    location = _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=2**30)
    deps = _unread_deps(ledger, _Unread())
    request = SimpleNamespace(format="parquet", bundle=False)

    with pytest.raises(OverCeilingError) as refused:
        exports.stored_file_shape(location, request=request, current=deps, deps=deps)  # ty: ignore[invalid-argument-type]

    assert refused.value.ceiling_kind == "bytes"
    assert sum(ledger.held_by_class().values()) == 0


class _Untouched:
    """A ledger that fails when anything asks it for bytes or reads what it holds."""

    def __getattr__(self, name: str) -> object:
        pytest.fail(f"a renewal touched the ledger: {name}")


@pytest.mark.parametrize("size_bytes", [1_000, 2**30, 16 * 2**30])
@pytest.mark.parametrize("caller", [CallerClass.outside, CallerClass.background])
def test_a_file_renewal_of_any_size_copies_its_object_unread_and_reserves_nothing(
    size_bytes: int, caller: CallerClass
) -> None:
    """A file renewal copies its object server-side whatever its size, past every class's cap
    included: the store is never read and the ledger is never touched."""
    store = _Unread()
    location = _location(CANONICAL_FRAME_MEDIA_TYPE, size_bytes=size_bytes)

    with admitting_as(caller):
        renewed = files_door.renew(location, deps=_unread_deps(_Untouched(), store))  # ty: ignore[invalid-argument-type]

    assert renewed is True
    assert store.renewed == [(location.artifact_digest, size_bytes)]


# --- Every ask from pricing ----------------------------------------------------------------------

# The calls that ask the ledger for bytes, and where their ask sits: the keyword it is passed
# by, and its position when it can be passed positionally.
_ASKS: dict[str, tuple[str, int | None]] = {
    "bounded_materialise_slot": ("charge", None),
    "reserve": ("ask", 0),
    "try_reserve": ("ask", 0),
    # `analysis.Permit`, which the analysis door, a verification's reserve and maintenance
    # bind, a stored frame comparison's (`pricing.stored_frame_compare`) included.
    "permit": ("price", 0),
}


def _modules() -> list[tuple[Path, ast.Module]]:
    return [
        (path, ast.parse(path.read_text(), filename=str(path)))
        for path in sorted((*_SRC.rglob("*.py"), *_MAINTENANCE_SRC.rglob("*.py")))
    ]


def _name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _price_fields(modules: list[tuple[Path, ast.Module]]) -> set[str]:
    """The class fields in the service annotated `Price`, whose value only `pricing` builds
    (`test_only_pricing_builds_a_price`)."""
    return {
        node.target.id
        for _path, module in modules
        for cls in ast.walk(module)
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and ast.unparse(node.annotation).split(".")[-1] == "Price"
    }


def _price_returning(modules: list[tuple[Path, ast.Module]]) -> set[str]:
    """The functions in the service annotated to return a `Price`."""
    return {
        node.name
        for _path, module in modules
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.returns is not None
        and ast.unparse(node.returns).split(".")[-1] == "Price"
    }


class _Asks(ast.NodeVisitor):
    """Every ask in a module whose expression does not come from a price."""

    def __init__(
        self,
        path: Path,
        pricing_names: set[str],
        returning: set[str],
        fields: set[str] | None = None,
    ) -> None:
        self.path = path
        self.pricing_names = pricing_names
        self.returning = returning
        self.fields = fields or set()
        self.scopes: list[ast.AST] = []
        self.unpriced: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scopes.append(node)
        self.generic_visit(node)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.scopes.append(node)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_Call(self, node: ast.Call) -> None:
        where = _ASKS.get(_name(node.func) or "")
        ask: ast.expr | None = None
        if where is not None:
            keyword, position = where
            ask = next((kw.value for kw in node.keywords if kw.arg == keyword), None)
            if ask is None and position is not None and len(node.args) > position:
                ask = node.args[position]
        if ask is not None and not self._priced(ask):
            self.unpriced.append(f"{self.path.name}:{node.lineno}: {ast.unparse(node)}")
        self.generic_visit(node)

    def _priced(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "pricing"
            ):
                return True
            if isinstance(func, ast.Name) and func.id in {"max", "min"} and node.args:
                # The larger or smaller of prices, a generator of them included.
                return all(
                    self._priced(arg.elt if isinstance(arg, ast.GeneratorExp) else arg)
                    for arg in node.args
                )
            return _name(func) in self.pricing_names | self.returning
        if isinstance(node, ast.Attribute) and node.attr == "bytes":
            return self._priced(node.value)
        if isinstance(node, ast.Attribute) and node.attr in self.fields:
            return True
        if isinstance(node, ast.BinOp):
            # A priced value less anything is at most its price; any other operation is priced
            # only when both sides are.
            if isinstance(node.op, ast.Sub):
                return self._priced(node.left)
            return self._priced(node.left) and self._priced(node.right)
        if isinstance(node, ast.Name):
            # The name resolves to the innermost scope that binds it, past any scope that
            # declares it `nonlocal` or `global`.
            for scope in reversed(self.scopes):
                own = list(_own_nodes(scope))
                if any(
                    isinstance(stmt, ast.Nonlocal | ast.Global) and node.id in stmt.names
                    for stmt in own
                ):
                    continue
                if _parameter(scope, node.id) or any(
                    self._binds_price(child, node.id) is not None for child in own
                ):
                    return self._bound_to_price(scope, node.id)
            return False
        return False

    def _bound_to_price(self, scope: ast.AST, name: str) -> bool:
        """Whether `name` in `scope` is a parameter annotated `Price` or is assigned a price,
        and every other binding of it in `scope` binds a price too: a name rebound to anything
        else, or bound by a loop, a `with`, an unpacking or an import, is unpriced."""
        parameter = _parameter(scope, name)
        priced_parameter = (
            parameter is not None
            and parameter.annotation is not None
            and "Price" in ast.unparse(parameter.annotation)
        )
        bindings = [self._binds_price(node, name) for node in ast.walk(scope)]
        bound = [priced for priced in bindings if priced is not None]
        return (priced_parameter or bool(bound)) and all(bound)

    def _binds_price(self, node: ast.AST, name: str) -> bool | None:
        """Whether `node` binds `name` to a price: `None` when it does not bind `name`."""
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return node.value is not None and self._priced(node.value)
            if any(_binds(target, name) for target in targets):
                return False
            return None
        if isinstance(node, ast.AugAssign) and _binds(node.target, name):
            # `name -= x` keeps it within its price; any other operation needs `x` priced.
            return isinstance(node.op, ast.Sub) or (
                isinstance(node.op, ast.Add) and self._priced(node.value)
            )
        if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            return False if _binds(node.target, name) else None
        if isinstance(node, ast.withitem):
            bound = node.optional_vars
            return False if bound is not None and _binds(bound, name) else None
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = {(alias.asname or alias.name).split(".")[0] for alias in node.names}
            return False if name in names else None
        return None


def _parameter(scope: ast.AST, name: str) -> ast.arg | None:
    """The parameter of `scope` named `name`, if it has one."""
    arguments = getattr(scope, "args", None)
    if not isinstance(arguments, ast.arguments):
        return None
    every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    every += [arg for arg in (arguments.vararg, arguments.kwarg) if arg is not None]
    return next((argument for argument in every if argument.arg == name), None)


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes of `scope`'s own body, past none of the functions, lambdas or classes nested
    in it."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.ClassDef):
            pending.extend(ast.iter_child_nodes(node))


def _binds(target: ast.AST, name: str) -> bool:
    """Whether the assignment target `target` binds `name`, inside an unpacking included."""
    return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(target))


def test_every_ledger_ask_takes_its_bytes_from_a_price() -> None:
    """Every `bounded_materialise_slot`, `reserve`, `try_reserve` and `permit` call in the
    service asks bytes that come from a `pricing` call: a call into `pricing`, a function that
    returns a `Price`, a parameter or class field annotated `Price`, the larger or smaller of
    those, or a name bound to one of those, or their `.bytes`. `ledger.py`, which defines the calls, is the plumbing that holds what it is
    given."""
    modules = _modules()
    returning = _price_returning(modules)
    fields = _price_fields(modules)
    unpriced: list[str] = []
    for path, module in modules:
        if path == _SRC / "admission" / "ledger.py":
            continue
        pricing_names = {
            alias.asname or alias.name
            for node in ast.walk(module)
            if isinstance(node, ast.ImportFrom)
            and node.module == "dfo_apis.datasets.admission.pricing"
            for alias in node.names
        }
        visitor = _Asks(path, pricing_names, returning, fields)
        visitor.visit(module)
        unpriced.extend(visitor.unpriced)

    assert unpriced == []


def test_only_pricing_builds_a_price() -> None:
    built = [
        f"{_key(path)}:{node.lineno}"
        for path, module in _modules()
        if path.name != "pricing.py"
        for node in ast.walk(module)
        if isinstance(node, ast.Call) and _name(node.func) == "Price"
    ]

    assert built == []


# Where bytes may be handed over to a send (`pricing`, rule 7): the derived file door, whose
# response body outlives its render, and the ledger, which defines the hand-over.
_HANDS_OVER = {"doors/computed/derived.py": "hand_over_held", "admission/ledger.py": "hand_over"}


def _hand_overs(modules: list[tuple[Path, ast.Module]]) -> list[str]:
    """Each call of `hand_over_held` or `hand_over` in `modules` outside the one module each
    is allowed in (`_HANDS_OVER`)."""
    return [
        f"{_key(path)}:{node.lineno}: {ast.unparse(node)}"
        for path, module in modules
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and _name(node.func) in {"hand_over_held", "hand_over"}
        and _HANDS_OVER.get(_key(path)) != _name(node.func)
    ]


def test_only_the_derived_door_hands_bytes_over_to_a_send() -> None:
    """Bytes handed over to a send are held by no holder (`pricing`, rule 7), so only the
    derived file door hands a reservation over (`ledger.hand_over_held`), and only
    `hand_over_held` calls `Reservation.hand_over`."""
    assert _hand_overs(_modules()) == []


@pytest.mark.parametrize(
    ("where", "call"),
    [
        pytest.param(
            "doors/computed/publish.py", "hand_over_held(body, keep=0)", id="held-elsewhere"
        ),
        pytest.param(
            "doors/computed/derived.py", "held.hand_over(body, keep=0)", id="method-in-door"
        ),
        pytest.param("admission/ledger.py", "hand_over_held(body, keep=0)", id="held-in-ledger"),
    ],
)
def test_the_hand_over_check_catches_a_call_outside_its_module(where: str, call: str) -> None:
    module = ast.parse(f"def f(held, body):\n    {call}\n")

    assert len(_hand_overs([(_SRC / where, module)])) == 1


def test_only_pricing_and_config_compute_a_stored_render_s_bytes() -> None:
    """`config.stored_render_bytes` prices a render from a stored frame. A caller outside
    `pricing.py` and `config.py`, which defines it and derives the row bounds from it, would
    build a price of its own."""
    called = [
        f"{_key(path)}:{node.lineno}"
        for path, module in _modules()
        if path.name not in {"pricing.py", "config.py"}
        for node in ast.walk(module)
        if isinstance(node, ast.Call) and _name(node.func) == "stored_render_bytes"
    ]

    assert called == []


@pytest.mark.parametrize(
    ("body", "unpriced"),
    [
        pytest.param(
            "    with bounded_materialise_slot(ledger, charge=n, wait_seconds=0):\n"
            "        pass\n"
            "    permit(4)\n",
            2,
            id="bare-counts",
        ),
        pytest.param("    permit(price.bytes + n)\n", 1, id="priced-plus-unpriced"),
        pytest.param("    permit(n * price.bytes)\n", 1, id="unpriced-times-priced"),
        pytest.param("    permit(price.bytes - n)\n", 0, id="priced-less-anything"),
        pytest.param("    permit(price.bytes + price.bytes)\n", 0, id="priced-plus-priced"),
        pytest.param("    ledger.reserve(ask=n, caller=c)\n", 1, id="ask-by-keyword"),
        pytest.param("    permit(price=n)\n", 1, id="price-by-keyword"),
        pytest.param("    ledger.try_reserve(ask=price.bytes, caller=c)\n", 0, id="priced-keyword"),
        pytest.param(
            "    ask = price.bytes\n    ask = n\n    ledger.reserve(ask, caller=c)\n",
            1,
            id="rebound-to-unpriced",
        ),
        pytest.param("    price = n\n    permit(price.bytes)\n", 1, id="parameter-rebound"),
        pytest.param("    ask = price.bytes\n    ask *= n\n    permit(ask)\n", 1, id="aug-rebound"),
        pytest.param(
            "    ask = price.bytes\n    for ask in sizes:\n        permit(ask)\n",
            1,
            id="loop-rebound",
        ),
        pytest.param(
            "    ask = price.bytes\n    ask, other = n, n\n    permit(ask)\n",
            1,
            id="unpacked-rebound",
        ),
        pytest.param(
            "    ask = price.bytes\n    ask = price.bytes\n    permit(ask)\n",
            0,
            id="rebound-to-priced",
        ),
        pytest.param(
            "    ask = 0\n"
            "    def grow(read: Price):\n"
            "        nonlocal ask\n"
            "        permit(read.bytes + ask)\n"
            "        ask = read.bytes\n",
            1,
            id="nonlocal-bound-unpriced-outside",
        ),
        pytest.param(
            "    ask = 0\n"
            "    def grow(read: Price):\n"
            "        nonlocal ask\n"
            "        permit(read.bytes - ask)\n"
            "        ask = read.bytes\n",
            0,
            id="nonlocal-subtracted",
        ),
        pytest.param("    permit(read.price)\n", 0, id="price-field"),
        pytest.param("    permit(read.size)\n", 1, id="unpriced-field"),
        pytest.param(
            "    permit(max((read.price for read in reads), key=k))\n", 0, id="largest-of-prices"
        ),
        pytest.param("    permit(max(read.price, n))\n", 1, id="largest-of-price-and-count"),
    ],
)
def test_the_ask_check_catches_an_unpriced_ask(tmp_path: Path, body: str, unpriced: int) -> None:
    """The check above fails on an ask that is a bare count, an operation with an unpriced
    side other than a subtraction from a price, an ask passed by keyword, a field that holds
    no price, the larger of a price and a count, and a name rebound to an unpriced value, and
    passes each priced form."""
    module = ast.parse(f"def f(ledger, n: int, c, sizes, price: Price):\n{body}")
    visitor = _Asks(tmp_path / "probe.py", set(), set(), {"price"})
    visitor.visit(module)

    assert len(visitor.unpriced) == unpriced, visitor.unpriced
