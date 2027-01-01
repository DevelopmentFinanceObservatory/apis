"""`dataset/Ledger`, whose series two member provenances hold, as a register filed by publisher
does, and `dataset/Solo`, with one member. `provenance/Plain` is a plain table.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    AbsentObservation,
    DatasetDeclaration,
    IndexStamp,
)

LEDGER = "dataset/Ledger"
NORTH = "provenance/LedgerNorth"
SOUTH = "provenance/LedgerSouth"
SOLO = "dataset/Solo"
SOLO_MEMBER = "provenance/SoloMember"
PLAIN = "provenance/Plain"
MEMBERS = (NORTH, SOUTH, SOLO_MEMBER)


def _declaration(
    dataset: str,
    *,
    rank: int,
    absent_observation: AbsentObservation = "unknown",
    reporters: bool = False,
) -> DatasetDeclaration:
    return DatasetDeclaration(
        id=dataset,
        label=dataset.rsplit("/", 1)[-1],
        description=f"The test dataset {dataset}.",
        opt_in=False,
        absent_observation=absent_observation,
        account="provider",
        rank=rank,
        members_report_overlapping_accounts=reporters,
    )


def ledger_index(
    ledger_members: tuple[str, ...] = (NORTH, SOUTH),
    *,
    absent_observation: AbsentObservation = "unknown",
    reporters: bool = True,
) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fixture.example.org",
            code_counts={},
            statvar_shape_counts={},
            content_hash="sha256:ledger",
        ),
        declarations=(),
        codes=(),
        statvars=(),
        datasets=(
            _declaration(
                LEDGER, rank=0, absent_observation=absent_observation, reporters=reporters
            ),
            _declaration(SOLO, rank=1, absent_observation=absent_observation, reporters=reporters),
            _declaration(PLAIN, rank=2, absent_observation=absent_observation),
        ),
        dataset_members={LEDGER: ledger_members, SOLO: (SOLO_MEMBER,)},
    )


@contextmanager
def bound_ledger_index(ledger_members: tuple[str, ...] = (NORTH, SOUTH)) -> Iterator[CodeIndex]:
    release = current_release()
    index = ledger_index(ledger_members)
    with bound_release(replace(release, views=replace(release.views, code_index=index))):
        yield index
