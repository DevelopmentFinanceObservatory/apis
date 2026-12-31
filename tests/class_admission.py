"""The class admission `create_app` installs, for tests that call a `/v2` route's app or its parts
without it."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from dfo_apis.datasets.admission import classes
from dfo_apis.datasets.admission.classes import (
    ClassAdmission,
    WorkClass,
    build_class_executors,
    using_classes,
)
from dfo_apis.datasets.admission.ledger import Tier


@contextmanager
def class_admission(*, build_seats: int = 4) -> Generator[ClassAdmission]:
    """Bind an admission with every seat free in the block, as an instance of `build_seats`
    vCPUs has it, and stop its executors after it."""
    with patch.object(classes, "instance_vcpus", return_value=build_seats):
        admission = ClassAdmission(build_class_executors())
    try:
        with using_classes(admission):
            yield admission
    finally:
        for executor in admission.executors.values():
            executor.executor.shutdown(wait=False, cancel_futures=True)


@contextmanager
def every_seat_taken(admission: ClassAdmission, work: WorkClass) -> Generator[None]:
    """Hold each free seat of `work` in the block."""
    with ExitStack() as held:
        taken = 0
        while (seat := admission.take(work, Tier.FIRST_PARTY)) is not None:
            held.callback(seat.release)
            taken += 1
        assert taken
        yield
