"""A partial availability listing or failed node check cannot enter the bank."""

from unittest.mock import patch

import pytest

from dfo_apis.search.eval.run.bank import Bank, BankError, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.materialise.reads import default_presence
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.data_tools.materialise._scope_availability import ScopeAvailability


@pytest.mark.parametrize(
    ("target", "error", "reason"),
    [
        ("listing", TimeoutError(), "incomplete place listing"),
        ("node", GraphDeadlineExceededError("late"), "incomplete place node check"),
    ],
)
def test_incomplete_probe_blocks_recording(tmp_path, target, error, reason):
    recording = Bank(tmp_path / "scopes.gz", recording=True)
    availability = ScopeAvailability(data=[("A", "a")])
    with (
        data_reads(recording),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="test")
        ) as client,
    ):
        failure = (
            patch.object(availability, "availability_values", side_effect=error)
            if target == "listing"
            else patch.object(client, "node_arcs_many", side_effect=error)
        )
        with failure, pytest.raises(BankError, match=reason):
            default_presence.read_default_presence(
                graph=client, availability=availability, stat_vars=["A"], consulted=[]
            )
    with pytest.raises(BankError, match=reason):
        recording.save()
    assert not recording.path.exists()


def test_another_cases_active_probe_cannot_extend_the_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started = Event()
    release = Event()
    availability = ScopeAvailability(data=[("A", "a"), ("B", "b")])
    read = availability.availability_values

    def listed(**kwargs):
        if kwargs["variables"] == ["B"]:
            started.set()
            assert release.wait(10)
        return read(**kwargs)

    def nodes(dcids, **kwargs):
        return {key: {} for key in dcids}

    with (
        data_reads(Bank(tmp_path / "scopes.gz", recording=True)),
        patch.object(default_presence, "MAX_COLD_READS_PER_REQUEST", 1),
        patch.object(availability, "availability_values", side_effect=listed),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="test")
        ) as client,
        patch.object(client, "node_arcs_many", side_effect=nodes),
        patch.object(default_presence, "earth_countries", return_value=("country/GBR",)),
        patch.object(client, "entities_with_data_by_variable", return_value={"B": ["country/GBR"]}),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def probe(variables):
            return default_presence.read_default_presence(
                graph=client, availability=availability, stat_vars=variables, consulted=[]
            )

        other = pool.submit(probe, ["B"])
        try:
            assert started.wait(5)
            result = probe(["A", "B"])
            assert result.scope("A").places == ("a",)
            assert result.scope("B").places == ("country/GBR",)
        finally:
            release.set()
        assert other.result().scope("B").places == ("b",)
        assert availability.reads.count(("B",)) == 1
