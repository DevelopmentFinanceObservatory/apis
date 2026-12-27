"""Native evaluation seeds the corpus's exact resubmit identities into its test store."""

from types import SimpleNamespace

import pytest

from scripts.stage_eval_resubmits import require_disposable, seed
from search.eval.runner import build_request
from tests.eval.test_runner import _RESUBMIT, _case


def test_seed_registers_and_verifies_each_exact_identity():
    calls = []

    class Registry:
        def register_definition(self, **fields):
            calls.append(fields)

    class Reader:
        def read_definition(self, dataset_id):
            return SimpleNamespace(spec_id=dataset_id, identity_version="spec1")

    requests = {"case": build_request(_case(door="dataset_resubmit", resubmit=_RESUBMIT))}
    assert seed(requests, registry=Registry(), reader=Reader()) == 1
    assert len(calls) == 1
    assert calls[0]["schema_version"] == 1
    assert calls[0]["identity_definition"]["identity_version"] == "spec1"
    assert calls[0]["supplied_spec_id"].startswith("spec_")


def test_seed_refuses_an_unverified_registry_read():
    class Registry:
        def register_definition(self, **_):
            pass

    class Reader:
        def read_definition(self, _):
            return None

    requests = {"case": build_request(_case(door="dataset_resubmit", resubmit=_RESUBMIT))}
    with pytest.raises(RuntimeError, match="fixture verification"):
        seed(requests, registry=Registry(), reader=Reader())


def test_fixture_writer_refuses_any_nonlocal_or_unrecognised_database():
    require_disposable(host="127.0.0.1", database="datasets_head", instance=None)
    with pytest.raises(RuntimeError, match="disposable"):
        require_disposable(host="db.example", database="datasets_head", instance=None)
    with pytest.raises(RuntimeError, match="disposable"):
        require_disposable(host="127.0.0.1", database="production", instance=None)
    with pytest.raises(RuntimeError, match="disposable"):
        require_disposable(host="127.0.0.1", database="datasets_head", instance="cloud")
