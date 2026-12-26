"""Saved-frame timing includes v1 definitions retained by v2."""

import json
from types import SimpleNamespace

from dfo_apis.stores.database.saved_frames import SavedFrame
from dfo_apis.v2 import frame_timing


def test_a_v1_definition_keeps_its_recorded_window(monkeypatch):
    dataset, version = "spec_" + "a" * 32, "cv_" + "b" * 32
    saved = SavedFrame(dataset, version, frozenset({version}))
    window = {"kind": "range", "from": 2010, "to": 2020}
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": "dcid:Amount_ODA"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "range", "start_year": 2010, "end_year": 2020},
    }
    row = SimpleNamespace(dataset=dataset, inputs={}, period=None, growth_from={})
    definition = SimpleNamespace(
        identity_version="spec1", identity_bytes=json.dumps(identity), identity=identity
    )
    monkeypatch.setattr(frame_timing, "recorded_inputs", lambda _tx, _saved: {version: row})
    monkeypatch.setattr(
        frame_timing, "read_stored_definitions", lambda _tx, _ids: ([], {dataset: definition})
    )
    assert frame_timing.frame_timing(None, saved) == {"periods": [], "window": window}


def test_an_unknown_definition_version_is_not_used(monkeypatch):
    import pytest

    from dfo_apis.v2.problems import ProblemError

    dataset, version = "spec_" + "a" * 32, "cv_" + "b" * 32
    saved = SavedFrame(dataset, version, frozenset({version}))
    row = SimpleNamespace(dataset=dataset, inputs={}, period=None, growth_from={})
    definition = SimpleNamespace(identity_version="3", identity_bytes='{"window": {"kind": "all"}}')
    monkeypatch.setattr(frame_timing, "recorded_inputs", lambda _tx, _saved: {version: row})
    monkeypatch.setattr(
        frame_timing, "read_stored_definitions", lambda _tx, _ids: ([], {dataset: definition})
    )
    with pytest.raises(ProblemError) as error:
        frame_timing.frame_timing(None, saved)
    assert error.value.code == "version_unknown"
