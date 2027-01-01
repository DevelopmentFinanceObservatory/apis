"""pg8000 1.31.5 encodes a dict as JSON but a bare list as a PostgreSQL array, so the store
serialises lists itself.
"""

from __future__ import annotations

import json

import pytest
from pg8000.converters import PY_TYPES, make_param

from dfo_apis.presentation.store.revisions import next_composition_blocks


def _encoded_as_json(value: object) -> object:
    return json.loads(make_param(PY_TYPES, value))


def test_series_coordinates_write_param_encodes_as_valid_json():
    coordinates = [{"id": "srs_abc", "coordinates": {"stat_var": "dcid:X"}}]
    param = json.dumps([dict(entry) for entry in coordinates])

    assert _encoded_as_json(param) == coordinates


def test_composition_blocks_write_param_encodes_as_valid_json():
    blocks = next_composition_blocks([], component_id="cmp_1", revision=1)
    param = json.dumps(blocks)

    assert _encoded_as_json(param) == blocks


def test_a_bare_list_param_does_not_encode_as_json():
    coordinates = [{"id": "srs_abc"}]

    encoded = make_param(PY_TYPES, coordinates)

    with pytest.raises(json.JSONDecodeError):
        json.loads(encoded)
