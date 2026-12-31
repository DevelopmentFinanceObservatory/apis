"""The write token of a share: its form, its digest, and the request it keys."""

from __future__ import annotations

import hashlib

import pytest

from dfo_data_tools.assembler.core.write_token import (
    SHARE_WRITE_TOKEN_PREFIX,
    CreateRequestInvalid,
    mint_write_token,
    request_digest,
    require_client_write_token,
    write_token_digest,
    write_token_matches,
)

_TOKEN = "shw_" + "Ab3-_" * 4 + "Zz"


# -- the token a client sends -------------------------------------------------


@pytest.mark.parametrize(
    "token",
    [
        "shw_short",
        "cpw_" + "A" * 22,
        "shw_" + "A" * 21,
        "shw_" + "A" * 23,
        "shw_" + "A" * 21 + "+",
        "shw_" + "A" * 21 + "=",
        " shw_" + "A" * 22,
    ],
)
def test_a_malformed_client_token_is_refused_at_write_token(token):
    with pytest.raises(CreateRequestInvalid) as refused:
        require_client_write_token(token, prefix=SHARE_WRITE_TOKEN_PREFIX)

    assert refused.value.pointer == "/write_token"


def test_a_well_formed_client_token_is_returned():
    assert require_client_write_token(_TOKEN, prefix=SHARE_WRITE_TOKEN_PREFIX) == _TOKEN


def test_minted_tokens_differ_and_have_the_form_a_client_may_send():
    first, second = (mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX) for _ in range(2))

    assert first != second
    assert require_client_write_token(first, prefix=SHARE_WRITE_TOKEN_PREFIX) == first


# -- the digest the store keeps -----------------------------------------------


def test_a_token_matches_only_its_own_sha256_digest():
    digest = write_token_digest(_TOKEN)

    assert digest == hashlib.sha256(_TOKEN.encode()).digest()
    assert write_token_matches(presented=_TOKEN, stored_digest=digest)
    assert not write_token_matches(presented="shw_" + "x" * 22, stored_digest=digest)


@pytest.mark.parametrize(
    ("presented", "stored_digest"),
    [(None, write_token_digest(_TOKEN)), (_TOKEN, None), (None, None)],
    ids=["no-token", "no-digest", "neither"],
)
def test_a_missing_token_or_digest_never_matches(presented, stored_digest):
    assert not write_token_matches(presented=presented, stored_digest=stored_digest)


# -- the request a token keys -------------------------------------------------


def test_a_request_outside_i_json_is_refused_at_its_pointer():
    with pytest.raises(CreateRequestInvalid) as refused:
        request_digest({"a": 2**60}, pointer="/payload")

    assert refused.value.pointer == "/payload"


def test_a_request_digest_ignores_key_order():
    request = {"kind": "card", "cards": [{"component_id": "comp_a", "revision": 1}]}
    reordered = {"cards": [{"revision": 1, "component_id": "comp_a"}], "kind": "card"}

    assert request_digest(request, pointer="") == request_digest(reordered, pointer="")
    assert request_digest(request, pointer="") != request_digest(
        {**request, "kind": "canvas"}, pointer=""
    )
