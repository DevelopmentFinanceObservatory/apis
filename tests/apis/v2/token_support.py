"""A disposable website signer for `/v2` access tests."""

import json
import time
from collections.abc import Callable
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from dfo_apis.v2.access import TokenKeys, TokenSettings

ISSUER = "https://website.test"
KID = "test-key"
AUDIENCE = "api.developmentfinance.org"
JTI = "AAAAAAAAAAAAAAAAAAAAAA"
GUEST = "guest_" + "a" * 26
ADDRESS = "ip:" + "a" * 32


def claims(**overrides: object) -> dict[str, object]:
    now = int(time.time())
    return {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": now + 600,
        "sub": "website-user",
        "tier": "user",
        "scope": "builds components",
        "jti": JTI,
        **overrides,
    }


def jwks(path: Path, key: ec.EllipticCurvePrivateKey, kid: str = KID) -> None:
    public = jwt.algorithms.ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    assert isinstance(public, dict)
    path.write_text(json.dumps({"keys": [{**public, "kid": kid}]}), encoding="utf-8")


def install_signer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., dict[str, str]]:
    key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "visitor-keys.json"
    jwks(path, key)
    settings = TokenSettings(issuer=ISSUER, audience=AUDIENCE, keys_file=str(path))
    keys = TokenKeys(settings.keys_file)
    monkeypatch.setattr("dfo_apis.v2.callers.token_verifier", lambda: (keys, settings))

    def headers(**overrides: object) -> dict[str, str]:
        token = jwt.encode(claims(**overrides), key, algorithm="ES256", headers={"kid": KID})
        return {"Authorization": f"Bearer {token}"}

    return headers
