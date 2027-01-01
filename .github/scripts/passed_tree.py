#!/usr/bin/env python3
"""Record that a tree passed CI (`record`), look such a record up (`lookup`), read test durations.

A record is an artifact anyone's run can upload, so `lookup` trusts only GitHub's OIDC token in it:
signed by GitHub, from this repository's ci.yml, on a push to or PR into the branch under test (a
run restores Actions caches, which a tree hash does not name), from a first attempt (so a late
re-run mints no record), with `sha` equal to `workflow_sha`, and naming a commit whose tree is the
tree under test. Its expiry is ignored and its age bounded by `iat`.

Anything unreadable or unverified gives passed=false and the suite runs. Durations artifacts are
untrusted too and decide only which shard runs a test.
"""

import base64
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

AUDIENCE = "ci-passed-tree"
ISSUER = "https://token.actions.githubusercontent.com"
JWKS_URL = f"{ISSUER}/.well-known/jwks"
WORKFLOW = ".github/workflows/ci.yml"
DURATIONS_ARTIFACT = "recorded-test-durations"
DURATIONS_FILES = (".test_durations", ".live_durations")
MAX_AGE_SECONDS = 7 * 24 * 3600
# A recording runner's clock may run ahead of this one's.
CLOCK_SKEW_SECONDS = 300
# The least weight a recorded test carries when the shards are split. A weight of zero, or of a file
# this checkout lacks, could leave a shard with no test, and pytest fails an empty one.
MIN_TEST_SECONDS = 0.001
# DER prefix of a SHA-256 DigestInfo (RFC 8017, section 9.2).
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


class Refused(Exception):
    """A record that does not vouch for the tree. The message names what failed."""


def _b64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def verified_claims(token: str, jwks: dict) -> dict:
    """Return the claims of an RS256 token one of `jwks` signed, or raise Refused.

    The whole PKCS #1 v1.5 encoding is rebuilt and compared, so no padding goes unread.
    """
    try:
        header_part, claims_part, signature_part = token.strip().split(".")
        header = json.loads(_b64url(header_part))
        signature = _b64url(signature_part)
        if header["alg"] != "RS256":
            raise Refused("algorithm")
        key = next(
            key for key in jwks["keys"] if key["kid"] == header["kid"] and key["kty"] == "RSA"
        )
        modulus = int.from_bytes(_b64url(key["n"]), "big")
        exponent = int.from_bytes(_b64url(key["e"]), "big")
    except StopIteration:
        raise Refused("signing key") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Refused("token format") from None
    size = (modulus.bit_length() + 7) // 8
    digest = hashlib.sha256(f"{header_part}.{claims_part}".encode()).digest()
    tail = b"\x00" + _SHA256_DIGEST_INFO + digest
    if len(signature) != size or size < len(tail) + 10:
        raise Refused("signature")
    expected = b"\x00\x01" + b"\xff" * (size - 2 - len(tail)) + tail
    if pow(int.from_bytes(signature, "big"), exponent, modulus).to_bytes(size, "big") != expected:
        raise Refused("signature")
    try:
        claims = json.loads(_b64url(claims_part))
    except ValueError:
        raise Refused("token format") from None
    if not isinstance(claims, dict):
        raise Refused("token format")
    return claims


def recorded_run(
    *,
    token: str,
    commit: bytes,
    tree: str,
    repo: str,
    repo_id: str,
    branch: str,
    jwks: dict,
    now: float,
) -> str:
    """Return the id of the run whose record vouches for `tree`, or raise Refused."""
    claims = verified_claims(token, jwks)
    sha = claims.get("sha")
    issued = claims.get("iat")
    event = claims.get("event_name")
    checks = {
        "issuer": claims.get("iss") == ISSUER,
        "audience": claims.get("aud") == AUDIENCE,
        "repository": str(claims.get("repository_id")) == str(repo_id),
        "workflow": str(claims.get("workflow_ref")).startswith(f"{repo}/{WORKFLOW}@"),
        "workflow commit": isinstance(sha, str) and claims.get("workflow_sha") == sha,
        "branch": (event, claims.get("ref")) == ("push", f"refs/heads/{branch}")
        or (event, claims.get("base_ref")) == ("pull_request", branch),
        "attempt": str(claims.get("run_attempt")) == "1",
        "age": isinstance(issued, int) and -CLOCK_SKEW_SECONDS <= now - issued <= MAX_AGE_SECONDS,
        "commit": hashlib.sha1(b"commit %d\x00" % len(commit) + commit).hexdigest() == sha,
        "tree": commit.split(b"\n", 1)[0] == b"tree " + tree.encode(),
    }
    failed = [name for name, held in checks.items() if not held]
    if failed:
        raise Refused(", ".join(failed))
    return str(claims.get("run_id"))


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def _gh(path: str) -> bytes:
    return subprocess.run(["gh", "api", path], check=True, capture_output=True, timeout=60).stdout


def _fetch_json(request: str | urllib.request.Request) -> dict:
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _emit(line: str) -> None:
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a") as handle:
            handle.write(line + "\n")
    else:
        print(line)


def _head_tree() -> str:
    return _git("rev-parse", "--verify", "HEAD^{tree}").decode().strip()


def lookup() -> int:
    repo, repo_id = os.environ["REPO"], os.environ["REPO_ID"]
    branch = os.environ["BRANCH"]
    attempt = os.environ["RUN_ATTEMPT"]
    tree = _head_tree()
    _emit(f"tree={tree}")
    if os.environ.get("SEARCH_BANK_SHA256"):
        print("::notice::The approved Search bank is external to this tree. Running the suite.")
        _emit("passed=false")
        return 0
    if attempt != "1":
        print(f"::notice::run attempt {attempt}: running the suite on tree {tree}.")
        _emit("passed=false")
        return 0

    name = f"{AUDIENCE}-{tree}"
    try:
        listing = json.loads(_gh(f"repos/{repo}/actions/artifacts?name={name}&per_page=100"))
        artifacts = [item for item in listing["artifacts"] if item["expired"] is False]
        jwks = _fetch_json(JWKS_URL) if artifacts else {}
    except Exception as error:
        print(f"::warning::could not look for {name} ({type(error).__name__}); running the suite.")
        _emit("passed=false")
        return 0

    for artifact in artifacts:
        try:
            archive = zipfile.ZipFile(
                io.BytesIO(_gh(f"repos/{repo}/actions/artifacts/{artifact['id']}/zip"))
            )
            run = recorded_run(
                token=archive.read("token").decode(),
                commit=archive.read("commit"),
                tree=tree,
                repo=repo,
                repo_id=repo_id,
                branch=branch,
                jwks=jwks,
                now=time.time(),
            )
        except Refused as refusal:
            print(f"::warning::artifact {artifact['id']} named {name} is refused: {refusal}.")
        # An artifact holds whatever the run that uploaded it chose to put there.
        except Exception as error:
            print(f"::warning::could not read artifact {artifact['id']} ({type(error).__name__}).")
        else:
            print(f"tree={tree} passed in run {run}; skipping the suite.")
            _emit(f"run={run}")
            _emit("passed=true")
            summary = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary:
                url = f"https://github.com/{repo}/actions/runs/{run}"
                with open(summary, "a") as handle:
                    handle.write(
                        f"The tree `{tree}` passed lint, test, docker and the install jobs in "
                        f"[run {run}]({url}), so this run skips them.\n\n"
                        '"Re-run all jobs" runs them on this commit.\n'
                    )
            return 0

    print(f"tree={tree} has no record; running the suite.")
    _emit("passed=false")
    return 0


def _checked_durations(content: bytes) -> dict[str, float]:
    recorded = json.loads(content)
    if not isinstance(recorded, dict) or not all(
        type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
        for seconds in recorded.values()
    ):
        raise ValueError("not a map of test ids to seconds")
    return {
        test: max(seconds, MIN_TEST_SECONDS)
        for test, seconds in recorded.items()
        if (path := Path(test.split("::", 1)[0])).match("test_*.py") and path.is_file()
    }


def durations() -> int:
    repo, repo_id = os.environ["REPO"], os.environ["REPO_ID"]
    files: dict[str, dict[str, float]] = {name: {} for name in DURATIONS_FILES}
    try:
        listing = json.loads(
            _gh(f"repos/{repo}/actions/artifacts?name={DURATIONS_ARTIFACT}&per_page=100")
        )
        own = [
            item
            for item in listing["artifacts"]
            if item["expired"] is False
            and str(item["workflow_run"]["head_repository_id"]) == str(repo_id)
        ]
        if own:
            newest = max(own, key=lambda item: item["created_at"])
            archive = zipfile.ZipFile(
                io.BytesIO(_gh(f"repos/{repo}/actions/artifacts/{newest['id']}/zip"))
            )
            files = {name: _checked_durations(archive.read(name)) for name in DURATIONS_FILES}
            print(f"splitting by the durations of run {newest['workflow_run']['id']}.")
        else:
            print("no recorded durations; splitting without them.")
    # An artifact holds whatever the run that uploaded it chose to put there.
    except Exception as error:
        print(
            f"::warning::could not read recorded durations ({type(error).__name__}); "
            "splitting without them."
        )
    for name, recorded in files.items():
        Path(name).write_text(json.dumps(recorded))
    return 0


def record(directory: Path) -> int:
    request = urllib.request.Request(
        f"{os.environ['ACTIONS_ID_TOKEN_REQUEST_URL']}&audience={AUDIENCE}",
        headers={"Authorization": f"bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"},
    )
    token = _fetch_json(request)["value"]
    directory.mkdir(parents=True)
    (directory / "token").write_text(token)
    (directory / "commit").write_bytes(_git("cat-file", "commit", "HEAD"))
    _emit(f"name={AUDIENCE}-{_head_tree()}")
    return 0


def main(argv: list[str]) -> int:
    match argv:
        case ["lookup"]:
            return lookup()
        case ["durations"]:
            return durations()
        case ["record", directory]:
            return record(Path(directory))
    print("usage: passed_tree.py lookup | durations | record <dir>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
