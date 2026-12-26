"""Check that ci.yml skips its suite only for a tree with a verified record of passing.

`passed_tree.py` is loaded from `.github/scripts` and runs here against a throwaway Git
repository, with tokens signed by a test key standing in for GitHub's and its `gh` and
HTTP reads replaced. The workflow's wiring is read from the YAML, and the `test` job's
shell step runs under bash.
"""

import base64
import importlib.util
import io
import json
import os
import subprocess
import time
import urllib.parse
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / ".github" / "scripts" / "passed_tree.py"
_WORKFLOW = yaml.safe_load((_ROOT / ".github" / "workflows" / "ci.yml").read_text())
_JOBS = _WORKFLOW["jobs"]
_LOOKUP = "passed-tree"
_RECORD = "record-passed-tree"
# The jobs a record vouches for: every job but the lookup, the record itself, and the
# `ci` fan-in, which only reads the others' results (tests/ci/test_ci_workflow.py).
_SUITE = sorted(set(_JOBS) - {_LOOKUP, _RECORD, "ci"})
_REPO = "DevelopmentFinanceObservatory/apis"
_REPO_ID = "1401633649"
_BRANCH = "dev"
_KID = "test-key"

_spec = importlib.util.spec_from_file_location("passed_tree", _SCRIPT)
passed_tree: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(passed_tree)

_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _jwks(key: rsa.RSAPrivateKey = _KEY) -> dict:
    numbers = key.public_key().public_numbers()
    return {
        "keys": [
            {
                "kty": "RSA",
                "kid": _KID,
                "n": _b64url(numbers.n.to_bytes(256, "big")),
                "e": _b64url(numbers.e.to_bytes(3, "big")),
            }
        ]
    }


def _token(claims: dict, *, key: rsa.RSAPrivateKey = _KEY, alg: str = "RS256", kid: str = _KID):
    signed = f"{_b64url(json.dumps({'alg': alg, 'kid': kid}).encode())}.{_b64url(json.dumps(claims).encode())}"
    signature = key.sign(signed.encode(), padding.PKCS1v15(), hashes.SHA256())
    return f"{signed}.{_b64url(signature)}"


def _mispadded(token: str) -> str:
    """Re-sign `token` with one padding byte changed and its digest left whole."""
    signed, _, signature = token.rpartition(".")
    private = _KEY.private_numbers()
    public = private.public_numbers
    genuine = int.from_bytes(base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4)))
    encoded = bytearray(pow(genuine, public.e, public.n).to_bytes(256, "big"))
    encoded[2] ^= 0x01
    forged = pow(int.from_bytes(encoded), private.d, public.n)
    return f"{signed}.{_b64url(forged.to_bytes(256, 'big'))}"


def _claims(sha: str, **overrides: object) -> dict:
    return {
        "iss": passed_tree.ISSUER,
        "aud": passed_tree.AUDIENCE,
        "repository_id": _REPO_ID,
        "workflow_ref": f"{_REPO}/.github/workflows/ci.yml@refs/pull/7/merge",
        "event_name": "pull_request",
        "ref": "refs/pull/7/merge",
        "base_ref": _BRANCH,
        "run_attempt": "1",
        "sha": sha,
        "workflow_sha": sha,
        "iat": int(time.time()),
        "run_id": "4242",
        **overrides,
    }


class _Commit:
    """A commit in a throwaway repository: its id, its tree and its raw object."""

    def __init__(self, repo: Path, content: str, message: str = "change") -> None:
        (repo / "app.py").write_text(content)
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-q", "-m", message)
        self.sha = self._git(repo, "rev-parse", "HEAD").decode().strip()
        self.tree = self._git(repo, "rev-parse", "HEAD^{tree}").decode().strip()
        self.raw = self._git(repo, "cat-file", "commit", "HEAD")

    @staticmethod
    def _git(repo: Path, *args: str) -> bytes:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=repo,
            capture_output=True,
            check=True,
        ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "dev"], cwd=repo, check=True)
    return repo


def _recorded_run(*, token: str, commit: _Commit, tree: str, jwks: dict | None = None) -> str:
    return passed_tree.recorded_run(
        token=token,
        commit=commit.raw,
        tree=tree,
        repo=_REPO,
        repo_id=_REPO_ID,
        branch=_BRANCH,
        jwks=_jwks() if jwks is None else jwks,
        now=time.time(),
    )


@pytest.mark.parametrize(
    "event",
    [{}, {"event_name": "push", "ref": f"refs/heads/{_BRANCH}", "base_ref": ""}],
    ids=["pull request into dev", "push to dev"],
)
def test_a_record_vouches_for_the_tree_its_own_workflow_ran_on(repo: Path, event: dict):
    commit = _Commit(repo, "1")
    token = _token(_claims(commit.sha, **event))

    assert _recorded_run(token=token, commit=commit, tree=commit.tree) == "4242"


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"iss": "https://token.example"}, "issuer"),
        ({"aud": "https://github.com/DevelopmentFinanceObservatory"}, "audience"),
        ({"repository_id": "7"}, "repository"),
        ({"workflow_ref": f"{_REPO}/.github/workflows/other.yml@refs/heads/x"}, "workflow"),
        ({"workflow_ref": f"{_REPO}/.github/workflows/ci.yml.yml@refs/heads/x"}, "workflow"),
        ({"workflow_sha": "0" * 40}, "workflow commit"),
        ({"base_ref": "ci/x"}, "branch"),
        ({"event_name": "push", "ref": f"refs/heads/ci/{_BRANCH}", "base_ref": ""}, "branch"),
        ({"event_name": "pull_request_target"}, "branch"),
        ({"event_name": "workflow_dispatch", "ref": f"refs/heads/{_BRANCH}", "base_ref": ""}, "branch"),
        ({"run_attempt": "2"}, "attempt"),
        ({"iat": int(time.time()) - 8 * 24 * 3600}, "age"),
        ({"iat": int(time.time()) + 3600}, "age"),
    ],
    ids=["issuer", "audience", "another repository", "another workflow", "a workflow named like ci.yml", "workflow from another commit", "pull request into another branch", "push to another branch", "pull_request_target", "dispatch on dev", "re-run", "older than a week", "from the future"],
)  # fmt: skip
def test_a_token_from_anything_but_this_repositorys_ci_is_refused(
    repo: Path, overrides: dict, refusal: str
):
    commit = _Commit(repo, "1")

    with pytest.raises(passed_tree.Refused, match=f"^{refusal}$"):
        _recorded_run(
            token=_token(_claims(commit.sha, **overrides)), commit=commit, tree=commit.tree
        )


@pytest.mark.parametrize(
    "message", ["change", "tree {tree}\n\ntree {tree}"], ids=["plain", "message names this tree"]
)
def test_a_run_on_another_tree_cannot_vouch_for_this_one(repo: Path, message: str):
    """A workflow elsewhere uploads its own valid token and commit under this tree's name."""
    wanted = _Commit(repo, "1")
    elsewhere = _Commit(repo, "2", message.format(tree=wanted.tree))

    with pytest.raises(passed_tree.Refused, match=r"^tree$"):
        _recorded_run(token=_token(_claims(elsewhere.sha)), commit=elsewhere, tree=wanted.tree)


def test_a_token_cannot_be_paired_with_another_commits_object(repo: Path):
    wanted = _Commit(repo, "1")
    elsewhere = _Commit(repo, "2")

    with pytest.raises(passed_tree.Refused, match=r"^commit$"):
        _recorded_run(token=_token(_claims(elsewhere.sha)), commit=wanted, tree=wanted.tree)


def _tampered(token: str, sha: str) -> str:
    header, _, signature = token.split(".")
    return f"{header}.{_b64url(json.dumps(_claims(sha, run_id='1')).encode())}.{signature}"


@pytest.mark.parametrize(
    ("forge", "refusal"),
    [
        (lambda sha: _tampered(_token(_claims(sha)), sha), "signature"),
        (lambda sha: _token(_claims(sha), key=_OTHER_KEY), "signature"),
        (lambda sha: _mispadded(_token(_claims(sha))), "signature"),
        (lambda sha: _token(_claims(sha), kid="unpublished"), "signing key"),
        (lambda sha: _token(_claims(sha), alg="none"), "algorithm"),
        (lambda sha: "not-a-token", "token format"),
    ],
    ids=["claims edited after signing", "another key", "padding changed", "unpublished key id", "alg none", "junk"],
)  # fmt: skip
def test_only_a_token_a_published_key_signed_is_read(repo: Path, forge, refusal: str):
    commit = _Commit(repo, "1")

    with pytest.raises(passed_tree.Refused, match=f"^{refusal}$"):
        _recorded_run(token=forge(commit.sha), commit=commit, tree=commit.tree)


class _GitHub:
    """Stands in for the token service, the key set and `gh api`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: Path) -> None:
        self.artifacts: list[dict] = []
        self.archives: dict[int, bytes] = {}
        self.fail: set[str] = set()
        self.requests: list[str] = []
        self.sha = ""
        self.event: dict = {}
        self.output = tmp_path / "github_output"
        self.output.write_text("")
        monkeypatch.chdir(repo)
        monkeypatch.setattr(passed_tree, "_gh", self._gh)
        monkeypatch.setattr(passed_tree, "_fetch_json", self._fetch_json)
        for name, value in {
            "REPO": _REPO,
            "REPO_ID": _REPO_ID,
            "BRANCH": _BRANCH,
            "RUN_ATTEMPT": "1",
            "GITHUB_OUTPUT": str(self.output),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "ACTIONS_ID_TOKEN_REQUEST_URL": "https://token.example/mint?api-version=2",
            "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "bearer-token",
        }.items():
            monkeypatch.setenv(name, value)

    def _fetch_json(self, request) -> dict:
        if request == passed_tree.JWKS_URL:
            if "keys" in self.fail:
                raise OSError("key set unreachable")
            return _jwks()
        # The token service mints for the audience the request names.
        audience = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)["audience"]
        return {"value": _token(_claims(self.sha, aud=audience[0], **self.event))}

    def _gh(self, path: str) -> bytes:
        self.requests.append(path)
        if path.endswith("/zip"):
            return self.archives[int(path.split("/")[-2])]
        if "listing" in self.fail:
            raise subprocess.CalledProcessError(1, "gh")
        wanted = urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)["name"][0]
        return json.dumps(
            {"artifacts": [item for item in self.artifacts if item["name"] == wanted]}
        ).encode()

    def record(self, tmp_path: Path, commit: _Commit, *, expired: bool = False) -> None:
        """Run `record` for `commit` and publish what it wrote as an artifact."""
        self.sha = commit.sha
        directory = tmp_path / f"record-{len(self.artifacts)}"
        assert passed_tree.main(["record", str(directory)]) == 0
        name = self.outputs().pop("name")
        self.output.write_text("")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for path in directory.iterdir():
                archive.write(path, path.name)
        number = len(self.artifacts) + 1
        self.artifacts.append({"id": number, "name": name, "expired": expired})
        self.archives[number] = buffer.getvalue()

    def outputs(self) -> dict[str, str]:
        return dict(line.split("=", 1) for line in self.output.read_text().splitlines())


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: Path) -> _GitHub:
    return _GitHub(monkeypatch, tmp_path, repo)


def test_lookup_finds_the_record_that_record_wrote_for_the_same_tree(
    github: _GitHub, tmp_path: Path, repo: Path
):
    commit = _Commit(repo, "1")
    github.record(tmp_path, commit)

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs() == {"tree": commit.tree, "passed": "true", "run": "4242"}


@pytest.mark.parametrize(
    ("event", "branch", "passed"),
    [
        ({"base_ref": "v2"}, "v2", "true"),
        ({"event_name": "push", "ref": "refs/heads/v2", "base_ref": ""}, "v2", "true"),
        ({"base_ref": "dev"}, "v2", "false"),
        ({"base_ref": "feat/x"}, "v2", "false"),
        ({"base_ref": "v2", "run_attempt": "2"}, "v2", "false"),
        ({"base_ref": "v2"}, "dev", "false"),
    ],
)
def test_a_record_counts_only_on_the_branch_its_run_was_for(
    github: _GitHub,
    tmp_path: Path,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: dict,
    branch: str,
    passed: str,
):
    monkeypatch.setenv("BRANCH", branch)
    github.event = event
    github.record(tmp_path, _Commit(repo, "1"))

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs()["passed"] == passed


@pytest.mark.parametrize(
    ("arrange", "warns", "downloads"),
    [
        (lambda github, tmp_path, commit: None, False, 0),
        (lambda github, tmp_path, commit: github.record(tmp_path, commit, expired=True), False, 0),
        (lambda github, tmp_path, commit: github.fail.add("listing"), True, 0),
        (
            lambda github, tmp_path, commit: (
                github.record(tmp_path, commit),
                github.fail.add("keys"),
            ),
            True,
            0,
        ),
        (
            lambda github, tmp_path, commit: (
                github.record(tmp_path, commit),
                github.archives.update({1: b"not a zip"}),
            ),
            True,
            1,
        ),
    ],
    ids=["no record", "expired", "listing fails", "key set unreachable", "unreadable archive"],
)
def test_anything_short_of_a_verified_record_runs_the_suite(
    github: _GitHub, tmp_path: Path, repo: Path, capsys, arrange, warns: bool, downloads: int
):
    commit = _Commit(repo, "1")
    arrange(github, tmp_path, commit)

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs() == {"tree": commit.tree, "passed": "false"}
    assert ("::warning::" in capsys.readouterr().out) is warns
    assert sum(path.endswith("/zip") for path in github.requests) == downloads


def test_a_record_another_tree_uploaded_under_this_trees_name_runs_the_suite(
    github: _GitHub, tmp_path: Path, repo: Path, capsys
):
    elsewhere = _Commit(repo, "1")
    github.record(tmp_path, elsewhere)
    wanted = _Commit(repo, "2")
    github.artifacts[0]["name"] = f"{passed_tree.AUDIENCE}-{wanted.tree}"

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs() == {"tree": wanted.tree, "passed": "false"}
    assert "is refused: tree" in capsys.readouterr().out


def _encrypted(archive: bytes) -> bytes:
    """Flag every member as encrypted, which `zipfile` raises RuntimeError on reading."""
    marked = bytearray(archive)
    at = marked.find(b"PK\x01\x02")
    while at != -1:
        marked[at + 8] |= 0x01
        at = marked.find(b"PK\x01\x02", at + 4)
    return bytes(marked)


def test_lookup_reads_past_the_records_it_cannot_use(
    github: _GitHub, tmp_path: Path, repo: Path, capsys
):
    """A refused record and an unreadable one sit ahead of the genuine one."""
    elsewhere = _Commit(repo, "1")
    github.record(tmp_path, elsewhere)
    wanted = _Commit(repo, "2")
    github.artifacts[0]["name"] = f"{passed_tree.AUDIENCE}-{wanted.tree}"
    github.record(tmp_path, wanted)
    github.archives[2] = _encrypted(github.archives[2])
    github.record(tmp_path, wanted)

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs() == {"tree": wanted.tree, "passed": "true", "run": "4242"}
    assert capsys.readouterr().out.count("::warning::") == 2
    assert sum(path.endswith("/zip") for path in github.requests) == 3


def test_a_rerun_runs_the_suite_without_looking_for_a_record(
    github: _GitHub, tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
):
    commit = _Commit(repo, "1")
    github.record(tmp_path, commit)
    monkeypatch.setenv("RUN_ATTEMPT", "2")

    assert passed_tree.main(["lookup"]) == 0

    assert github.outputs() == {"tree": commit.tree, "passed": "false"}
    assert github.requests == []


def _durations_artifact(
    github: _GitHub, files: dict[str, str], *, created: str, repo_id: str = _REPO_ID
) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    number = len(github.artifacts) + 1
    github.artifacts.append(
        {
            "id": number,
            "name": passed_tree.DURATIONS_ARTIFACT,
            "expired": False,
            "created_at": created,
            "workflow_run": {"id": 7, "head_repository_id": int(repo_id)},
        }
    )
    github.archives[number] = buffer.getvalue()


def _split_by(repo: Path) -> list[dict]:
    return [json.loads((repo / name).read_text()) for name in passed_tree.DURATIONS_FILES]


def test_durations_come_from_the_newest_run_of_this_repository(github: _GitHub, repo: Path):
    def files(seconds: float) -> dict[str, str]:
        return {
            ".test_durations": json.dumps({"test_a.py::t": seconds}),
            ".live_durations": json.dumps({"test_b.py::t": seconds}),
        }

    (repo / "test_a.py").touch()
    (repo / "test_b.py").touch()
    _durations_artifact(github, files(1.5), created="2026-01-01T00:00:00Z")
    _durations_artifact(github, files(2.5), created="2026-01-02T00:00:00Z")
    _durations_artifact(github, files(9.5), created="2026-01-03T00:00:00Z", repo_id="7")

    assert passed_tree.main(["durations"]) == 0

    assert _split_by(repo) == [{"test_a.py::t": 2.5}, {"test_b.py::t": 2.5}]


def test_no_recorded_duration_can_leave_a_shard_empty(github: _GitHub, repo: Path):
    """Weightless tests would all go to one shard, and files of another branch or without
    tests would take shards that then hold nothing."""
    (repo / "test_a.py").touch()
    (repo / "README.md").touch()
    recorded = json.dumps(
        {"test_a.py::t": 0, "test_a.py::u": 0.0, "test_gone.py::t": 900, "README.md::t": 9}
    )
    files = dict.fromkeys(passed_tree.DURATIONS_FILES, recorded)
    _durations_artifact(github, files, created="2026-01-01T00:00:00Z")

    assert passed_tree.main(["durations"]) == 0

    for split in _split_by(repo):
        assert set(split) == {"test_a.py::t", "test_a.py::u"}
        assert min(split.values()) > 0


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"a": "1"}', '{"a": true}', '{"a": -1}', '{"a": NaN}', '{"a": 1e999}', None],
)  # fmt: skip
def test_durations_that_are_no_map_of_seconds_split_nothing(
    github: _GitHub, repo: Path, capsys, content: str | None
):
    files = {".test_durations": '{"test_a.py::t": 1.0}'}
    if content is not None:
        files[".live_durations"] = content
    _durations_artifact(github, files, created="2026-01-01T00:00:00Z")

    assert passed_tree.main(["durations"]) == 0

    assert _split_by(repo) == [{}, {}]
    assert "::warning::" in capsys.readouterr().out


def test_an_unreadable_listing_leaves_empty_durations(github: _GitHub, repo: Path):
    github.fail.add("listing")

    assert passed_tree.main(["durations"]) == 0

    assert _split_by(repo) == [{}, {}]


def test_the_lookup_job_passes_the_script_its_inputs_and_exposes_its_outputs():
    job = _JOBS[_LOOKUP]
    step = next(step for step in job["steps"] if step.get("id") == "lookup")

    assert step["run"] == "python3 .github/scripts/passed_tree.py lookup"
    assert step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "REPO": "${{ github.repository }}",
        "REPO_ID": "${{ github.repository_id }}",
        "BRANCH": "${{ github.base_ref || github.ref_name }}",
        "RUN_ATTEMPT": "${{ github.run_attempt }}",
    }
    assert job["outputs"] == {
        "tree": f"${{{{ steps.{step['id']}.outputs.tree }}}}",
        "passed": f"${{{{ steps.{step['id']}.outputs.passed }}}}",
    }
    assert job["permissions"]["actions"] == "read"


def test_the_record_job_uploads_what_the_script_wrote_under_the_name_it_chose():
    job = _JOBS[_RECORD]
    write = next(step for step in job["steps"] if "run" in step)
    upload = next(step for step in job["steps"] if "upload-artifact" in step.get("uses", ""))

    assert write["run"] == 'python3 .github/scripts/passed_tree.py record "$RUNNER_TEMP/record"'
    assert upload["with"]["path"] == "${{ runner.temp }}/record/"
    assert upload["with"]["name"] == f"${{{{ steps.{write['id']}.outputs.name }}}}"


def test_only_the_record_job_can_request_a_token():
    """A token names a workflow and a commit and no job, so it means "the suite passed"
    only while the job that follows the suite is the one job that can mint it."""
    assert "id-token" not in _WORKFLOW["permissions"]
    assert [name for name, job in _JOBS.items() if "id-token" in job.get("permissions", {})] == [
        _RECORD
    ]
    assert _JOBS[_RECORD]["permissions"]["id-token"] == "write"


def test_neither_the_lookup_nor_the_record_can_fail_a_run():
    """Both only save work, so a `dev` push whose suite passed still deploys."""
    assert _JOBS[_LOOKUP]["continue-on-error"] is True
    assert _JOBS[_RECORD]["continue-on-error"] is True


def _clauses(condition: str) -> set[str]:
    """Split a job's ``if`` into its top-level ``&&`` clauses."""
    return {clause.strip() for clause in condition.split("&&")}


def test_only_a_record_skips_a_suite_job():
    """A suite job's `if` adds the lookup's `passed` output to the lookup's own guards and
    nothing else, and `!cancelled()` runs it whatever result a failed lookup reports."""
    guards = _clauses(_JOBS[_LOOKUP]["if"])
    for name in _SUITE:
        job = _JOBS[name]
        needs = job["needs"] if isinstance(job["needs"], list) else [job["needs"]]
        skip = (
            {"always()"}
            if name == "test"
            else {
                "!cancelled()",
                "needs.passed-tree.outputs.passed != 'true'",
            }
        )
        assert _LOOKUP in needs, name
        assert _clauses(job["if"]) == guards | skip, name


def test_the_record_names_the_success_of_every_suite_job():
    """A job that skipped tested nothing, so the record job's `if` reads each result. A
    re-run and a run on another base record nothing."""
    record = _JOBS[_RECORD]
    clauses = _clauses(record["if"])

    assert sorted(record["needs"]) == sorted([_LOOKUP, *_SUITE])
    assert clauses == {
        "github.run_attempt == 1",
        "(github.event_name == 'push' || github.base_ref == 'dev' || github.base_ref == 'v2')",
        "needs.passed-tree.outputs.passed != 'true'",
        *(f"needs.{name}.result == 'success'" for name in _SUITE),
    }


# The variable `test` reads each job's result from, with the job.
_GATED = {
    "SHARDS": "test-shard",
    "EXTRAS": "test-extras",
    "CONTRACT": "contract-tools",
    "LIVE": "live-stores",
    "PACKAGES": "package-install",
}


@pytest.mark.parametrize(
    ("passed", "changed", "code"),
    [
        ("false", {}, 0),
        ("", {}, 0),
        ("true", dict.fromkeys(_GATED, "skipped"), 0),
        ("", dict.fromkeys(_GATED, "skipped"), 1),
        *(
            ("false", {name: result}, 1)
            for name in _GATED
            for result in ("failure", "cancelled", "skipped")
        ),
        *(
            ("true", {**dict.fromkeys(_GATED, "skipped"), name: result}, 1)
            for name in _GATED
            for result in ("failure", "success")
        ),
    ],
)
def test_the_test_check_passes_on_passing_jobs_or_a_record(
    passed: str, changed: dict[str, str], code: int
):
    step = _JOBS["test"]["steps"][0]
    assert sorted(_JOBS["test"]["needs"]) == sorted([_LOOKUP, *_GATED.values()])
    assert step["env"] == {
        "PASSED": "${{ needs.passed-tree.outputs.passed }}",
        **{name: f"${{{{ needs.{job}.result }}}}" for name, job in _GATED.items()},
    }

    done = subprocess.run(
        ["bash", "-c", step["run"]],
        env={**os.environ, "PASSED": passed, **dict.fromkeys(_GATED, "success"), **changed},
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == code, done.stdout


def test_every_run_whose_suites_passed_saves_its_durations_and_none_fails_on_them():
    """A run that passes on a record has no durations, so pull request runs save theirs too.
    The durations only balance later runs."""
    (upload,) = [s for s in _JOBS["test-shard"]["steps"] if "upload-artifact@" in s.get("uses", "")]
    download, merge, save = (s for s in _JOBS["test"]["steps"][1:] if "durations" in s["name"])

    assert "if" not in upload
    assert download["if"] == merge["if"] == "needs.test-shard.result == 'success'"
    assert save["if"] == f"steps.{merge['id']}.outcome == 'success'"
    assert save["with"]["name"] == passed_tree.DURATIONS_ARTIFACT
    assert save["with"]["path"].split() == list(passed_tree.DURATIONS_FILES)
    assert all(step["continue-on-error"] is True for step in (upload, download, merge, save))


def test_registry_is_rechecked_when_a_record_skips_the_shards():
    """Each event has a baseline even if the tree has already passed."""
    steps = _JOBS["test"]["steps"]
    checks = [step for step in steps if "--registry-only" in step.get("run", "")]
    assert len(checks) == 1
    check = checks[0]
    assert 'contract/tools/validate_all.sh "$BASE" --registry-only' in check["run"]
    preparation = steps[: steps.index(check)]
    (checkout,) = (s for s in preparation if s.get("uses", "").startswith("actions/checkout@"))
    (install,) = (s for s in preparation if "setup-uv@" in s.get("uses", ""))
    # The workflow sets UV_NO_SYNC, and the check imports the project's packages.
    (sync,) = (s for s in preparation if s.get("run", "").startswith("uv sync --frozen"))
    steps = [checkout, install, sync, check]
    for step in steps:
        assert _clauses(step["if"]) == {"needs.passed-tree.outputs.passed == 'true'"}, step["name"]
