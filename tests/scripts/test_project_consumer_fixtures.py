"""`scripts/project_consumer_fixtures.py` over three recorded contract scenarios: a definite
answer, an ambiguous name (Congo) and a declined question."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from dfo_spec_kit.identity import mint_spec_id, spec_id_from_value

from dfo_apis.datasets.identities.import_v1 import Reference, import_publishable
from dfo_apis.stores.specs.issued import issued_version
from dfo_apis.stores.specs.runtime import runtime_rules
from scripts import project_consumer_fixtures, replay_v1_v2
from scripts.consumer_equality import envelope_paths, load_register, walk
from scripts.project_consumer_fixtures import (
    DEFAULT_MANIFEST,
    EQUALITY_NAME,
    IMPORTS_NAME,
    MANIFEST_NAME,
    REPO_ROOT,
    approved_list_sha256,
    contract_sha256,
    main,
    v1_sha256,
)
from tests.apis.v2.answer.conftest import schema_errors

SCENARIOS = Path(__file__).parents[2] / "contract" / "client" / "scenarios"
SURFACE_RECORDINGS = Path(__file__).parents[1] / "fixtures" / "consumer_surface_recordings"
CASES = ("answer-definite-fetch", "search-place-ambiguous", "answer-declined")
OUT = "v2"
MANIFEST = {
    "release": "ab" * 32,
    "as_of": "2026-12-14",
    "consumers": {
        "contract": {
            "repo": "contract",
            "out": OUT,
            "readers": ["sdk-python"],
            "surfaces": ["why_panel", "digest"],
            "indent": 1,
            "sources": [
                {
                    "glob": "*.json",
                    "envelopes": ["/exchanges/*/response/json"],
                    "recorded": {"pointer": "/origin/kind", "equals": "recorded"},
                }
            ],
        }
    },
}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    for case in CASES:
        shutil.copy(SCENARIOS / f"{case}.json", root)
    return root


def _run(repo: Path, out: Path, *extra: str, spec: dict | None = None) -> int:
    manifest = repo.parent / "manifest.json"
    manifest.write_text(json.dumps(spec or MANIFEST), encoding="utf-8")
    argv = ["--manifest", str(manifest), "--out", str(out), "--repo", f"contract={repo}"]
    return main([*argv, "--allow-dirty", *extra], echo=lambda _: None)


def test_three_envelopes_project_onto_the_contract(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(repo, out) == 0

    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    rows = {row["source"]: row for row in manifest["rows"]}
    assert sorted(rows) == sorted(f"{case}.json" for case in CASES)
    for case in ("answer-definite-fetch", "answer-declined"):
        assert rows[f"{case}.json"]["status"] == "valid"
    # The Congo refusal's re-asks are `parts` bodies in the entity-row shape, which the
    # packaged contract has yet to adopt.
    assert rows["search-place-ambiguous.json"]["status"] in {"valid", "pending_contract_amendment"}

    answers = {}
    for source, row in rows.items():
        envelope = json.loads((repo / source).read_text(encoding="utf-8"))["exchanges"][0]
        assert row["pointer"] == "/exchanges/0/response/json"
        assert row["v1_sha256"] == v1_sha256(envelope["response"]["json"])
        answer = json.loads((out / OUT / row["v2"]).read_text(encoding="utf-8"))
        assert answer["release"] == MANIFEST["release"]
        assert answer["as_of"] == MANIFEST["as_of"]
        assert bool(schema_errors(answer)) == (row["status"] != "valid")
        answers[source] = answer

    definite = answers["answer-definite-fetch.json"]["parts"][0]
    assert definite["status"] == "definite"
    # Germany's imputed basic health care to Nigeria, as the recording's release serves it.
    (inclusive,) = (a for a in definite["alternatives"] if a.get("id") == "provider:inclusive")
    assert (inclusive["available"], inclusive["reason"], inclusive["years"]) == (
        True,
        "imputed_coverage",
        [[2011, 2016], [2020, 2024]],
    )
    assert answers["answer-declined.json"]["status"] == "declined"
    congo = answers["search-place-ambiguous.json"]["parts"][0]
    assert (congo["status"], congo["refusal"]["code"]) == ("no_data", "entity_ambiguous")


def test_outputs_hash_every_file_written_beside_the_manifest(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(repo, out) == 0

    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    written = sorted(p.name for p in (out / OUT).iterdir() if p.name != MANIFEST_NAME)
    assert list(manifest["outputs"]) == written
    assert EQUALITY_NAME in written
    for name, digest in manifest["outputs"].items():
        assert digest == hashlib.sha256((out / OUT / name).read_bytes()).hexdigest()
    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{40}", manifest["apis_commit"])
    assert manifest["apis_commit"] == head


@pytest.mark.parametrize("remove_reask", [False, True])
def test_recorded_name_reasks_and_source_cap_license_their_surface_keys(
    repo: Path, tmp_path: Path, remove_reask: bool
) -> None:
    captures = repo / "recordings"
    captures.mkdir()
    for path in SURFACE_RECORDINGS.glob("*.json"):
        shutil.copy(path, captures)
    congo = captures / "ent-congo-ambiguous.json"
    if remove_reask:
        document = json.loads(congo.read_text(encoding="utf-8"))
        document["reasks"].pop()
        congo.write_text(json.dumps(document), encoding="utf-8")
    spec = json.loads(json.dumps(MANIFEST))
    consumer = spec["consumers"]["contract"]
    consumer["sources"] = [
        {
            "glob": "recordings/*.json",
            "envelopes": ["/v1"],
            "recorded_reasks": True,
            "recorded": {"pointer": "/origin/kind", "equals": "recorded"},
        }
    ]
    out = tmp_path / "out"
    assert _run(repo, out, spec=spec) == 0
    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    equality = json.loads((out / OUT / EQUALITY_NAME).read_text(encoding="utf-8"))
    rows = {Path(row["source"]).name: row for row in manifest["rows"]}
    assert rows["urban-population-count.json"]["status"] == "valid"
    source_answer = json.loads(
        (out / OUT / "urban-population-count.v1.json").read_text(encoding="utf-8")
    )
    sources = [
        alt for alt in source_answer["parts"][0]["alternatives"] if alt.get("axis") == "source"
    ]
    assert [alt["node"] for alt in sources] == [
        "dc/base/WorldDevelopmentIndicators",
        "dc/base/SouthAfrica_Census",
        "dc/base/Mongolia_Demographics",
        "dc/base/Uganda_Census",
        "dc/base/Poland_Census",
        "dc/base/Rwanda_Census",
    ]
    assert all(alt.get("edit") for alt in sources[1:])
    assert equality["may_differ"]["urban-population-count.v1.json"][0]["why_panel"][
        "v1_only"
    ] == dict.fromkeys(
        (
            "source:dc/base/EthiopiaStatistics",
            "source:dc/base/Bulgaria_Census",
            "source:dc/base/Kenya_Census",
        ),
        "sources_at_the_cap_panel",
    )
    congo_row = rows[congo.name]
    if remove_reask:
        assert congo_row["reason"] == "projection_error"
        assert "recorded replies do not match the re-asks" in congo_row["detail"]
        assert "name_readings_offered" not in equality["entries"]
        return

    assert congo_row["status"] == "valid"
    congo_answer = json.loads((out / OUT / congo_row["v2"]).read_text(encoding="utf-8"))
    part = congo_answer["parts"][0]
    assert (part["status"], part["candidates_total"], bool(part.get("partial"))) == (
        "candidates",
        2,
        False,
    )
    candidate_ids = [
        "spec_2b766e792496e6b69ae396b03221efac",
        "spec_ed52eadc934bedccc74a1c3e20b5baa7",
    ]
    assert [candidate["dataset"]["id"] for candidate in part["candidates"]] == candidate_ids
    assert equality["may_differ"][congo_row["v2"]][0]["digest"] == {
        "v1_only": {
            "refusal:entity_ambiguous": "name_readings_offered",
            "warning:skills_not_matchable": "undeclared_warnings_on_surfaces",
        },
        "v2_only": {f"candidate:{dataset}": "name_readings_offered" for dataset in candidate_ids},
    }


def test_a_shared_pair_holds_an_elected_refusal() -> None:
    """The manifest counts the elected reading of a refusal on at least one recorded pair, so a
    walker that cannot read `no_data[elected_count!=]` counts the row differently and fails."""
    committed = SCENARIOS.parent / "scenarios-v2"
    rows = json.loads((committed / EQUALITY_NAME).read_text(encoding="utf-8"))["rows"]
    counts = json.loads((committed / MANIFEST_NAME).read_text(encoding="utf-8"))["equality"]
    (row,) = [r for r in rows if r["member"] == "NoData.flagged_match"]
    assert row["v1_paths"] == "parts[].no_data[elected_count!=].flagged_match"
    assert counts["NoData.flagged_match"]["equal"] >= 1


def test_a_dirty_apis_tree_refuses_without_allow_dirty(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = subprocess.run

    def dirty(cmd, *args, **kwargs):
        if cmd[-2:] == ["status", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=" M file.py\n")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", dirty)
    manifest = repo.parent / "manifest.json"
    manifest.write_text(json.dumps(MANIFEST), encoding="utf-8")
    argv = [
        "--manifest",
        str(manifest),
        "--out",
        str(tmp_path / "out"),
        "--repo",
        f"contract={repo}",
    ]
    with pytest.raises(SystemExit, match="allow-dirty"):
        main(argv, echo=lambda _: None)
    assert not (tmp_path / "out").exists()
    lines: list[str] = []
    assert main([*argv, "--allow-dirty"], echo=lines.append) == 0
    assert any(line.startswith("warning:") for line in lines)
    written = json.loads((tmp_path / "out" / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", written["apis_commit"])


def test_pinned_producer_rejects_output_from_a_different_commit(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI can have only one commit. Simulate a different producer while resolving HEAD in Git.
    out = tmp_path / "out"
    monkeypatch.setattr("scripts.project_consumer_fixtures.apis_commit", lambda **_: "ab" * 20)
    assert _run(repo, out) == 0
    assert _run(repo, out, "--check") == 0
    assert _run(repo, out, "--check", "--check-producer", "contract=HEAD") == 1


def test_a_rerun_is_byte_identical_and_check_sees_a_change(repo: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    assert _run(repo, first) == 0
    assert _run(repo, second) == 0
    written = sorted(p.relative_to(first) for p in first.rglob("*.json"))
    assert written == sorted(p.relative_to(second) for p in second.rglob("*.json"))
    assert all((first / p).read_bytes() == (second / p).read_bytes() for p in written)

    assert _run(repo, first, "--check") == 0
    assert _run(repo, first, "--check", "--check-producer", "contract=HEAD") == 0
    with pytest.raises(SystemExit):
        _run(repo, first, "--check-producer", "contract=HEAD")
    scenario = repo / "answer-declined.json"
    document = json.loads(scenario.read_text(encoding="utf-8"))
    document["exchanges"][0]["response"]["json"]["query_echo"]["raw_query"] = "a new question"
    scenario.write_text(json.dumps(document), encoding="utf-8")
    assert _run(repo, first, "--check") == 1


def test_an_envelope_that_cannot_be_parsed_is_a_row_with_its_reason(
    repo: Path, tmp_path: Path
) -> None:
    scenario = repo / "answer-declined.json"
    document = json.loads(scenario.read_text(encoding="utf-8"))
    del document["exchanges"][0]["response"]["json"]["diagnostics"]
    scenario.write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path / "out"
    assert _run(repo, out) == 0

    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    row = next(r for r in manifest["rows"] if r["source"] == "answer-declined.json")
    assert (row["status"], row["reason"]) == ("not_projected", "v1_invalid")
    assert "v2" not in row


def test_an_envelope_is_projected_with_the_identities_v2_issues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scope option of a recorded answer can compile a definition, which needs the version."""
    adapter, _, *rest = project_consumer_fixtures._engine()
    issued: list[object] = []

    def project(*_: object, **__: object) -> dict[str, object]:
        issued.append(issued_version())
        return {}

    monkeypatch.setattr(project_consumer_fixtures, "_engine", lambda: (adapter, project, *rest))
    scenario = json.loads((SCENARIOS / "answer-declined.json").read_text(encoding="utf-8"))
    envelope = scenario["exchanges"][0]["response"]["json"]
    project_consumer_fixtures.project_envelope(envelope, release="r", as_of=date(2026, 1, 1))

    assert issued == [2]


def test_the_committed_v2_scenarios_match_their_projection() -> None:
    """`contract/client/scenarios-v2/` is what the projection makes of the v1 scenarios today,
    `equality.json` included: every difference on a recorded scenario with the entry that
    approves it. A change to either fails here until the generator is rerun, and so does any
    difference the approved list does not cover."""
    root = Path(__file__).resolve().parents[2]
    assert (
        main(
            ["--out", str(root), "--consumer", "contract", "--repo", f"apis={root}", "--check"],
            echo=lambda _: None,
        )
        == 0
    )


def test_the_ai_projection_approves_a_part_whose_served_variables_are_unsettled(
    tmp_path: Path,
) -> None:
    """The ai consumer as `DEFAULT_MANIFEST` runs it, on a recorded answer and on the same
    answer with no `served_count`, as Search sends it where it could not settle the
    membership. v2 then leaves out `members.served` and still counts the members."""
    scenario = json.loads((SCENARIOS / "answer-definite-fetch.json").read_text(encoding="utf-8"))
    envelope = scenario["exchanges"][0]["response"]["json"]
    recordings = tmp_path / "ai" / "services/data-mcp/tests/fixtures-v2/v1"
    recordings.mkdir(parents=True)
    (recordings / "settled.json").write_text(json.dumps(envelope), encoding="utf-8")
    del envelope["parts"][0]["spec"]["resolved"]["stat_vars"]["served_count"]
    (recordings / "unsettled.json").write_text(json.dumps(envelope), encoding="utf-8")

    argv = ["--consumer", "ai", "--repo", f"ai={tmp_path / 'ai'}", "--out", str(tmp_path / "out")]
    lines: list[str] = []
    assert main([*argv, "--allow-dirty"], echo=lines.append) == 0, lines

    out = tmp_path / "out" / "services/data-mcp/tests/fixtures-v2"
    settled, unsettled = (
        json.loads((out / f"{name}.json").read_text(encoding="utf-8"))["parts"][0]["members"]
        for name in ("settled", "unsettled")
    )
    assert "served" in settled
    assert unsettled == {k: v for k, v in settled.items() if k != "served"}


def test_the_manifest_counts_every_register_row_the_consumer_reads(
    repo: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert _run(repo, out) == 0
    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    equality = json.loads((out / OUT / EQUALITY_NAME).read_text(encoding="utf-8"))

    read = [r for r in load_register() if "sdk-python" in r["read_by"].split()]
    assert [r["member"] for r in equality["rows"]] == [r["member"] for r in read]
    assert manifest["contract_sha256"] == contract_sha256()
    valid = sorted(r["v2"] for r in manifest["rows"] if r["status"] == "valid")
    for row in read:
        counts = manifest["equality"][row["member"]]
        if row["blocked"] or not row["v2_path"]:
            assert set(counts) == {"v1_present"}
            continue
        assert counts["equal"] + counts["different"] + counts["not_evidenced"] == len(valid)
        assert set(counts.get("different_pairs", [])) <= set(valid)
        assert len(counts.get("different_pairs", [])) == counts["different"]
    # The definite answer's unit token carries the facet node v1 states beside its label.
    assert manifest["equality"]["ResolvedFacet.ref"]["different"] == 0
    assert "surfaces" not in manifest


def test_equality_names_the_entry_approving_each_difference_of_a_recorded_pair(
    repo: Path, tmp_path: Path
) -> None:
    scenario = repo / "answer-declined.json"
    document = json.loads(scenario.read_text(encoding="utf-8"))
    document["origin"] = {"kind": "synthetic", "derived_from": "answer-declined", "edit": "-"}
    scenario.write_text(json.dumps(document), encoding="utf-8")
    out = tmp_path / "out"
    assert _run(repo, out) == 0
    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    equality = json.loads((out / OUT / EQUALITY_NAME).read_text(encoding="utf-8"))

    rows = {row["source"]: row for row in manifest["rows"]}
    assert rows["answer-declined.json"]["recorded"] is False
    assert "recorded" not in rows["answer-definite-fetch.json"]
    assert manifest["unrecorded"] == 1
    assert rows["answer-declined.json"]["v2"] not in equality["differences"]
    assert all(
        rows["answer-declined.json"]["v2"] not in c.get("different_pairs", [])
        for c in manifest["equality"].values()
    )

    assert equality["approved_list_sha256"] == approved_list_sha256()
    assert equality["contract_sha256"] == contract_sha256()
    reasons = {entry.id: entry.reason for entry in replay_v1_v2.load_approved()}
    named = {d["entry"] for ds in equality["differences"].values() for d in ds}
    for parts in equality["may_differ"].values():
        for part in parts:
            assert set(part) <= {"why_panel", "digest"}
            named |= {
                e for sides in part.values() for keys in sides.values() for e in keys.values()
            }
    assert rows["answer-definite-fetch.json"]["v2"] in equality["differences"]
    assert rows["answer-declined.json"]["v2"] not in equality["may_differ"]
    assert equality["entries"] == {entry: reasons[entry] for entry in sorted(named)}
    assert equality["format"] == 3


def test_may_differ_names_the_keys_a_relation_gives_each_part(repo: Path, tmp_path: Path) -> None:
    """The definite answer's source names: the served provenance licensed on the Why panel
    by its entry, and the same keys `may_differ` gives for that pair."""
    out = tmp_path / "out"
    assert _run(repo, out) == 0
    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    equality = json.loads((out / OUT / EQUALITY_NAME).read_text(encoding="utf-8"))
    row = next(r for r in manifest["rows"] if r["source"] == "answer-definite-fetch.json")
    v1 = json.loads((repo / row["source"]).read_text(encoding="utf-8"))
    v1 = v1["exchanges"][int(row["pointer"].split("/")[2])]["response"]["json"]
    v2 = json.loads((out / OUT / row["v2"]).read_text(encoding="utf-8"))
    expected = replay_v1_v2.may_differ(
        v1, v2, replay_v1_v2.load_approved(), ("why_panel", "digest")
    )
    assert any(expected)
    assert equality["may_differ"][row["v2"]] == expected


def test_a_difference_no_entry_approves_fails_the_run_and_writes_nothing(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_v1_v2, "load_approved", list)
    out = tmp_path / "out"
    lines: list[str] = []
    manifest = repo.parent / "manifest.json"
    manifest.write_text(json.dumps(MANIFEST), encoding="utf-8")
    argv = [
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--repo",
        f"contract={repo}",
        "--allow-dirty",
    ]
    assert main(argv, echo=lines.append) == 1
    assert not out.exists()
    assert any("answer-definite-fetch" in line for line in lines)


def _stated(row: dict[str, str], pair: Any, part: int | None) -> str:
    """What each side of `pair` states at the register row's paths, on `part` or the answer."""
    v2_paths = [path.strip() for path in row["v2_path"].split("|")]
    sides = []
    for side, paths in ((pair.v1, envelope_paths(row)), (pair.v2, v2_paths)):
        value = side if part is None else {"parts": [side["parts"][part]]}
        leaves = [
            replay_v1_v2._plan_or_text(leaf) or leaf
            for path in paths
            for _, _, leaf in walk(value, path)
        ]
        sides.append(json.dumps(leaves, ensure_ascii=False))
    return f"  v1: {sides[0]}\n  v2: {sides[1]}"


def test_the_ai_projection_approves_every_difference_of_the_surface_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorded answers and their re-asks, as the ai consumer reads them. A re-ask is a
    resubmit, so its departures name members of the `/api` request, a wording that no contract
    scenario has. A failure gives each unapproved difference with both sides' texts."""
    register = {row["member"]: row for row in load_register()}
    judge_pairs = project_consumer_fixtures.judge_pairs
    judged: list[str] = []
    unapproved: list[str] = []

    def judging(rows: Any, pairs: Any, surfaces: Any) -> Any:
        members = {row["member"] for row in rows}
        entries = replay_v1_v2.load_approved()
        for pair in pairs:
            judged.append(pair.id)
            found = replay_v1_v2.judge(pair.v1, pair.v2, entries, reasks=pair.reasks).unapproved
            unapproved.extend(
                f"{pair.id}: {d['name']} part {d['part']}\n"
                + _stated(register[d["name"]], pair, d["part"])
                for d in found
                if d["name"] in members
            )
        return judge_pairs(rows, pairs, surfaces)

    monkeypatch.setattr(project_consumer_fixtures, "judge_pairs", judging)
    glob = {"glob": "*.json", "recorded": {"pointer": "/origin/kind", "equals": "recorded"}}
    sources = [
        glob | {"envelopes": ["/v1"], "recorded_reasks": True},
        glob | {"envelopes": ["/reasks/*/v1"]},
    ]
    ai = {k: v for k, v in DEFAULT_MANIFEST["consumers"]["ai"].items() if k != "imports"}
    spec = MANIFEST | {"consumers": {"ai": ai | {"repo": "contract", "sources": sources}}}
    (tmp_path / "repo").mkdir()

    status = _run(
        Path(shutil.copytree(SURFACE_RECORDINGS, tmp_path / "repo" / "recordings")),
        tmp_path / "out",
        spec=spec,
    )

    assert not unapproved, "\n".join(unapproved)
    assert status == 0
    recordings = [json.loads(p.read_bytes()) for p in SURFACE_RECORDINGS.glob("*.json")]
    assert len(judged) == sum(1 + len(r["reasks"]) for r in recordings)


def test_an_unrecorded_pointer_marks_only_the_envelopes_it_reaches(
    repo: Path, tmp_path: Path
) -> None:
    """A registry that re-exports a hand-written fixture beside recorded ones: an `unrecorded`
    entry with a pointer marks that copy hand-written, and the registry's other envelopes stay
    recorded."""
    declined = json.loads((repo / "answer-declined.json").read_text(encoding="utf-8"))
    registry = json.loads((repo / "answer-definite-fetch.json").read_text(encoding="utf-8"))
    copy = f"/exchanges/{len(registry['exchanges'])}/response/json"
    registry["exchanges"].append(declined["exchanges"][0])
    (repo / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    spec = json.loads(json.dumps(MANIFEST))
    spec["consumers"]["contract"]["unrecorded"] = ["answer-declined.json", f"registry.json#{copy}"]
    out = tmp_path / "out"
    assert _run(repo, out, spec=spec) == 0

    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    rows = {(row["source"], row["pointer"]): row for row in manifest["rows"]}
    assert rows[("registry.json", copy)]["recorded"] is False
    assert "recorded" not in rows[("registry.json", "/exchanges/0/response/json")]
    assert rows[("answer-declined.json", "/exchanges/0/response/json")]["recorded"] is False
    assert manifest["unrecorded"] == 2


def test_imports_hold_route_5s_answer_to_each_recorded_definition(
    repo: Path, tmp_path: Path
) -> None:
    """The recorded Basic health care definition imports to the dataset the importer gives
    it, keyed by the version 1 id the recording states; the same definition pinned to one
    variable answers the importer's refusal, and one the identity core cannot read is listed
    by where it is, as is a matched file that is no JSON. A change to a definition fails
    `--check`."""
    document = json.loads((repo / "answer-definite-fetch.json").read_text(encoding="utf-8"))
    recorded = document["exchanges"][0]["response"]["json"]["parts"][0]["spec"]["definition"]
    pinned = recorded["identity"] | {
        "shape": {"kind": "stat_var", "id": "Count_Person"},
        "slots": [],
    }
    unreadable = {k: v for k, v in recorded["identity"].items() if k != "slots"}
    held = {"a": {"identity": pinned}, "b": [{"identity": unreadable}]}
    (repo / "held.json").write_text(json.dumps(held), encoding="utf-8")
    (repo / "broken.json").write_text("{", encoding="utf-8")
    spec = json.loads(json.dumps(MANIFEST))
    spec["consumers"]["contract"]["imports"] = ["*.json"]
    out = tmp_path / "out"
    assert _run(repo, out, spec=spec) == 0

    imports = json.loads((out / OUT / IMPORTS_NAME).read_text(encoding="utf-8"))
    rules = runtime_rules()
    canonical = import_publishable(
        Reference(key="k", spec_id=recorded["spec_id"], definition=recorded["identity"]),
        rules.baseline,
        dict(rules.aliases),
    )
    dataset_id = mint_spec_id(canonical)
    pinned_id = spec_id_from_value(pinned)
    assert imports["imports"] == {
        recorded["spec_id"]: {"status": 201, "dataset": dataset_id},
        pinned_id: {"status": 422, "code": "pinned_variable"},
    }
    assert imports["datasets"] == {dataset_id: json.loads(canonical)}
    assert imports["invalid"] == [
        {
            "source": "held.json",
            "pointer": "/b/0/identity",
            "status": 400,
            "code": "request_invalid",
        }
    ]
    manifest = json.loads((out / OUT / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["imports"]["counts"] == {
        "imported": 1,
        "pinned_variable": 1,
        "request_invalid": 1,
    }
    assert "held.json" in manifest["imports"]["sources"]
    assert [row["source"] for row in manifest["imports"]["unreadable"]] == ["broken.json"]

    assert _run(repo, out, "--check", spec=spec) == 0
    held["a"]["identity"] = pinned | {"requested_window": {"kind": "range", "start_year": 2020}}
    (repo / "held.json").write_text(json.dumps(held), encoding="utf-8")
    assert _run(repo, out, "--check", spec=spec) == 1


def test_a_full_run_fails_on_a_surface_entry_no_consumer_fixture_applies(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of every consumer of the built-in manifest fails, writing nothing, while a
    surface entry naming a surface some consumer renders licenses no key on its fixtures;
    a run of chosen consumers cannot tell, so it passes."""
    from scripts import project_consumer_fixtures
    from scripts.replay_v1_v2 import load_approved

    monkeypatch.setattr(project_consumer_fixtures, "DEFAULT_MANIFEST", MANIFEST)
    lines: list[str] = []
    out = tmp_path / "out"
    argv = ["--out", str(out), "--repo", f"contract={repo}", "--allow-dirty"]

    assert main(argv, echo=lines.append) == 1
    assert not out.exists()
    surfaces = {"why_panel", "digest"}
    named = sorted(e.id for e in load_approved() if e.kind == "surface" and set(e.names) & surfaces)
    unused = lines[-1].removeprefix("surface entries that licensed no key: ").split(", ")
    assert unused
    assert set(unused) <= set(named)

    lines.clear()
    assert main([*argv, "--check"], echo=lines.append) == 1
    assert "new      " in lines[-2]
    assert lines[-1].startswith("surface entries that licensed no key")
    assert not out.exists()

    assert main([*argv, "--consumer", "contract"], echo=lambda _: None) == 0

    lines.clear()
    assert main([*argv, "--check"], echo=lines.append) == 3
    assert lines[-2] == "All projected files match."
    assert lines[-1].startswith("surface entries that licensed no key")
