"""The identity rules files only move forward: the cutover taxonomy is frozen, the working
taxonomy only grows, and the alias table keeps every row with its first name and keys no
first name."""

import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest
import validate_identity_rules as check

_BASELINE = {"country/SEN_NEW": "country/SEN"}


def _packed(taxonomy: dict, *, level: int = 9) -> bytes:
    return gzip.compress(json.dumps(taxonomy, sort_keys=True).encode(), compresslevel=level)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({}, "was removed"),
        ({"country/SEN_NEW": "country/SN"}, "changed its first name"),
        ({**_BASELINE, "country/SEN": "country/SN"}, "first names of other rows"),
        ({**_BASELINE, "country/KEN_NEW": "country/SEN_NEW"}, "first names of other rows"),
    ],
    ids=["removed", "changed", "first-name-key", "chained"],
)
def test_an_alias_table_that_does_not_only_grow_is_refused(table, message):
    with pytest.raises(ValueError, match=message):
        check.added_keys(table, _BASELINE)


def test_an_added_later_name_is_listed_for_the_graph_read():
    table = {**_BASELINE, "country/KEN_NEW": "country/KEN"}
    assert check.added_keys(table, _BASELINE) == ["country/KEN_NEW"]
    assert check.added_keys(_BASELINE, _BASELINE) == []


@pytest.mark.parametrize(
    "key",
    ["Person", "age", "dc/base/Survey", "dc/base/Survey_2020", "Years15Onwards"],
    ids=["five-tuple-member", "property", "dataset", "member-provenance", "fixed-binding"],
)
def test_an_added_key_the_working_taxonomy_states_is_refused(small_taxonomy, key):
    """A name the taxonomy states is a node some stored identity can name, now or since the
    graph dropped it, so it can never become a later name."""
    stated = copy.deepcopy(small_taxonomy)
    family = stated["families"][0]
    family.update(
        datasets=["dc/base/Survey"],
        members={"dc/base/Survey_2020": "dc/base/Survey"},
        invariants={"age": "Years15Onwards"},
    )
    held = check.taxonomy_names(check.Taxonomy.model_validate(stated))

    with pytest.raises(ValueError, match="names the working taxonomy states"):
        check.added_keys({**_BASELINE, key: "country/KEN"}, _BASELINE, held=held)
    assert check.added_keys({**_BASELINE, "country/KEN_NEW": "country/KEN"}, _BASELINE, held=held)


def _bound(taxonomy: dict) -> dict:
    bound = copy.deepcopy(taxonomy)
    bound["families"][0]["invariants"] = {"age": "Years15Onwards"}
    return bound


def _dropped(taxonomy: dict) -> dict:
    return {**taxonomy, "families": taxonomy["families"][:1]}


@pytest.mark.parametrize(
    ("changed", "file", "message"),
    [
        pytest.param(_bound, "cutover", "is frozen", id="changed-cutover-binding"),
        pytest.param(_bound, "working", "must extend", id="changed-working-binding"),
        pytest.param(_dropped, "working", "must extend", id="removed-working-family"),
    ],
)
def test_a_taxonomy_change_that_can_move_a_stored_id_is_refused(
    small_taxonomy, changed, file, message
):
    base = _packed(small_taxonomy)
    head = {"cutover": base, "working": base, file: _packed(changed(small_taxonomy))}

    with pytest.raises(ValueError, match=message):
        check.check_taxonomy(
            cutover=head["cutover"], working=head["working"], base_cutover=base, base_working=base
        )


def test_a_new_family_or_a_recompressed_file_passes(small_taxonomy):
    grown = copy.deepcopy(small_taxonomy)
    grown["families"].append({**grown["families"][0], "id": "@Event|count|measuredValue||"})
    grown["families"][-1]["five_tuple"] = "Event|count|measuredValue||"
    base = _packed(small_taxonomy)

    check.check_taxonomy(
        cutover=_packed(small_taxonomy, level=1),
        working=_packed(grown),
        base_cutover=base,
        base_working=base,
    )


def _stated(taxonomy: dict) -> dict:
    """`taxonomy` with its first family stating one of every kind of name the alias check
    collects (`taxonomy_names`)."""
    stated = copy.deepcopy(taxonomy)
    stated["families"][0].update(
        datasets=["dc/base/Survey"],
        members={"dc/base/Survey_2020": "dc/base/Survey"},
        invariants={"age": "Years18Onwards"},
        properties=["age", "sex"],
        key_sets=[["age"], ["age", "sex"]],
        variables=[0],
    )
    stated["variables"] = [{"age": "Years0To14"}]
    stated["expansions"] = {"Years15Onwards": ["Years15To64", "Years65Onwards"]}
    return stated


def _without(change):
    def removed(taxonomy: dict) -> dict:
        head = copy.deepcopy(taxonomy)
        change(head, head["families"][0])
        return head

    return removed


_REMOVALS = {
    "family": _without(lambda t, f: t["families"].pop(0)),
    "property": _without(lambda t, f: f.update(properties=["age"], key_sets=[["age"]])),
    "dataset": _without(lambda t, f: f.update(datasets=[], members={})),
    "member-provenance": _without(lambda t, f: f.update(members={})),
    "fixed-binding": _without(lambda t, f: f.update(invariants={})),
    "variable": _without(lambda t, f: (f.update(variables=[]), t.update(variables=[]))),
    "expansion-code": _without(lambda t, f: t["expansions"]["Years15Onwards"].pop()),
    "expansion": _without(lambda t, f: t.update(expansions={})),
}


@pytest.mark.parametrize("kind", list(_REMOVALS))
def test_a_working_file_that_drops_a_name_the_alias_check_collects_is_refused(small_taxonomy, kind):
    """Every kind of name the alias check collects survives a working file the check passes,
    so its list only grows."""
    base = _stated(small_taxonomy)
    head = _REMOVALS[kind](base)
    collected = check.taxonomy_names
    assert collected(check.Taxonomy.model_validate(base)) - collected(
        check.Taxonomy.model_validate(head)
    )

    with pytest.raises(ValueError, match="must extend"):
        check.check_taxonomy(
            cutover=_packed(base),
            working=_packed(head),
            base_cutover=_packed(base),
            base_working=_packed(base),
        )


def test_a_working_file_that_changes_an_expansion_is_refused(small_taxonomy):
    base = _stated(small_taxonomy)
    head = copy.deepcopy(base)
    head["expansions"] = {"Years15To64": ["Years15Onwards", "Years65Onwards"]}

    with pytest.raises(ValueError, match="drops an expansion"):
        check.check_taxonomy(
            cutover=_packed(base),
            working=_packed(head),
            base_cutover=_packed(base),
            base_working=_packed(base),
        )


@pytest.fixture
def checkout(tmp_path, small_taxonomy) -> Path:
    """A git checkout of the rules files and the tool, with one commit."""

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("config", "commit.gpgsign", "false")
    tool = tmp_path / "contract/tools/validate_identity_rules.py"
    tool.parent.mkdir(parents=True)
    tool.write_bytes(Path(check.__file__).read_bytes())
    (tmp_path / check.TAXONOMY).mkdir(parents=True)
    (tmp_path / check.TABLE).write_text(json.dumps(_BASELINE))
    for path in (check.CUTOVER, check.WORKING):
        (tmp_path / path).write_bytes(_packed(small_taxonomy))
    git("add", ".")
    git("commit", "-qm", "base")
    return tmp_path


def _run(checkout: Path, baseline: str = "HEAD") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "contract/tools/validate_identity_rules.py", "--baseline", baseline],
        cwd=checkout,
        capture_output=True,
        text=True,
    )


def test_the_command_passes_an_unchanged_checkout(checkout):
    assert _run(checkout).returncode == 0


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        pytest.param(lambda root: (root / check.TABLE).write_text("{}"), "was removed", id="row"),
        pytest.param(lambda root: (root / check.TABLE).unlink(), "aliases.json", id="no-table"),
        pytest.param(lambda root: None, "bad-ref", id="no-baseline"),
    ],
)
def test_the_command_fails_closed(checkout, broken, message):
    broken(checkout)

    result = _run(checkout, "bad-ref" if message == "bad-ref" else "HEAD")

    assert result.returncode == 1
    assert message in result.stderr
