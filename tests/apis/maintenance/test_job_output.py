"""Every one-off job prints its failures through `job_output`, checked on the source, and that
module prints no value an exception quotes."""

import ast
import importlib
import logging
import re
import threading
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel
from pydantic_settings import BaseSettings

from dfo_apis.datasets.serving.builds.share_holds import slot_digest, slot_holder
from dfo_data_tools.platform.telemetry.job_output import (
    JobRefusal,
    failure_text,
    job_entry,
    job_step,
    key_digest,
)

_REPO = Path(__file__).parents[3]
_SRC = _REPO / "src"
_MARKER = "marker-7f3a"

# This job reads the graph and Spanner and opens neither store, so it holds no caller's row.
_NO_STORE = {"dfo_apis.graph.release_documents", "dfo_apis.graph.doors.release_documents"}


def test_both_graph_document_entry_points_run_the_same_job():
    from dfo_apis.graph import release_documents
    from dfo_apis.graph.doors import release_documents as legacy

    assert legacy.main is release_documents.main
    assert legacy.prepare is release_documents.prepare
    assert legacy.prepare_catalogue is release_documents.prepare_catalogue


def _module(path: Path) -> str:
    return ".".join(path.relative_to(_SRC).with_suffix("").parts)


def _entry_blocks() -> dict[str, ast.If]:
    """The `if __name__ == "__main__":` block of each `dfo_apis` module that has one."""
    return {
        _module(path): node
        for path in (_SRC / "dfo_apis").rglob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)
    }


def _entry_modules() -> set[str]:
    scripts = tomllib.loads((_REPO / "pyproject.toml").read_text())["project"]["scripts"]
    deployed = re.findall(
        r"-m[, ](dfo_apis[\w.]+)",
        "".join(
            path.read_text()
            for path in (_REPO / "justfile", *(_REPO / ".github/workflows").glob("*.yml"))
        ),
    )
    named = {target.split(":")[0] for target in scripts.values()} | set(deployed)
    return (named | set(_entry_blocks())) - _NO_STORE


def test_every_job_entry_point_is_a_job_entry():
    modules = _entry_modules()
    assert {"dfo_apis.maintenance.cli", "dfo_apis.stores.database.migrate"} <= modules
    bare = {
        name for name in modules if not hasattr(importlib.import_module(name).main, "is_job_entry")
    }
    assert bare == set()
    blocks = _entry_blocks()
    assert {
        name: ast.unparse(blocks[name].body) if name in blocks else None
        for name in modules
        if name in blocks
        and [ast.unparse(line) for line in blocks[name].body] != ["sys.exit(main())"]
    } == {}


def _job_modules() -> list[Path]:
    return sorted(
        {
            *(_SRC / "dfo_apis/maintenance").rglob("*.py"),
            *(_SRC / f"{name.replace('.', '/')}.py" for name in _entry_modules()),
        }
    )


def _caught(handler: ast.ExceptHandler) -> Iterator[tuple[ast.AST, ast.AST]]:
    """Each use of the handler's exception, or of a name it is assigned to, with its parent."""
    names = {handler.name}
    for node in ast.walk(handler):
        if isinstance(node, ast.Assign) and ast.unparse(node.value) == handler.name:
            names |= {target.id for target in node.targets if isinstance(target, ast.Name)}
    for parent in ast.walk(handler):
        for child in ast.iter_child_nodes(parent):
            if isinstance(child, ast.Name) and child.id in names:
                yield parent, child


def _prints_an_exception(source: str) -> list[int]:
    """The lines that turn an exception into text, or read its arguments, without `job_output`."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr.startswith(("format_exc", "print_exc")):
            found.append(node.lineno)
        if not isinstance(node, ast.ExceptHandler) or node.name is None:
            continue
        for parent, use in _caught(node):
            named = ast.unparse(parent.func) if isinstance(parent, ast.Call) else ""
            if (
                isinstance(parent, ast.FormattedValue)
                or named in {"str", "repr", "format", "print", "emit"}
                or (isinstance(parent, ast.Attribute) and parent.attr in {"args", "errors", "json"})
                or (isinstance(parent, ast.keyword) and parent.arg != "exc_info")
            ):
                found.append(use.lineno)
    return found


def test_no_job_module_prints_an_exception_itself():
    modules = _job_modules()
    assert len(modules) > 20
    found = {_module(path): _prints_an_exception(path.read_text()) for path in modules}
    assert {name: lines for name, lines in found.items() if lines} == {}


@pytest.mark.parametrize(
    "use",
    [
        "print(f'{exc}')",
        "emit('x', error=str(exc))",
        "emit('x', error=repr(exc))",
        "emit('x', error=exc)",
        "emit('x', error=exc.args[0])",
        "emit('x', error=traceback.format_exc())",
        "held = exc\n    print(held)",
    ],
)
def test_the_source_check_finds_each_way_to_print_an_exception(use: str):
    assert _prints_an_exception(f"try:\n    run()\nexcept Exception as exc:\n    {use}\n")


class _Row(BaseModel):
    count: int


class _JobSettings(BaseSettings):
    job_output_test_count: int


def _nested() -> None:
    try:
        int(_MARKER)
    except ValueError as exc:
        raise RuntimeError(f"cannot read: {exc}") from exc


def _unchained() -> None:
    try:
        int(_MARKER)
    except ValueError as exc:
        raise RuntimeError(f"cannot read: {exc}") from None


def _grouped() -> None:
    raise ExceptionGroup("two reads failed", [ValueError(_MARKER), KeyError(_MARKER)])


@pytest.mark.parametrize(
    ("fail", "stated"),
    [
        (lambda: int(_MARKER), "ValueError"),
        (lambda: {}[_MARKER], "KeyError"),
        (lambda: _Row.model_validate({"count": _MARKER}), "_Row int_parsing"),
        (_nested, "ValueError"),
        (_unchained, "RuntimeError"),
        (_grouped, "KeyError"),
    ],
    ids=["conversion", "key", "validation", "cause", "unchained", "group"],
)
@pytest.mark.parametrize("how", ["raised", "logged", "argument", "thread"])
def test_a_value_an_exception_quotes_reaches_no_output(
    capfd: pytest.CaptureFixture[str], fail: Callable[[], object], stated: str, how: str
):
    logger = logging.getLogger("a.library")

    @job_entry
    def main() -> int:
        if how == "raised":
            with job_step("the step"):
                fail()
        elif how == "thread":
            thread = threading.Thread(target=fail)
            thread.start()
            thread.join()
        else:
            try:
                fail()
            except Exception as exc:
                if how == "logged":
                    logger.exception("a read failed")
                else:
                    logger.warning("a read failed: %r", exc)
        return 0

    assert main() == (1 if how == "raised" else 0)
    out, err = capfd.readouterr()
    assert _MARKER not in out + err
    assert stated in err
    assert ("the step" in err) == (how == "raised")


def test_a_settings_error_names_the_setting_and_not_its_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JOB_OUTPUT_TEST_COUNT", _MARKER)
    with pytest.raises(ValueError) as raised:
        _JobSettings()
    text = failure_text(raised.value)
    assert "job_output_test_count int_parsing" in text
    assert _MARKER not in text


@pytest.mark.parametrize(
    ("exc", "stated"),
    [
        (JobRefusal("--flag is unknown"), "JobRefusal: --flag is unknown"),
        (OSError(28, "No space left on device"), "OSError: [Errno 28] No space left on device"),
        (RuntimeError("the lease was lost"), "RuntimeError: the lease was lost"),
    ],
    ids=["refusal", "system", "ordinary"],
)
def test_an_ordinary_error_keeps_its_message(exc: Exception, stated: str):
    assert failure_text(exc) == stated


def test_a_share_is_named_by_a_digest_too_short_to_give_its_id():
    share, component = key_digest("share", "ShareAaa"), key_digest("component", "ShareAaa")

    assert (len(share), len(component)) == (4, 16)
    assert slot_digest(slot_holder("ShareAaa", 2).id) == f"{share} slot 2"


def test_an_exit_status_passes_through():
    @job_entry
    def main() -> int:
        raise SystemExit(4)

    with pytest.raises(SystemExit) as left:
        main()
    assert left.value.code == 4
