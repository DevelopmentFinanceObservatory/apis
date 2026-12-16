"""`WriteGrant` is the only way to a create or a copy: a writer that passes none fails the type
check, and no service module but `write_grants` constructs one."""

import ast
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[4] / "src"
_ISSUER = _SRC / "dfo_apis" / "stores" / "database" / "write_grants.py"
_UNREGISTERED_WRITER = """
from dfo_apis.stores.artifacts.named import NamedCopies, NamedObjects


def write(objects: NamedObjects, copies: NamedCopies) -> None:
    with objects.create("cv_x/a.csv", content_type="text/csv") as sink:
        sink.write(b"")
    copies.copy("cv_x/a.csv", size=0, sha256="")
"""


def test_a_writer_without_a_grant_fails_the_type_check(tmp_path):
    ty = shutil.which("ty", path=str(Path(sys.executable).parent))
    if ty is None:
        pytest.skip("ty is not installed beside the interpreter")
    (tmp_path / "writer.py").write_text(_UNREGISTERED_WRITER)

    checked = subprocess.run(
        [ty, "check", "--python", sys.prefix, "--output-format", "concise", "writer.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    missing = [line for line in checked.stdout.splitlines() if "missing-argument" in line]
    assert checked.returncode == 1
    assert [line.split(":")[1] for line in missing] == ["6", "8"]
    assert all("`grant`" in line for line in missing)


def test_only_write_grants_constructs_a_grant():
    constructors = sorted(
        str(path.relative_to(_SRC))
        for path in _SRC.rglob("*.py")
        if path != _ISSUER
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path)))
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "WriteGrant")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "WriteGrant")
        )
    )

    assert constructors == []
