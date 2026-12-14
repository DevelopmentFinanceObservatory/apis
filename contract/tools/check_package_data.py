"""Generate or check the wheel resources owned by the contract."""

import argparse
import shutil
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1]
PACKAGES = CONTRACT.parent / "packages"
CLIENT = PACKAGES / "client-contract/src/dfo_client_contract"
VECTORS = {
    "frame": "frame-grammar/src/dfo_frame_grammar/vectors/frame",
    "rolling": "frame-grammar/src/dfo_frame_grammar/vectors/rolling",
    "descriptions": "descriptions/src/dfo_descriptions/vectors",
    "provenance-docs": "provenance-docs/src/dfo_provenance_docs/vectors",
}


def files(directory: Path) -> dict[Path, Path]:
    return {
        path.relative_to(directory): path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix not in {".py", ".pyc", ".typed"}
        and "__pycache__" not in path.parts
    }


def sync(source: Path, destination: Path, *, write: bool, client: bool = False) -> None:
    expected = files(source)
    if not expected:
        raise ValueError(f"No data in {source}")
    actual = files(destination)
    if client:
        schema = source.parent / "openapi.json"
        if not schema.is_file() or Path("served/openapi.json") in expected:
            raise ValueError(f"Expected a single schema at {schema}")
        expected[Path("served/openapi.json")] = schema
        actual[Path("README.md")] = destination.parents[1] / "README.md"
    for name in sorted(expected.keys() | actual.keys()):
        target = actual.get(name, destination / name)
        origin = expected.get(name)
        if origin and target.is_file() and target.read_bytes() == origin.read_bytes():
            continue
        if not write:
            raise SystemExit(f"{target} is stale. Run check_package_data.py --write")
        if origin is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)


def run(*, write: bool = False) -> None:
    sync(CONTRACT / "client", CLIENT, write=write, client=True)
    for name, directory in VECTORS.items():
        sync(CONTRACT / "vectors" / name, PACKAGES / directory, write=write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh generated package data")
    run(write=parser.parse_args().write)
