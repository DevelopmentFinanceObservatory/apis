"""Verify the data bundled in Python wheels against the contract sources."""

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
        if path.is_file() and path.suffix not in {".py", ".pyc", ".typed"}
    }


def check(source: Path, packaged: dict[Path, Path]) -> None:
    canonical = files(source)
    if not canonical or canonical.keys() != packaged.keys():
        raise SystemExit(f"{source} differs from the package: {canonical.keys() ^ packaged.keys()}")
    for name, path in canonical.items():
        if path.read_bytes() != packaged[name].read_bytes():
            raise SystemExit(f"{path} differs from {packaged[name]}")


if __name__ == "__main__":
    client = files(CLIENT)
    client[Path("README.md")] = PACKAGES / "client-contract/README.md"
    client[Path("scenario-source.json")] = client.pop(Path("served/SOURCE.json"))
    client.pop(Path("served/openapi.json"))
    check(CONTRACT / "client", client)
    for name, directory in VECTORS.items():
        check(CONTRACT / "vectors" / name, files(PACKAGES / directory))
