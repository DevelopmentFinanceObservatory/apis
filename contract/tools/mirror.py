"""Stage the release contract in a checkout of the published spec-kit layout."""

import argparse
import shutil
from pathlib import Path

from check_package_data import CLIENT, CONTRACT, PACKAGES, files


def stage(target: Path) -> None:
    if not (target / "python/client-contract").is_dir():
        raise ValueError("Expected a spec-kit checkout")
    for directory in (
        "docs",
        "policies",
        "schemas",
        "registries",
        "vectors/identity",
        "vectors/units",
    ):
        shutil.copytree(CONTRACT / directory, target / directory, dirs_exist_ok=True)
    python = target / "python"
    for package in (
        "spec-kit",
        "frame-grammar",
        "descriptions",
        "provenance-docs",
        "dfo-spec-kit-components",
    ):
        for path in files(PACKAGES / package / "src").values():
            dest = python / path.relative_to(PACKAGES)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    client = python / CLIENT.relative_to(PACKAGES)
    for name, path in files(CONTRACT / "client").items():
        dest = client / name
        if name == Path("README.md"):
            dest = python / "client-contract/README.md"
        elif name == Path("scenario-source.json"):
            dest = client / "served/SOURCE.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    shutil.copyfile(CONTRACT / "openapi.json", client / "served/openapi.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    stage(parser.parse_args().target)
