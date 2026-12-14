"""Recreate neighbouring package sources when preparing standalone installs."""

from pathlib import Path

SIBLINGS = {
    "frame-grammar": ("dfo-spec-kit", "spec-kit"),
    "dfo-spec-kit-components": ("dfo-spec-kit-descriptions", "descriptions"),
}


def standalone_sources(staging: Path) -> None:
    for distribution, (dependency, sibling) in SIBLINGS.items():
        path = staging / "python" / distribution / "pyproject.toml"
        with path.open("a") as manifest:
            manifest.write(
                f'\n[tool.uv.sources]\n{dependency} = {{ path = "../{sibling}", editable = true }}\n'
            )


if __name__ == "__main__":
    import sys

    standalone_sources(Path(sys.argv[1]))
