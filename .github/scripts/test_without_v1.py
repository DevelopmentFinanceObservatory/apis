"""Run pytest against a disposable copy of the source tree without its v1 modules."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    entries = [
        Path(line)
        for line in (root / "v1-folders.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Empty or duplicate v1 manifest entries")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work).resolve() / "src"
        shutil.copytree(root / "src", source, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(root / "corpus", source.parent / "corpus")
        for entry in entries:
            path = source / entry.relative_to("src")
            if source not in path.resolve().parents:
                raise ValueError(f"Outside the trial source tree: {entry}")
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        env = dict(os.environ, PYTHONPATH=str(source), DFO_TEST_WITHOUT_V1="1")
        return subprocess.call([sys.executable, "-m", "pytest", *sys.argv[1:]], cwd=root, env=env)


if __name__ == "__main__":
    sys.exit(main())
