"""Make an empty run directory holding one `dfo` command for a trial world.

Usage: python make_run.py <task id> <run label> [--port 8765]

Creates <output-dir>/<task>-<label>/dfo, a shell script that calls dfo_tool.py with that world's base URL, and prints the directory.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", help="T01 to T16, V01 to V03")
    parser.add_argument("label", help="letters and digits, such as h1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--steps-name", choices=("run_steps", "analyze", "derive"), default="run_steps"
    )
    parser.add_argument("--chart-name", choices=("chart", "create_component"), default="chart")
    ns = parser.parse_args()
    if not (HERE / "fixtures" / f"{ns.task}.json").exists():
        sys.exit(f"no fixture for task {ns.task}")
    if not re.fullmatch(r"[A-Za-z0-9]+", ns.label):
        sys.exit("the run label takes letters and digits only")
    world = f"{ns.task}-{ns.label}"
    folder = ns.output_dir / world
    if folder.exists():
        sys.exit(f"{folder} exists already; pick another run label")
    folder.mkdir(parents=True)
    script = folder / "dfo"
    script.write_text(
        "#!/bin/sh\n"
        f'exec {shlex.quote(PY)} {shlex.quote(str(HERE / "dfo_tool.py"))} --base http://127.0.0.1:{ns.port}/w/{world} --steps-name {ns.steps_name} --chart-name {ns.chart_name} "$@"\n'
    )
    script.chmod(0o755)
    print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
