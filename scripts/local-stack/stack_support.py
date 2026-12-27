"""Shared, local-only smoke helpers."""

import subprocess
from pathlib import Path

COMPOSE_FILE = Path(__file__).with_name("compose.yaml")


class SmokeFailure(Exception):
    pass


def _psql(sql: str) -> str:
    """`sql` run as the migrator on the stack's datasets database; its unaligned output."""
    command = [
        *("docker", "compose", "-f", str(COMPOSE_FILE), "exec", "-T", "postgres"),
        *("psql", "-v", "ON_ERROR_STOP=1", "-U", "dfo_local_migrator", "-d", "datasets"),
        *("-tAc", sql),
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SmokeFailure(f"psql answered {done.returncode}: {done.stderr}")
    return done.stdout.strip()
