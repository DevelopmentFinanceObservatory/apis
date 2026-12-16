#!/usr/bin/env python3
"""Move eval case tags onto the closed vocabulary `dfo_apis.search.eval.corpus.cases.Tags` validates.

The script edits each file's text in place, so comments, quoting and the inline or block
style of every `tags` mapping survive; it never loads and dumps YAML. It touches only the
lines of a case's `tags` mapping, and is idempotent: a second run changes nothing.

- `theme: economy` becomes `theme: macro` and `theme: population` becomes
  `theme: demography`; `entity: group` becomes `entity: region_group`.
- `directional_flow` (always `na`) is dropped.
- `topic: currency` becomes `unit: currency`. A mapping that already sets `unit` stops the
  script, since one of the two values would be lost.

Tags stay out of `expectation_hash`, so the migration moves no case's hash.

    uv run python scripts/migrate_corpus_tags.py                 # every corpus/*.yaml
    uv run python scripts/migrate_corpus_tags.py path/to/a.yaml  # named files
"""

import argparse
import logging
import re
import sys
from pathlib import Path

CORPUS_DIR = Path(__file__).parent.parent / "corpus"

FOLDS: dict[str, dict[str, str]] = {
    "theme": {"economy": "macro", "population": "demography"},
    "entity": {"group": "region_group"},
}
DROPPED_AXIS = "directional_flow"
RENAMED_AXIS = ("topic", "unit")
RENAMED_VALUES = frozenset({"currency"})

_TAGS_HEADER = re.compile(r"^(?P<indent>[ \t]*)tags:")
_VALUE = r"(?P<value>\[[^\]]*\]|[A-Za-z0-9_]+)"
_DROPPED_LINE = re.compile(rf"^[ \t]*{DROPPED_AXIS}:[ \t]*na[ \t]*,?[ \t]*\n", re.MULTILINE)
_DROPPED_INLINE = (
    re.compile(rf",[ \t]*{DROPPED_AXIS}:[ \t]*na(?=[ \t]*[,}}])"),
    re.compile(rf"(?<=[{{\s]){DROPPED_AXIS}:[ \t]*na[ \t]*,[ \t]*"),
)

log = logging.getLogger("migrate_corpus_tags")


class MigrationError(Exception):
    """A tags mapping the script cannot migrate without losing a value."""


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def tag_regions(lines: list[str]) -> list[tuple[int, int]]:
    """The ``[start, end)`` line ranges of every ``tags`` mapping: its header line and the
    non-blank lines indented deeper than it."""
    regions = []
    index = 0
    while index < len(lines):
        header = _TAGS_HEADER.match(lines[index])
        if header is None:
            index += 1
            continue
        end = index + 1
        while (
            end < len(lines) and lines[end].strip() and _indent(lines[end]) > _indent(lines[index])
        ):
            end += 1
        regions.append((index, end))
        index = end
    return regions


def _fold(axis: str, folds: dict[str, str], text: str) -> str:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){axis}:(?P<space>[ \t]*){_VALUE}")

    def replace(match: re.Match[str]) -> str:
        value = re.sub(
            r"[A-Za-z0-9_]+",
            lambda word: folds.get(word.group(), word.group()),
            match.group("value"),
        )
        return f"{axis}:{match.group('space')}{value}"

    return pattern.sub(replace, text)


def _drop(text: str) -> str:
    text = _DROPPED_LINE.sub("", text)
    for pattern in _DROPPED_INLINE:
        text = pattern.sub("", text)
    if re.search(rf"(?<![A-Za-z0-9_]){DROPPED_AXIS}:", text):
        raise MigrationError(f"{DROPPED_AXIS} with a value other than na: {text.strip()}")
    return text


def _rename(text: str) -> str:
    old, new = RENAMED_AXIS
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){old}:(?P<space>[ \t]*){_VALUE}")
    match = pattern.search(text)
    if match is None:
        return text
    if match.group("value") not in RENAMED_VALUES:
        raise MigrationError(f"{old}: {match.group('value')} has no {new} value")
    if re.search(rf"(?<![A-Za-z0-9_]){new}:", text):
        raise MigrationError(f"{old}: {match.group('value')} beside an existing {new}")
    return pattern.sub(lambda m: f"{new}:{m.group('space')}{m.group('value')}", text)


def migrate_tags(text: str) -> str:
    """Return one ``tags`` mapping's text on the closed vocabulary."""
    for axis, folds in FOLDS.items():
        text = _fold(axis, folds, text)
    return _rename(_drop(text))


def migrate_file(text: str) -> tuple[str, int]:
    """Return the file's text with every ``tags`` mapping migrated, and how many changed."""
    lines = text.splitlines(keepends=True)
    changed = 0
    for start, end in reversed(tag_regions(lines)):
        region = "".join(lines[start:end])
        migrated = migrate_tags(region)
        if migrated != region:
            changed += 1
            lines[start:end] = migrated.splitlines(keepends=True)
    return "".join(lines), changed


def main(argv: list[str] | None = None) -> int:
    """Migrate the named files, or every case file under ``corpus/``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)
    paths = args.paths or sorted(CORPUS_DIR.glob("*.yaml"))
    # Migrate every file before writing any, so a stop leaves the corpus untouched.
    results: list[tuple[Path, str, int]] = []
    for path in paths:
        try:
            migrated, changed = migrate_file(path.read_text(encoding="utf-8"))
        except MigrationError as exc:
            log.error("%s: %s; no file written", path, exc)
            return 1
        results.append((path, migrated, changed))
    for path, migrated, changed in results:
        if changed:
            path.write_text(migrated, encoding="utf-8")
        log.info("%s: %d tags mapping(s) changed", path, changed)
    total = sum(changed for _, _, changed in results)
    log.info("%d tags mapping(s) changed in %d file(s)", total, len(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
