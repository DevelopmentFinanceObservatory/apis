"""`scripts/migrate_corpus_tags.py`: text edits of every tags style, idempotent."""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.migrate_corpus_tags as m

BEFORE = """\
# A comment the migration keeps.
- id: inline
  query: imputed rent in Kenya  # theme: economy stays outside tags
  why: 'theme: economy in a why stays.'
  tags: {theme: economy, entity: group, door: raw_text}
  expect: {definite: {}}

- id: inline-list
  query: q
  why: w
  tags: {theme: [economy, health], entity: region_group}
  expect: {definite: {}}

- id: flow-block
  query: q
  why: w
  tags:
    {
      theme: population,
      directional_flow: na,
      probe: [stability],
    }
  expect: {definite: {}}

- id: block
  query: q
  why: w
  tags:
    directional_flow: na
    conjunction: none
    topic: currency
  expect: {definite: {}}

- id: inline-dropped
  query: q
  why: w
  tags: {directional_flow: na, conjunction: none}
  expect: {definite: {}}
"""

AFTER = """\
# A comment the migration keeps.
- id: inline
  query: imputed rent in Kenya  # theme: economy stays outside tags
  why: 'theme: economy in a why stays.'
  tags: {theme: macro, entity: region_group, door: raw_text}
  expect: {definite: {}}

- id: inline-list
  query: q
  why: w
  tags: {theme: [macro, health], entity: region_group}
  expect: {definite: {}}

- id: flow-block
  query: q
  why: w
  tags:
    {
      theme: demography,
      probe: [stability],
    }
  expect: {definite: {}}

- id: block
  query: q
  why: w
  tags:
    conjunction: none
    unit: currency
  expect: {definite: {}}

- id: inline-dropped
  query: q
  why: w
  tags: {conjunction: none}
  expect: {definite: {}}
"""


def test_every_tags_style_migrates_and_a_second_run_changes_nothing():
    migrated, changed = m.migrate_file(BEFORE)
    assert (migrated, changed) == (AFTER, 5)
    assert m.migrate_file(migrated) == (AFTER, 0)


@pytest.mark.parametrize(
    "tags",
    [
        "  tags:\n    topic: currency\n    unit: default\n",
        "  tags:\n    topic: language\n",
        "  tags: {directional_flow: both}\n",
    ],
)
def test_a_value_the_migration_would_lose_stops_it(tags):
    with pytest.raises(m.MigrationError):
        m.migrate_file(f"- id: x\n{tags}  expect: {{definite: {{}}}}\n")


def test_main_rewrites_only_files_that_change(tmp_path: Path):
    changing, steady = tmp_path / "a.yaml", tmp_path / "b.yaml"
    changing.write_text(BEFORE)
    steady.write_text(AFTER)
    mtime = steady.stat().st_mtime_ns
    assert m.main([str(changing), str(steady)]) == 0
    assert changing.read_text() == AFTER
    assert steady.stat().st_mtime_ns == mtime


def test_a_stop_writes_no_file(tmp_path: Path):
    changing, stopping = tmp_path / "a.yaml", tmp_path / "b.yaml"
    changing.write_text(BEFORE)
    stopping.write_text("- id: x\n  tags: {topic: language}\n  expect: {definite: {}}\n")
    assert m.main([str(changing), str(stopping)]) == 1
    assert changing.read_text() == BEFORE
