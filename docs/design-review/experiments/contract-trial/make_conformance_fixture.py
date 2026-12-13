"""Write fixtures/R01.json, the world of test_trial_conformance.py.

Run: /home/user/apis/.venv/bin/python make_conformance_fixture.py

R01 holds four datasets, each for one case of 05 section 4 that the task worlds T01 to T16 do not
reach: an edit that is applied for real (roles merge by key, `clear`), a rebuild that ends as a
job whose `result` carries `requested`, `rows_changed` and `changed`, the same with the old
digest unknown, and a version of 501 series.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "fixtures" / "R01.json"


def ident(prefix: str, name: str) -> str:
    return prefix + hashlib.sha256(name.encode()).hexdigest()[:32]


def definition(provider: str, recipient: str) -> dict:
    return {
        "identity_version": 2,
        "shape": {"measure": "dc/topic/ODA"},
        "roles": {"provider": [provider], "recipient": [recipient]},
        "window": {"kind": "range", "from": 2022, "to": 2022},
        "unit": {"currency": "USD", "prices": "current"},
        "facets": {"provenance": "dc/s/OECD_DAC2a"},
    }


def version(sid: str, sentence: str, points: dict, **members) -> dict:
    return {
        "dataset": sid,
        "sentence": sentence,
        "points": points,
        "unit": "USD current",
        "source": "OECD DAC2a",
        "level": "compiled",
        "licence": "OECD terms",
        "built_at": "2026-12-02T03:10:00Z",
        "expires_at": "2027-01-01T03:10:00Z",
        "state": "available",
        "kept": False,
        "files": ["csv", "parquet"],
        **members,
    }


def rebuilt_dataset(name: str, old_points: dict | None) -> tuple[str, dict, dict]:
    """A dataset whose rebuild of an expired version ends as a job, and its two versions."""
    sid, old, new = ident("spec_", name), ident("cv_", f"{name}/old"), ident("cv_", f"{name}/new")
    sentence = f"Aid to Kenya, 2022, from OECD DAC2a ({name})."
    expired = version(
        sid,
        sentence,
        old_points or {},
        built_at="2026-10-20T03:10:00Z",
        expires_at="2026-11-19T03:10:00Z",
        state="expired",
    )
    if old_points is None:
        del expired["points"]  # the old digest is unknown
    current = version(
        sid,
        sentence,
        {"Kenya": [["2022", 110]]},
        built_at="2026-12-12T11:59:00Z",
        expires_at="2027-01-11T11:59:00Z",
        changed=["source_revision"],
    )
    dataset = {
        "sentence": sentence,
        "definition": definition("country/DEU", "country/KEN"),
        "newest": None,
        "versions": [old, new],
        "stale": False,
        "request": {"kind": "job", "finish_on_read": 2, "version": new, "retry_after": 3},
        "rows_estimated": 1000,
    }
    return sid, dataset, {old: expired, new: current}


def build() -> dict:
    roles = ident("spec_", "roles")
    roles_cv = ident("cv_", "roles/version")
    big = ident("spec_", "big")
    big_cv = ident("cv_", "big/version")
    datasets = {
        roles: {
            "sentence": "Official development assistance from Germany to Kenya, 2022, in current "
            "US dollars, from OECD DAC2a.",
            "definition": definition("country/DEU", "country/KEN"),
            "newest": roles_cv,
            "versions": [roles_cv],
            "stale": False,
            "request": {"kind": "stored"},
            "members": {
                "count": 2,
                "items": [
                    {"id": "country/DEU", "label": "Germany"},
                    {"id": "country/KEN", "label": "Kenya"},
                ],
            },
            "options": {
                "recipient": [
                    {"id": f"country/{c}", "label": n, "coverage": {"from": 1960, "to": 2023}}
                    for c, n in [
                        ("KEN", "Kenya"),
                        ("UGA", "Uganda"),
                        ("TZA", "Tanzania"),
                        ("ETH", "Ethiopia"),
                        ("RWA", "Rwanda"),
                    ]
                ]
            },
        },
        big: {
            "sentence": "Aid from every DAC member to every recipient, 2021 to 2022.",
            "definition": definition("dc/g/DAC", "dc/g/ODA_Recipients"),
            "newest": big_cv,
            "versions": [big_cv],
            "stale": False,
            "request": {"kind": "stored"},
        },
    }
    versions = {
        roles_cv: version(
            roles,
            datasets[roles]["sentence"],
            {"Germany to Kenya": [["2022", 301250000]]},
        ),
        big_cv: version(
            big,
            datasets[big]["sentence"],
            {f"Pair {n:03d}": [["2021", 100 + n], ["2022", 200 + n]] for n in range(1, 502)},
        ),
    }
    names = {}
    for name, old in (("changed", {"Kenya": [["2022", 100]]}), ("unknown", None)):
        sid, dataset, pair = rebuilt_dataset(name, old)
        datasets[sid] = dataset
        versions.update(pair)
        names[name] = {"dataset": sid, "old": dataset["versions"][0], "new": dataset["versions"][1]}
    return {
        "task": "R01",
        "words": "Conformance world: real edits, rebuild jobs, 501 series.",
        "apply_edits": True,
        "labels": {
            "country/DEU": "Germany",
            "country/KEN": "Kenya",
            "country/UGA": "Uganda",
            "country/FRA": "France",
        },
        "ids": {
            "roles": roles,
            "roles_cv": roles_cv,
            "big": big,
            "big_cv": big_cv,
            **{f"{k}_{m}": v[m] for k, v in names.items() for m in v},
        },
        "answers": [],
        "datasets": datasets,
        "versions": versions,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.name}")
