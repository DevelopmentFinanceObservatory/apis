"""Write fixtures/R01.json, the world of test_trial_conformance.py.

Run: /home/user/apis/.venv/bin/python make_conformance_fixture.py

R01 holds five datasets, each for one case of 05 section 4 that the task worlds T01 to T16 do not
reach: an edit that is applied for real (roles merge by key, `clear`), a rebuild that ends as a
job whose `result` carries `requested`, `rows_changed` and `changed`, the same with the old
digest unknown, the same ending within the request, and a version of 501 series. It also holds a permanent version (a citation made it
so) and three answers for the MCP page of an answer: one definite part with alternatives, open
axes and a licence, one `no_data` part with `nearest` and `alternate` alternatives, and the six-part
answer of 05 section 4 with alternatives of every relation in every part.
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


def rebuilt_dataset(
    name: str, old_points: dict | None, *, inline: bool = False
) -> tuple[str, dict, dict]:
    """A dataset whose rebuild of an expired version ends as a job, or within the request when
    `inline`, and its two versions."""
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
        "request": (
            {"kind": "build", "version": new}
            if inline
            else {"kind": "job", "finish_on_read": 2, "version": new, "retry_after": 3}
        ),
        "rows_estimated": 1000,
    }
    return sid, dataset, {old: expired, new: current}


def dataset_ref(name: str) -> dict:
    sid = ident("spec_", name)
    return {"id": sid, "href": f"/v2/datasets/{sid}"}


def alternatives_of(name: str, status: str) -> list[dict]:
    """The alternatives of a part, with more than one of a relation so the MCP page has a cut to
    make. A definite part has `measure` and `related` readings and scope options on two axes, one of
    them active on each. A `no_data` part has `nearest` and `alternate` readings (05 section 5)."""
    if status == "no_data":
        out: list[dict] = [
            {
                "relation": "nearest",
                "label": f"Nearest {n}",
                "sentence": f"The nearest reading {n} that has data.",
                "axis": "window",
                "dataset": dataset_ref(f"{name}/nearest{n}"),
            }
            for n in range(2)
        ]
        out.append(
            {
                "relation": "alternate",
                "label": "Alternate reading",
                "sentence": "The one other reading that has data.",
                "reason": "only_alternate_has_data",
                "dataset": dataset_ref(f"{name}/alternate"),
            }
        )
        return out
    out = [
        {
            "relation": "measure",
            "label": f"Measure {n}",
            "axis": "measure",
            "about": "Another measure of the same subject, with its definition text.",
            "dataset": dataset_ref(f"{name}/measure{n}"),
            "rows": 20 + n,
            "rows_exact": True,
        }
        for n in range(3)
    ]
    out += [
        {
            "relation": "related",
            "label": f"Related {n}",
            "reason": "ODA measures",
            "about": "A member of the same group of measures.",
            "dataset": dataset_ref(f"{name}/related{n}"),
        }
        for n in range(3)
    ]
    for axis, labels in (
        ("unit", ("Current USD", "Constant USD", "Euros")),
        ("source", ("A", "B")),
    ):
        out += [
            {
                "relation": "scope",
                "axis": axis,
                "label": label,
                "active": n == 0,
                "available": True,
                **(
                    {}
                    if n == 0
                    else {
                        "about": "The measure this source would serve.",
                        "edit": {
                            "base": ident("spec_", name),
                            "set": {"unit": {"currency": "EUR"}},
                        },
                    }
                ),
            }
            for n, label in enumerate(labels)
        ]
    return out


ASSUMPTION_DETAIL = (
    "Read from the question's words. Change it with the edit if the user meant something else; "
    "the change builds a new dataset."
)


def corpus_part(index: int) -> dict:
    """A part of the six-part answer: definite for the first three, `no_data` for the rest, each
    with alternatives of every relation its status has, assumptions with their detail and a
    departure. Its MCP page is over the 6,000-character cap before the cut (05 section 4)."""
    name = f"corpus/{index}"
    sid = ident("spec_", name)
    status = "definite" if index < 3 else "no_data"
    base = {
        "index": index,
        "assumptions": [
            {
                "code": "window_default",
                "about": "years",
                "value": "2010 to the latest year with data",
                "detail": ASSUMPTION_DETAIL,
                "edit": {"base": sid, "set": {"window": {"kind": "range", "from": 2010}}},
            },
            {
                "code": "unit_default",
                "about": "unit",
                "value": "USD current",
                "detail": ASSUMPTION_DETAIL,
                "edit": {"base": sid, "set": {"unit": {"currency": "EUR", "prices": "current"}}},
            },
        ],
        "departures": [
            {
                "code": "binding_folded",
                "about": "sector",
                "asked": "education",
                "served": "Education, level unspecified",
                "detail": "The sector you named is one code in this source.",
                "edit": {"base": sid, "clear": ["roles.sector"]},
            }
        ],
        "alternatives": alternatives_of(name, status),
        "alternatives_truncated": False,
    }
    if index < 3:
        return {
            **base,
            "status": "definite",
            "dataset": dataset_ref(name),
            "sentence": f"Aid from Germany to country {index}, 2022, in current US dollars, "
            "from OECD CRS.",
            "licence": {"label": "OECD terms", "url": "https://www.oecd.org/terms"},
            "open_axes": [
                {
                    "axis": "flow_type",
                    "values": [{"value": "grants", "count": 12}, {"value": "loans", "count": 4}],
                    "distinct": 2,
                    "unstated": 1,
                }
            ],
        }
    return {
        **base,
        "status": "no_data",
        "sentence": f"Unemployment of women aged 15 to 24 in country {index}, 2023, from ILO.",
        "tokens": [{"kind": "entity", "text": f"Country {index}", "node": f"country/C{index}"}],
        "refusal": {
            "code": "no_member_has_data_at_place",
            "action": "fix",
            "detail": "ILO has no figure for women aged 15 to 24 there.",
            "alternatives": [
                {
                    "relation": "edit",
                    "label": "All ages",
                    "edit": {"base": ident("spec_", name), "clear": ["facets.age"]},
                }
            ],
        },
    }


def answers() -> list[dict]:
    one = {**corpus_part(0), "alternatives": alternatives_of("one", "definite")}
    nodata = {
        **corpus_part(3),
        "index": 0,
        "alternatives": alternatives_of("nodata", "no_data"),
    }
    return [
        {
            "match": [["one part with alternatives"]],
            "answer": {
                "status": "definite",
                "parts": [one],
                "guides": ["dfo"],
                "sentence": one["sentence"],
                "as_of": "2026-12-12",
            },
        },
        {
            "match": [["no data part"]],
            "answer": {
                "status": "no_data",
                "parts": [nodata],
                "guides": ["dfo"],
                "as_of": "2026-12-12",
            },
        },
        {
            "match": [["six parts"]],
            "answer": {
                "status": "mixed",
                "parts": [corpus_part(i) for i in range(6)],
                "guides": ["dfo"],
                "as_of": "2026-12-12",
            },
        },
    ]


def build() -> dict:
    roles = ident("spec_", "roles")
    roles_cv = ident("cv_", "roles/version")
    big = ident("spec_", "big")
    big_cv = ident("cv_", "big/version")
    cited = ident("spec_", "cited")
    cited_cv = ident("cv_", "cited/version")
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
        cited: {
            "sentence": "Official development assistance from Germany to Kenya, 2022, cited.",
            "definition": definition("country/DEU", "country/KEN"),
            "newest": cited_cv,
            "versions": [cited_cv],
            "stale": False,
            "request": {"kind": "stored"},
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
        cited_cv: version(
            cited,
            datasets[cited]["sentence"],
            {"Germany to Kenya": [["2022", 301250000]]},
            kept=True,
            permanent=True,
        ),
        big_cv: version(
            big,
            datasets[big]["sentence"],
            {f"Pair {n:03d}": [["2021", 100 + n], ["2022", 200 + n]] for n in range(1, 502)},
        ),
    }
    names = {}
    for name, old, inline in (
        ("changed", {"Kenya": [["2022", 100]]}, False),
        ("unknown", None, False),
        ("inline", {"Kenya": [["2022", 100]]}, True),
    ):
        sid, dataset, pair = rebuilt_dataset(name, old, inline=inline)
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
            "cited": cited,
            "cited_cv": cited_cv,
            **{f"{k}_{m}": v[m] for k, v in names.items() for m in v},
        },
        "answers": answers(),
        "datasets": datasets,
        "versions": versions,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.name}")
