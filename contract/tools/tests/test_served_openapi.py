"""Check the served v1 document and the surface flags it was captured under."""

import sys

import check_package_data as data
import pytest
import served_openapi


def test_served_check_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["served_openapi.py", "--check"])
    monkeypatch.setattr(served_openapi, "DOCUMENT", tmp_path / "openapi.json")
    served_openapi.DOCUMENT.write_text("{}")
    script = (
        f"import sys,shutil; shutil.copyfile({str(data.CONTRACT / 'openapi.json')!r},sys.argv[1])"
    )
    monkeypatch.setattr(served_openapi, "_CAPTURE_SCRIPT", script)
    with pytest.raises(SystemExit, match="differs from the app"):
        served_openapi.main()
    served_openapi.DOCUMENT.write_bytes((data.CONTRACT / "openapi.json").read_bytes() + b" ")
    with pytest.raises(SystemExit, match="differs from the app"):
        served_openapi.main()


def test_a_deployment_with_other_surface_flags_is_refused():
    actual = {
        f"DFO_{name}_SURFACE": "true" for name in ("DATASETS", "GRAPH", "PRESENTATION", "SKILLS")
    }
    served_openapi.check_surfaces(actual)
    with pytest.raises(SystemExit, match="DFO_SKILLS_SURFACE"):
        served_openapi.check_surfaces({**actual, "DFO_SKILLS_SURFACE": "0"})
