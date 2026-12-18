import sys
from pathlib import Path

import dfo
from dfo import Client, DatasetRef

origin = "http://127.0.0.1:58092"
root = Path("__WORK__/logs/v2-crossing")
spec = "spec_7f535e528a2a527aa54b316d4eccbb6e"
print("Python SDK:", dfo.__file__, "origin:", origin, flush=True)
with Client(base_url=f"{origin}/api/v1", data_api="v2", api_key=False, cache=False) as client:
    if sys.argv[1] == "write":
        data = client.fetch(spec)
        assert data.to_arrow().num_rows == 18
        data.save(root / "python.parquet")
        (root / "python-ref.json").write_text(data.ref.to_json())
        print("Python latest and Parquet:", data.ref, "18 rows", flush=True)
    else:
        python_data = dfo.load(root / "python.parquet")
        ts_ref = DatasetRef.from_json((root / "typescript-ref.json").read_text())
        ts_data = dfo.load(root / "typescript.parquet")
        exact = client.fetch(ts_ref)
        assert exact.ref == ts_data.ref == ts_ref == python_data.ref
        assert (
            exact.to_arrow().to_pylist()
            == ts_data.to_arrow().to_pylist()
            == python_data.to_arrow().to_pylist()
        )
        print(
            "Python verified TypeScript Parquet and exact API reread:",
            ts_ref,
            "18 rows",
            flush=True,
        )
