"""The `/v2` API: its route groups, problems, cache classes and request checks.

Each route group mounts only when its setting is on (`DFO_V2_MOUNT_SERVICE`,
`DFO_V2_MOUNT_DATASETS`, `DFO_V2_MOUNT_JOBS`), so `/v2` is unreachable while all three are
off (`dfo_apis.app.create_app`).
"""
