"""Process-wide graph generation stamps shared across API surfaces.

Caches capture one stamp before computing and clear when the token or the loaded origin
catalogue changes. Unreadable sources use the unknown generation's shorter cache lifetime while
requests continue."""
