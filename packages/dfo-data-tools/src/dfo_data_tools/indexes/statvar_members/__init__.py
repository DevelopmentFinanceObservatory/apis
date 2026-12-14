"""Enumerate `StatVar` members for a five-tuple and slot bindings.

The enumerator follows reverse arcs, applies slot constraints, then returns the
minimal-constraint antichain. `measured_property` anchors the query. This package
defines its structural graph protocol, independent of `dfo_data_tools.materialise`."""
