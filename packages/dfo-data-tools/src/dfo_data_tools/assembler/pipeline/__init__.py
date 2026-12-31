"""Assembler operations for writes, frame descriptions, and component readback.

`write_revision` validates intent before resolving and minting a candidate. A
create allocates an id before the write transaction. A revise reads the current
component first, since tolerant validation needs its `type`. The transaction
rechecks current state and rebuilds the candidate if it changed. Revises keep the
frame and its stored rendering because `frame_ref` is create-only. No write pins
its frame. A share pins the frames of the cards it includes.

`remint_component` revises a component's head with an empty patch through the same write path, for
a maintenance job that composes cards' descriptions again.

`render_component` rebuilds a stored revision's intent on a frame the caller has accepted,
pins nothing, and appends no revision.

`note_narration` has no frame. `source_card` reads frame provenance without
selecting or binding observation group. HTTP doors wrap these library operations.
"""
