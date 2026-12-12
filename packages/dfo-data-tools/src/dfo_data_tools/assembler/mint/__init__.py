"""Two-phase minting for assembler candidates.

`mint_component` builds and validates the component and provenance before
identity is known. `with_card_description` adds a card revision's description, and
`stamp_envelope` adds the identity and validates the envelope. `selection_facts` gives what a
card draws."""
