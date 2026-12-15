"""The words Presentation words a card's description from.

`LiveVocabularySource` gives the vocabulary of the code and measure indexes the request reads and
the packaged publisher short names (`dfo_data_tools.description.words.vocabulary.build_vocabulary`). The labels of the
places, organisations, variables and sources a card draws come from its frame, which the frame
store labelled when it loaded it (`dfo_data_tools.assembler.mint.card_description`), so building the
vocabulary reads no graph and serves under no catalogue, so it has no graph generation or
catalogue build. A card's description revises its revision with the graph generation and
catalogue build the frame store read the card's frame under
(`dfo_data_tools.assembler.mint.card_description`).
"""

from __future__ import annotations

from dfo_data_tools.description.words.vocabulary import Vocabulary, build_vocabulary
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index

__all__ = ["LiveVocabularySource"]


class LiveVocabularySource:
    """`dfo_data_tools.assembler.core.ports.VocabularySource` over the code and measure indexes the request reads.

    Builds the vocabulary on each read, since the indexes can change between requests. A
    build wraps the indexes and hashes one revision, so it reads nothing."""

    def current(self) -> Vocabulary:
        return build_vocabulary(
            index=get_index(),
            measure_index=get_measure_index(),
            labels={},
            sources={},
            graph_generation=None,
            catalogue_build=None,
        )
