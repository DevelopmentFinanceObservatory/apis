"""The vocabulary a card's description is worded from. Labels come from the frame, so building it
reads no graph.
"""

from __future__ import annotations

from dfo_data_tools.description.words.vocabulary import Vocabulary, build_vocabulary
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index

__all__ = ["LiveVocabularySource"]


class LiveVocabularySource:
    """Builds on each read, since the indexes can change between requests; building reads nothing."""

    def current(self) -> Vocabulary:
        return build_vocabulary(
            index=get_index(),
            measure_index=get_measure_index(),
            labels={},
            sources={},
            graph_generation=None,
            catalogue_build=None,
        )
