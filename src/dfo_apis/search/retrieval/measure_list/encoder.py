"""The sentence model that places a text among the measures' names. It runs on the processor."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

GRAPH_FILE: Final = "encoder.onnx"
TOKENIZER_FILE: Final = "tokenizer.model"
TOKEN_VECTORS_FILE: Final = "token_vectors.npy"
TOKEN_SCALES_FILE: Final = "token_scales.npy"

# The model's own instruction for comparing sentences, and its start and end tokens.
_PROMPT: Final = "task: sentence similarity | query: "
_START: Final = 2
_END: Final = 1
_MAX_CHARACTERS: Final = 260
_MAX_TOKENS: Final = 72


class Encoder(Protocol):
    """What the lookup needs of a model. Calls may come from several threads."""

    def vector(self, text: str) -> NDArray[np.float32]:
        """The unit vector of `text`."""
        ...

    def knows(self, word: str) -> bool:
        """Whether `word` is in the model's own vocabulary."""
        ...


class SentenceEncoder:
    """An ONNX model and its SentencePiece tokenizer, opened from a measure list's model
    directory.

    The model starts from token vectors rather than token ids, so the token table stays in a
    memory-mapped file outside the graph. The table has one row of whole numbers a token, and a
    scale that returns the row to its size."""

    def __init__(self, directory: Path) -> None:
        import onnxruntime
        import sentencepiece

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        # The stored graph is already optimised. A second pass would copy its weights into memory.
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        self._session = onnxruntime.InferenceSession(
            str(directory / GRAPH_FILE), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / TOKENIZER_FILE)
        )
        self._tokens = np.load(directory / TOKEN_VECTORS_FILE, mmap_mode="r")
        self._scales = np.load(directory / TOKEN_SCALES_FILE, mmap_mode="r")
        count = self._tokenizer.get_piece_size()
        if len(self._tokens) < count or len(self._scales) != len(self._tokens):
            raise ValueError(
                f"{directory}: {len(self._tokens)} token vectors and {len(self._scales)} scales "
                f"for a tokenizer of {count} pieces"
            )

    def vector(self, text: str) -> NDArray[np.float32]:
        """The unit vector of `text`, read in lower case and cut at 260 characters."""
        pieces = self._tokenizer.encode(_PROMPT + text.lower()[:_MAX_CHARACTERS])
        tokens = [_START, *pieces[: _MAX_TOKENS - 2], _END]
        vectors = self._tokens[tokens].astype(np.float32) * self._scales[tokens]
        (found,) = self._session.run(
            ["sentence_embedding"],
            {
                "token_vectors": vectors[None],
                "input_ids": np.array([tokens]),
                "attention_mask": np.ones((1, len(tokens)), np.int64),
            },
        )
        vector = np.asarray(found, np.float32)[0]
        return vector / np.linalg.norm(vector)

    def knows(self, word: str) -> bool:
        """Whether `word` is a single token, as written or with a capital."""
        return any(
            len(self._tokenizer.encode(f" {form}")) == 1 for form in (word, word.capitalize())
        )
