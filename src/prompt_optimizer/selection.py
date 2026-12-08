"""Deterministic few-shot example selection.

Examples are ranked by textual similarity between the query and each
example's ``input``.  Two similarity methods are available:

* ``"cosine"`` (default): cosine similarity over token-count vectors.
* ``"jaccard"``: ``|A ∩ B| / |A ∪ B|`` over token sets.

Determinism contract
--------------------
Given the same query, the same example collection, and the same
parameters, selection always returns the same result in the same order:

* scores are pure functions of the texts (no randomness, no time, no
  hash-order dependence -- tokenization is regex-based and counting is
  order-independent);
* ties are broken by ``example.id`` in ascending lexicographic order,
  never by input position, so permuting the input list does not change
  the output.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

__all__ = [
    "Example",
    "ScoredExample",
    "SelectionError",
    "tokenize",
    "cosine_similarity",
    "jaccard_similarity",
    "select_examples",
    "format_examples",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class SelectionError(ValueError):
    """Raised for invalid selection inputs."""


@dataclass(frozen=True)
class Example:
    """One few-shot example.  ``id`` must be unique within a pool."""

    id: str
    input: str
    output: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise SelectionError("example id must be a non-empty string")
        if not isinstance(self.input, str) or not isinstance(self.output, str):
            raise SelectionError("example input and output must be strings")


@dataclass(frozen=True)
class ScoredExample:
    example: Example
    score: float


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, in order of appearance."""
    if not isinstance(text, str):
        raise SelectionError(f"text must be str, got {type(text).__name__}")
    return _TOKEN_RE.findall(text.lower())


def cosine_similarity(a: str, b: str) -> float:
    """Cosine similarity of token-count vectors; 0.0 if either is empty."""
    ca, cb = Counter(tokenize(a)), Counter(tokenize(b))
    if not ca or not cb:
        return 0.0
    # Iterate over the sorted shared vocabulary so floating-point
    # summation order is fixed regardless of dict insertion order.
    dot = sum(ca[t] * cb[t] for t in sorted(ca.keys() & cb.keys()))
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity of token sets; 0.0 if either set is empty."""
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


_SIMILARITY = {"cosine": cosine_similarity, "jaccard": jaccard_similarity}


def select_examples(
    query: str,
    examples: list[Example] | tuple[Example, ...],
    *,
    k: int = 3,
    method: str = "cosine",
    min_score: float = 0.0,
) -> list[ScoredExample]:
    """Select the top-*k* examples most similar to *query*.

    Ranking is by descending score, ties broken by ascending
    ``example.id``.  Examples scoring below *min_score* are excluded
    (a score exactly equal to *min_score* is kept).  With the default
    ``min_score=0.0``, zero-similarity examples may fill remaining
    slots, ordered by id -- raise *min_score* to exclude them.

    Raises :class:`SelectionError` for a negative *k*, an unknown
    *method*, duplicate example ids, or a *min_score* outside [0, 1].
    """
    if not isinstance(query, str):
        raise SelectionError(f"query must be str, got {type(query).__name__}")
    if not isinstance(k, int) or isinstance(k, bool):
        raise SelectionError("k must be an int")
    if k < 0:
        raise SelectionError("k must be >= 0")
    if method not in _SIMILARITY:
        raise SelectionError(f"unknown method {method!r}; expected one of {sorted(_SIMILARITY)}")
    if not (0.0 <= min_score <= 1.0):
        raise SelectionError("min_score must be between 0.0 and 1.0")
    pool = list(examples)
    ids = [e.id for e in pool]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise SelectionError(f"duplicate example ids: {', '.join(dupes)}")
    if k == 0 or not pool:
        return []
    similarity = _SIMILARITY[method]
    scored = [
        ScoredExample(example=e, score=similarity(query, e.input))
        for e in pool
    ]
    scored = [s for s in scored if s.score >= min_score]
    scored.sort(key=lambda s: (-s.score, s.example.id))
    return scored[:k]


def format_examples(
    selected: list[ScoredExample] | tuple[ScoredExample, ...],
    *,
    input_label: str = "Input",
    output_label: str = "Output",
) -> str:
    """Render selected examples as a few-shot block.

    Format per example (blank line between examples)::

        Input: <input>
        Output: <output>

    An empty selection renders as the empty string.
    """
    blocks = [
        f"{input_label}: {s.example.input}\n{output_label}: {s.example.output}"
        for s in selected
    ]
    return "\n\n".join(blocks)
