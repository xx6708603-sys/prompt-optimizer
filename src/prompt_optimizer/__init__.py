"""prompt-optimizer: a zero-dependency toolkit for LLM prompt work.

Four pieces, all deterministic and unit-tested:

* :class:`PromptTemplate` -- strict template parsing/rendering.
* :func:`select_examples` -- few-shot example selection by similarity.
* :func:`schema_to_prompt` -- JSON Schema -> format instructions.
* :func:`compare_variants` -- rule-based A/B variant scoring.
"""

from .schema_prompt import SchemaError, schema_to_prompt, validate_against_schema
from .scoring import (
    AggregateReport,
    ScoreReport,
    ScoringConfig,
    ScoringError,
    Variant,
    compare_variants,
    score_variant,
)
from .selection import (
    Example,
    ScoredExample,
    SelectionError,
    cosine_similarity,
    format_examples,
    jaccard_similarity,
    select_examples,
    tokenize,
)
from .template import PromptTemplate, TemplateError

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # template
    "PromptTemplate",
    "TemplateError",
    # selection
    "Example",
    "ScoredExample",
    "SelectionError",
    "tokenize",
    "cosine_similarity",
    "jaccard_similarity",
    "select_examples",
    "format_examples",
    # schema
    "SchemaError",
    "schema_to_prompt",
    "validate_against_schema",
    # scoring
    "ScoringConfig",
    "ScoringError",
    "Variant",
    "ScoreReport",
    "AggregateReport",
    "score_variant",
    "compare_variants",
]
