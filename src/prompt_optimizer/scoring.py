"""Rule-based scoring of prompt/output variants (A/B comparison).

Each variant's output text is scored on independent rules, each in
[0, 1]:

* **length** -- 1.0 when the character count is inside
  ``[min_chars, max_chars]``; outside, it decays linearly: below the
  range it is ``len / min_chars``, above it is ``max_chars / len``.
* **format** -- when a JSON schema is configured: 1.0 if the text
  parses as JSON and validates, 0.5 if it parses but does not
  validate, 0.0 if it does not parse.  Without a schema: 1.0 for
  non-empty (after stripping) text, else 0.0.
* **keywords** -- fraction of required keywords present
  (case-insensitive substring match).  1.0 when no keywords are
  required (the rule is then vacuous).

The total is the weighted mean of the rule scores; weights are
normalized, so they need not sum to 1.  Ranking breaks ties by
ascending variant id, keeping reports deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .schema_prompt import validate_against_schema

__all__ = [
    "ScoringError",
    "ScoringConfig",
    "Variant",
    "ScoreReport",
    "AggregateReport",
    "score_variant",
    "compare_variants",
]


class ScoringError(ValueError):
    """Raised for invalid scoring configuration or variants."""


@dataclass(frozen=True)
class ScoringConfig:
    """Scoring parameters.  All defaults give every rule equal weight."""

    min_chars: int = 1
    max_chars: int = 2000
    required_keywords: tuple[str, ...] = ()
    schema: dict | None = None
    weight_length: float = 1.0
    weight_format: float = 1.0
    weight_keywords: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.min_chars, int) or isinstance(self.min_chars, bool):
            raise ScoringError("min_chars must be an int")
        if not isinstance(self.max_chars, int) or isinstance(self.max_chars, bool):
            raise ScoringError("max_chars must be an int")
        if self.min_chars < 0:
            raise ScoringError("min_chars must be >= 0")
        if self.max_chars < self.min_chars:
            raise ScoringError("max_chars must be >= min_chars")
        for name, w in (
            ("weight_length", self.weight_length),
            ("weight_format", self.weight_format),
            ("weight_keywords", self.weight_keywords),
        ):
            if w < 0:
                raise ScoringError(f"{name} must be >= 0")
        if self.weight_length + self.weight_format + self.weight_keywords <= 0:
            raise ScoringError("at least one weight must be positive")
        if any(not isinstance(k, str) or not k for k in self.required_keywords):
            raise ScoringError("required_keywords must be non-empty strings")


@dataclass(frozen=True)
class Variant:
    """One candidate: an id and the output text it produced."""

    id: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ScoringError("variant id must be a non-empty string")
        if not isinstance(self.text, str):
            raise ScoringError("variant text must be a string")


@dataclass(frozen=True)
class ScoreReport:
    variant_id: str
    total: float
    length: float
    format: float
    keywords: float
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "variant_id": self.variant_id,
            "total": round(self.total, 6),
            "length": round(self.length, 6),
            "format": round(self.format, 6),
            "keywords": round(self.keywords, 6),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AggregateReport:
    """Ranked comparison of several variants."""

    reports: tuple[ScoreReport, ...]  # ranked best-first
    winner_id: str | None
    mean_total: float

    def to_dict(self) -> dict[str, object]:
        return {
            "winner_id": self.winner_id,
            "mean_total": round(self.mean_total, 6),
            "rankings": [r.to_dict() for r in self.reports],
        }

    def summary(self) -> str:
        """Human-readable, deterministic one-block summary."""
        if not self.reports:
            return "No variants scored."
        lines = [f"Winner: {self.winner_id} (mean total {self.mean_total:.3f})"]
        for rank, r in enumerate(self.reports, start=1):
            lines.append(
                f"{rank}. {r.variant_id}: total={r.total:.3f} "
                f"length={r.length:.3f} format={r.format:.3f} keywords={r.keywords:.3f}"
            )
        return "\n".join(lines)


def _length_score(text: str, config: ScoringConfig) -> float:
    n = len(text)
    if config.min_chars <= n <= config.max_chars:
        return 1.0
    if n < config.min_chars:
        return n / config.min_chars if config.min_chars > 0 else 1.0
    return config.max_chars / n


def _format_score(text: str, config: ScoringConfig) -> tuple[float, dict[str, object]]:
    if config.schema is None:
        return (1.0 if text.strip() else 0.0), {"schema_checked": False}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return 0.0, {"schema_checked": True, "json_parsed": False, "errors": ["invalid JSON"]}
    errors = validate_against_schema(parsed, config.schema)
    if errors:
        return 0.5, {"schema_checked": True, "json_parsed": True, "errors": errors}
    return 1.0, {"schema_checked": True, "json_parsed": True, "errors": []}


def _keyword_score(text: str, config: ScoringConfig) -> tuple[float, list[str]]:
    if not config.required_keywords:
        return 1.0, []
    haystack = text.lower()
    missing = [k for k in config.required_keywords if k.lower() not in haystack]
    found = len(config.required_keywords) - len(missing)
    return found / len(config.required_keywords), missing


def score_variant(variant: Variant, config: ScoringConfig | None = None) -> ScoreReport:
    """Score a single variant.  Pure and deterministic."""
    cfg = config if config is not None else ScoringConfig()
    length = _length_score(variant.text, cfg)
    fmt, fmt_details = _format_score(variant.text, cfg)
    keywords, missing = _keyword_score(variant.text, cfg)
    total_weight = cfg.weight_length + cfg.weight_format + cfg.weight_keywords
    total = (
        cfg.weight_length * length
        + cfg.weight_format * fmt
        + cfg.weight_keywords * keywords
    ) / total_weight
    details: dict[str, object] = {
        "char_count": len(variant.text),
        "missing_keywords": missing,
    }
    details.update(fmt_details)
    return ScoreReport(
        variant_id=variant.id,
        total=total,
        length=length,
        format=fmt,
        keywords=keywords,
        details=details,
    )


def compare_variants(
    variants: list[Variant] | tuple[Variant, ...],
    config: ScoringConfig | None = None,
) -> AggregateReport:
    """Score and rank variants; ties break by ascending variant id.

    An empty input yields an empty report with ``winner_id=None`` and
    ``mean_total=0.0``.  Duplicate variant ids raise
    :class:`ScoringError`.
    """
    pool = list(variants)
    ids = [v.id for v in pool]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ScoringError(f"duplicate variant ids: {', '.join(dupes)}")
    if not pool:
        return AggregateReport(reports=(), winner_id=None, mean_total=0.0)
    reports = [score_variant(v, config) for v in pool]
    reports.sort(key=lambda r: (-r.total, r.variant_id))
    mean_total = sum(r.total for r in reports) / len(reports)
    return AggregateReport(
        reports=tuple(reports),
        winner_id=reports[0].variant_id,
        mean_total=mean_total,
    )
