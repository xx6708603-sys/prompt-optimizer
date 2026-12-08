# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

### Added

- `PromptTemplate`: strict template parsing and rendering with `{name}`
  placeholders, `{{` / `}}` escaping, missing/extra variable errors, and
  `partial()` fills that escape braces in supplied values.
- `select_examples`: deterministic few-shot example selection using cosine
  similarity over token counts or Jaccard similarity over token sets, with
  ties broken by ascending example id, plus `format_examples` rendering.
- `schema_to_prompt`: deterministic output-format instructions generated
  from a JSON Schema subset (type, properties, required, items, enum,
  description, additionalProperties), and `validate_against_schema` for
  checking values against the same subset.
- `score_variant` / `compare_variants`: rule-based A/B scoring over length,
  format compliance, and keyword coverage, with normalized weights and a
  ranked aggregate report (`AggregateReport.summary()` / `to_dict()`).
- Zero-dependency `unittest` suite (124 tests) covering template validation,
  selection determinism and tie rules, schema prompt generation, and scoring
  aggregation, plus an end-to-end integration test.
- `examples/demo.py`: runnable end-to-end demonstration of all four pieces.
