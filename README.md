# prompt-optimizer

A zero-dependency Python toolkit for the mechanical parts of LLM prompt
engineering: strict prompt templates, deterministic few-shot example
selection, output-format instructions generated from a JSON Schema, and
rule-based A/B scoring of output variants.

Everything is deterministic — the same inputs always produce the same
outputs, in the same order — and everything is covered by a
zero-dependency `unittest` suite. Requires Python 3.11+.

## Features

- **Prompt templates** (`PromptTemplate`) — `{name}` placeholders with
  `{{` / `}}` escaping. Rendering is strict: missing variables *and*
  unexpected extra variables raise `TemplateError`, so a typo'd variable
  name fails loudly instead of silently reaching the model. Supports
  `partial()` fills and mapping-based rendering.
- **Few-shot selection** (`select_examples`) — ranks examples by cosine
  similarity over token counts (or Jaccard similarity over token sets)
  between the query and each example's input. Ties break by ascending
  example id, never by input position, so permuting the pool cannot
  change the result.
- **Schema format prompts** (`schema_to_prompt`) — turns a JSON Schema
  subset (`type`, `properties`, `required`, `items`, `enum`,
  `description`, `additionalProperties`) into deterministic format
  instructions for the model, and validates values against the same
  subset with `validate_against_schema`.
- **A/B variant scoring** (`compare_variants`) — scores output variants
  on length (linear decay outside a target range), format compliance
  (JSON parses and validates: 1.0; parses only: 0.5; otherwise 0.0), and
  keyword coverage, then produces a ranked aggregate report with a
  winner and mean total.

## Installation

```bash
pip install .
```

Or, without installing, run straight from a checkout:

```bash
PYTHONPATH=src python3 examples/demo.py
```

There are no runtime dependencies.

## Quick start

```python
from prompt_optimizer import PromptTemplate

t = PromptTemplate("Summarize {topic} in {style} style.")
print(t.variable_names)
print(t.render(topic="photosynthesis", style="one sentence"))
```

Output:

```text
('style', 'topic')
Summarize photosynthesis in one sentence style.
```

## Full example

`examples/demo.py` exercises all four pieces together: it selects
few-shot examples for a field-extraction query, assembles a prompt from
a template plus schema-derived format instructions, and scores three
candidate outputs against each other.

```bash
PYTHONPATH=src python3 examples/demo.py
```

Real output:

```text
Selected examples:
  ex-bob: score=0.750
  ex-cy: score=0.750

--- Assembled prompt ---
Extract the fields.

Input: extract name and age from: Bob is 41
Output: {"name": "Bob", "age": 41}

Input: extract name and age from: Cy is 7
Output: {"name": "Cy", "age": 7}

Respond with a JSON value that matches this schema:
- type: object
- required fields: age, name
- properties:
  - age: integer (required)
  - name: string (required) -- Person's name
- additional properties: not allowed
Return only valid JSON. Do not include markdown fences or extra text.

Input: extract name and age from: Ada is 36

--- A/B scoring ---
Winner: json (mean total 0.833)
1. json: total=1.000 length=1.000 format=1.000 keywords=1.000
2. partial: total=0.833 length=1.000 format=0.500 keywords=1.000
3. prose: total=0.667 length=1.000 format=0.000 keywords=1.000
```

Note the two selected examples tie at `score=0.750` and are ordered by
ascending id (`ex-bob` before `ex-cy`) — that tie rule is what makes
selection reproducible across runs and pool orderings.

## API overview

| Symbol | Purpose |
| --- | --- |
| `PromptTemplate(source)` | Parse a template; `.render(**values)`, `.render_mapping(dict)`, `.partial(**values)`, `.variable_names` |
| `TemplateError` | Malformed template or missing/extra/`None` render values |
| `Example(id, input, output)` | One few-shot example; ids must be unique in a pool |
| `select_examples(query, pool, k=3, method="cosine", min_score=0.0)` | Top-k selection, ties by ascending id |
| `format_examples(selected)` | Render a selection as an `Input:`/`Output:` block |
| `schema_to_prompt(schema, title=None)` | JSON Schema subset → format instructions |
| `validate_against_schema(value, schema)` | List of validation errors (empty = valid) |
| `ScoringConfig(...)` | Length range, required keywords, optional schema, rule weights |
| `score_variant(Variant(id, text), config)` | Per-rule scores plus weighted total |
| `compare_variants(variants, config)` | Ranked `AggregateReport` with winner and mean |

### Scoring rules in detail

- **Length**: 1.0 inside `[min_chars, max_chars]`; below the range,
  `len / min_chars`; above it, `max_chars / len`.
- **Format**: with a schema, 1.0 if the text parses as JSON and
  validates, 0.5 if it parses but does not validate, 0.0 if it does not
  parse (markdown-fenced JSON scores 0.0 — the format instruction
  forbids fences). Without a schema, 1.0 for non-empty text, else 0.0.
- **Keywords**: fraction of `required_keywords` present
  (case-insensitive substring match); 1.0 when none are required.

The total is the weighted mean of the three rules; weights are
normalized and need not sum to 1.

## Design notes

- **Determinism first.** Sorted variable names, sorted schema
  properties, id-based tie-breaking, and fixed floating-point summation
  order (sorted shared vocabulary) mean outputs do not depend on dict
  insertion order, pool ordering, or hash randomization. This matters
  when prompts are cached, diffed, or regression-tested.
- **Strict templates.** `str.format` silently accepts extra arguments;
  here both missing and extra variables are errors, and `None` values
  are rejected rather than rendered as the text `"None"`.
- **A schema subset, on purpose.** The generator and validator share
  one small, well-tested subset instead of pretending to implement all
  of JSON Schema. Unknown types and inconsistent schemas (e.g. a
  required field missing from `properties`) raise `SchemaError`.
- **Rule-based scoring.** The A/B framework scores observable
  properties of outputs (shape, length, keyword coverage) rather than
  calling a judge model, so comparisons are free, instant, and
  reproducible. It is a complement to, not a replacement for, human or
  model-based evaluation of answer quality.
- **Zero dependencies.** Standard library only (`re`, `math`, `json`,
  `dataclasses`, `collections`), so the package drops into any
  Python 3.11+ environment.

## Project layout

```text
src/prompt_optimizer/
    __init__.py        public API re-exports
    template.py        PromptTemplate
    selection.py       few-shot selection
    schema_prompt.py   schema -> prompt text, validation
    scoring.py         A/B variant scoring
tests/                 unittest suite (124 tests)
examples/demo.py       end-to-end demonstration
```

## Running the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite covers template validation (including escaping and malformed
input), selection determinism and tie rules, schema prompt generation
and validation, scoring aggregation, and an end-to-end integration
test. All 124 tests pass on Python 3.11+.

## License

MIT — see [LICENSE](LICENSE).
