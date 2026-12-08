"""End-to-end demo: template, few-shot selection, schema prompt, A/B scoring.

Run from the repository root:

    PYTHONPATH=src python3 examples/demo.py
"""

from prompt_optimizer import (
    Example,
    PromptTemplate,
    ScoringConfig,
    Variant,
    compare_variants,
    format_examples,
    schema_to_prompt,
    select_examples,
)

POOL = [
    Example("ex-bob", "extract name and age from: Bob is 41", '{"name": "Bob", "age": 41}'),
    Example("ex-cy", "extract name and age from: Cy is 7", '{"name": "Cy", "age": 7}'),
    Example("ex-fr", "translate hello to French", "bonjour"),
]

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Person's name"},
        "age": {"type": "integer"},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


def main() -> None:
    query = "extract name and age from: Ada is 36"

    selected = select_examples(query, POOL, k=2, min_score=0.1)
    print("Selected examples:")
    for s in selected:
        print(f"  {s.example.id}: score={s.score:.3f}")

    template = PromptTemplate(
        "Extract the fields.\n\n{examples}\n\n{format}\n\nInput: {query}"
    )
    prompt = template.render(
        examples=format_examples(selected),
        format=schema_to_prompt(SCHEMA),
        query=query,
    )
    print("\n--- Assembled prompt ---")
    print(prompt)

    report = compare_variants(
        [
            Variant("json", '{"name": "Ada", "age": 36}'),
            Variant("prose", "Ada is 36 years old."),
            Variant("partial", '{"name": "Ada"}'),
        ],
        ScoringConfig(schema=SCHEMA, required_keywords=("Ada",)),
    )
    print("\n--- A/B scoring ---")
    print(report.summary())


if __name__ == "__main__":
    main()
