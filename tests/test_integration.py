"""End-to-end: template + selection + schema prompt + scoring together."""

import unittest

import prompt_optimizer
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


class TestEndToEnd(unittest.TestCase):
    def test_full_pipeline(self):
        pool = [
            Example("ex1", "extract name and age from: Bob is 41", '{"name": "Bob", "age": 41}'),
            Example("ex2", "extract name and age from: Cy is 7", '{"name": "Cy", "age": 7}'),
            Example("ex3", "translate hello to French", "bonjour"),
        ]
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": False,
        }
        query = "extract name and age from: Ada is 36"
        selected = select_examples(query, pool, k=2, min_score=0.1)
        self.assertEqual([s.example.id for s in selected], ["ex1", "ex2"])

        template = PromptTemplate(
            "Extract the fields.\n\n{examples}\n\n{format}\n\nInput: {query}"
        )
        prompt = template.render(
            examples=format_examples(selected),
            format=schema_to_prompt(schema),
            query=query,
        )
        self.assertIn("Input: extract name and age from: Bob is 41", prompt)
        self.assertIn("Return only valid JSON.", prompt)
        self.assertTrue(prompt.endswith("Input: extract name and age from: Ada is 36"))

        report = compare_variants(
            [
                Variant("json", '{"name": "Ada", "age": 36}'),
                Variant("prose", "Ada is 36."),
            ],
            ScoringConfig(schema=schema, required_keywords=("Ada",)),
        )
        self.assertEqual(report.winner_id, "json")
        self.assertEqual(report.reports[0].total, 1.0)

    def test_version_and_exports(self):
        self.assertEqual(prompt_optimizer.__version__, "0.1.0")
        for name in prompt_optimizer.__all__:
            self.assertTrue(hasattr(prompt_optimizer, name), name)


if __name__ == "__main__":
    unittest.main()
