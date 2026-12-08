import unittest

from prompt_optimizer import (
    ScoringConfig,
    ScoringError,
    Variant,
    compare_variants,
    score_variant,
)

SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


class TestLengthRule(unittest.TestCase):
    def test_inside_range_is_one(self):
        cfg = ScoringConfig(min_chars=5, max_chars=10)
        self.assertEqual(score_variant(Variant("v", "12345"), cfg).length, 1.0)
        self.assertEqual(score_variant(Variant("v", "1234567890"), cfg).length, 1.0)

    def test_below_range_decays(self):
        cfg = ScoringConfig(min_chars=10, max_chars=20)
        self.assertAlmostEqual(score_variant(Variant("v", "12345"), cfg).length, 0.5)

    def test_above_range_decays(self):
        cfg = ScoringConfig(min_chars=1, max_chars=10)
        self.assertAlmostEqual(score_variant(Variant("v", "x" * 20), cfg).length, 0.5)

    def test_empty_text(self):
        cfg = ScoringConfig(min_chars=4, max_chars=10)
        self.assertEqual(score_variant(Variant("v", ""), cfg).length, 0.0)

    def test_min_zero(self):
        cfg = ScoringConfig(min_chars=0, max_chars=10)
        self.assertEqual(score_variant(Variant("v", ""), cfg).length, 1.0)


class TestFormatRule(unittest.TestCase):
    def setUp(self):
        self.cfg = ScoringConfig(schema=SCHEMA)

    def test_valid_json_scores_one(self):
        r = score_variant(Variant("v", '{"name": "Ada", "age": 36}'), self.cfg)
        self.assertEqual(r.format, 1.0)
        self.assertEqual(r.details["errors"], [])

    def test_parseable_but_invalid_scores_half(self):
        r = score_variant(Variant("v", '{"name": "Ada"}'), self.cfg)
        self.assertEqual(r.format, 0.5)
        self.assertTrue(r.details["json_parsed"])

    def test_unparseable_scores_zero(self):
        r = score_variant(Variant("v", "not json at all"), self.cfg)
        self.assertEqual(r.format, 0.0)
        self.assertFalse(r.details["json_parsed"])

    def test_markdown_fenced_json_scores_zero(self):
        # Fences are not JSON; the format instruction forbids them.
        r = score_variant(Variant("v", '```json\n{"name": "Ada", "age": 1}\n```'), self.cfg)
        self.assertEqual(r.format, 0.0)

    def test_no_schema_nonempty_is_one(self):
        self.assertEqual(score_variant(Variant("v", "hello")).format, 1.0)

    def test_no_schema_whitespace_only_is_zero(self):
        self.assertEqual(score_variant(Variant("v", "   ")).format, 0.0)


class TestKeywordRule(unittest.TestCase):
    def test_full_coverage(self):
        cfg = ScoringConfig(required_keywords=("cats", "dogs"))
        r = score_variant(Variant("v", "Cats and DOGS are great"), cfg)
        self.assertEqual(r.keywords, 1.0)
        self.assertEqual(r.details["missing_keywords"], [])

    def test_partial_coverage(self):
        cfg = ScoringConfig(required_keywords=("cats", "dogs", "birds", "fish"))
        r = score_variant(Variant("v", "only cats here"), cfg)
        self.assertEqual(r.keywords, 0.25)
        self.assertEqual(r.details["missing_keywords"], ["dogs", "birds", "fish"])

    def test_no_keywords_is_vacuous_one(self):
        self.assertEqual(score_variant(Variant("v", "anything")).keywords, 1.0)

    def test_case_insensitive(self):
        cfg = ScoringConfig(required_keywords=("Python",))
        self.assertEqual(score_variant(Variant("v", "i love python"), cfg).keywords, 1.0)


class TestTotalsAndWeights(unittest.TestCase):
    def test_perfect_variant_scores_one(self):
        cfg = ScoringConfig(schema=SCHEMA, required_keywords=("Ada",))
        r = score_variant(Variant("v", '{"name": "Ada", "age": 36}'), cfg)
        self.assertEqual(r.total, 1.0)

    def test_weighted_mean(self):
        # length 1.0, format 0.0 (whitespace-only with no schema), keywords 1.0
        cfg = ScoringConfig(
            min_chars=1, max_chars=10, weight_length=1.0, weight_format=3.0, weight_keywords=1.0
        )
        r = score_variant(Variant("v", "   "), cfg)
        # length: 3 chars in [1,10] -> 1.0; format 0.0; keywords vacuous 1.0
        self.assertAlmostEqual(r.total, (1.0 * 1 + 0.0 * 3 + 1.0 * 1) / 5)

    def test_zero_weight_rule_ignored(self):
        cfg = ScoringConfig(weight_length=0.0, weight_format=1.0, weight_keywords=0.0)
        r = score_variant(Variant("v", "x" * 5000), cfg)
        self.assertLess(r.length, 1.0)
        self.assertEqual(r.total, r.format)

    def test_report_to_dict_rounds(self):
        r = score_variant(Variant("v", "hello"))
        d = r.to_dict()
        self.assertEqual(d["variant_id"], "v")
        self.assertIn("total", d)


class TestCompareVariants(unittest.TestCase):
    def test_winner_is_highest_total(self):
        cfg = ScoringConfig(schema=SCHEMA, required_keywords=("Ada",))
        report = compare_variants(
            [
                Variant("prose", "Ada is thirty-six years old."),
                Variant("json", '{"name": "Ada", "age": 36}'),
            ],
            cfg,
        )
        self.assertEqual(report.winner_id, "json")
        self.assertEqual(report.reports[0].variant_id, "json")

    def test_ranking_ties_break_by_id(self):
        report = compare_variants([Variant("b", "same"), Variant("a", "same")])
        self.assertEqual([r.variant_id for r in report.reports], ["a", "b"])
        self.assertEqual(report.winner_id, "a")

    def test_mean_total(self):
        report = compare_variants([Variant("a", "ok"), Variant("b", "")])
        # a: length 1 (2 chars in [1,2000]), format 1, keywords 1 -> 1.0
        # b: length 0, format 0, keywords 1 -> 1/3
        self.assertAlmostEqual(report.mean_total, (1.0 + 1 / 3) / 2)

    def test_empty_input(self):
        report = compare_variants([])
        self.assertIsNone(report.winner_id)
        self.assertEqual(report.mean_total, 0.0)
        self.assertEqual(report.summary(), "No variants scored.")

    def test_single_variant(self):
        report = compare_variants([Variant("only", "text")])
        self.assertEqual(report.winner_id, "only")

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ScoringError):
            compare_variants([Variant("x", "1"), Variant("x", "2")])

    def test_summary_format(self):
        report = compare_variants([Variant("a", "ok"), Variant("b", "")])
        lines = report.summary().splitlines()
        self.assertTrue(lines[0].startswith("Winner: a"))
        self.assertIn("1. a: total=1.000", lines[1])
        self.assertIn("2. b:", lines[2])

    def test_to_dict_structure(self):
        d = compare_variants([Variant("a", "ok")]).to_dict()
        self.assertEqual(d["winner_id"], "a")
        self.assertEqual(len(d["rankings"]), 1)

    def test_deterministic_across_input_order(self):
        cfg = ScoringConfig(required_keywords=("x",))
        v = [Variant("c", "x"), Variant("a", "y"), Variant("b", "x y")]
        r1 = compare_variants(v, cfg)
        r2 = compare_variants(list(reversed(v)), cfg)
        self.assertEqual(
            [r.variant_id for r in r1.reports], [r.variant_id for r in r2.reports]
        )


class TestConfigValidation(unittest.TestCase):
    def test_max_below_min(self):
        with self.assertRaises(ScoringError):
            ScoringConfig(min_chars=10, max_chars=5)

    def test_negative_weight(self):
        with self.assertRaises(ScoringError):
            ScoringConfig(weight_length=-1.0)

    def test_all_zero_weights(self):
        with self.assertRaises(ScoringError):
            ScoringConfig(weight_length=0, weight_format=0, weight_keywords=0)

    def test_empty_keyword(self):
        with self.assertRaises(ScoringError):
            ScoringConfig(required_keywords=("",))

    def test_empty_variant_id(self):
        with self.assertRaises(ScoringError):
            Variant("", "text")

    def test_non_string_text(self):
        with self.assertRaises(ScoringError):
            Variant("v", 42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
