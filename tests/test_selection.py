import unittest

from prompt_optimizer import (
    Example,
    SelectionError,
    cosine_similarity,
    format_examples,
    jaccard_similarity,
    select_examples,
    tokenize,
)

POOL = [
    Example(id="ex-cats", input="cats are small furry animals", output="Cats: mammals."),
    Example(id="ex-dogs", input="dogs are loyal furry animals", output="Dogs: mammals."),
    Example(id="ex-stocks", input="stock prices rose today", output="Markets up."),
    Example(id="ex-cooking", input="boil water then add pasta", output="Cook pasta."),
]


class TestTokenizeAndSimilarity(unittest.TestCase):
    def test_tokenize_lowercases_and_splits(self):
        self.assertEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"])

    def test_tokenize_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("!!!"), [])

    def test_cosine_identical_is_one(self):
        self.assertAlmostEqual(cosine_similarity("a b c", "a b c"), 1.0)

    def test_cosine_disjoint_is_zero(self):
        self.assertEqual(cosine_similarity("a b", "c d"), 0.0)

    def test_cosine_empty_is_zero(self):
        self.assertEqual(cosine_similarity("", "a"), 0.0)
        self.assertEqual(cosine_similarity("", ""), 0.0)

    def test_cosine_counts_matter(self):
        # Same token set, different counts -> less than identical.
        self.assertLess(cosine_similarity("a a a b", "a b b b"), 1.0)
        self.assertGreater(cosine_similarity("a a a b", "a b b b"), 0.0)

    def test_jaccard(self):
        self.assertAlmostEqual(jaccard_similarity("a b c", "b c d"), 0.5)
        self.assertEqual(jaccard_similarity("", "a"), 0.0)

    def test_similarity_is_symmetric(self):
        self.assertAlmostEqual(
            cosine_similarity("cats and dogs", "dogs and cats"),
            cosine_similarity("dogs and cats", "cats and dogs"),
        )


class TestSelectExamples(unittest.TestCase):
    def test_picks_most_similar_first(self):
        result = select_examples("furry cats animals", POOL, k=2)
        self.assertEqual(result[0].example.id, "ex-cats")
        self.assertEqual(result[1].example.id, "ex-dogs")

    def test_deterministic_same_input_same_output(self):
        r1 = select_examples("furry animals", POOL, k=3)
        r2 = select_examples("furry animals", POOL, k=3)
        self.assertEqual(
            [(s.example.id, s.score) for s in r1],
            [(s.example.id, s.score) for s in r2],
        )

    def test_input_order_does_not_matter(self):
        forward = select_examples("furry animals", POOL, k=4)
        backward = select_examples("furry animals", list(reversed(POOL)), k=4)
        self.assertEqual(
            [s.example.id for s in forward],
            [s.example.id for s in backward],
        )

    def test_tie_breaks_by_ascending_id(self):
        # Both examples have identical token overlap with the query.
        pool = [
            Example(id="b-second", input="alpha beta", output="2"),
            Example(id="a-first", input="alpha beta", output="1"),
        ]
        result = select_examples("alpha beta", pool, k=2)
        self.assertEqual([s.example.id for s in result], ["a-first", "b-second"])
        self.assertAlmostEqual(result[0].score, result[1].score)

    def test_zero_similarity_ties_break_by_id(self):
        pool = [
            Example(id="z-last", input="nothing matches", output="z"),
            Example(id="a-first", input="also different", output="a"),
        ]
        result = select_examples("query tokens here", pool, k=2)
        self.assertEqual([s.example.id for s in result], ["a-first", "z-last"])
        self.assertTrue(all(s.score == 0.0 for s in result))

    def test_min_score_filters(self):
        result = select_examples("furry cats", POOL, k=4, min_score=0.1)
        ids = [s.example.id for s in result]
        self.assertNotIn("ex-stocks", ids)
        self.assertNotIn("ex-cooking", ids)
        self.assertTrue(all(s.score >= 0.1 for s in result))

    def test_k_zero_returns_empty(self):
        self.assertEqual(select_examples("anything", POOL, k=0), [])

    def test_k_larger_than_pool_returns_pool(self):
        self.assertEqual(len(select_examples("furry", POOL, k=100)), len(POOL))

    def test_empty_pool(self):
        self.assertEqual(select_examples("q", [], k=3), [])

    def test_empty_query_scores_zero(self):
        result = select_examples("", POOL, k=2)
        self.assertTrue(all(s.score == 0.0 for s in result))
        # Tie rule: ascending id.
        self.assertEqual([s.example.id for s in result], ["ex-cats", "ex-cooking"])

    def test_jaccard_method(self):
        result = select_examples("furry cats animals", POOL, k=1, method="jaccard")
        self.assertEqual(result[0].example.id, "ex-cats")

    def test_scores_in_unit_range(self):
        for s in select_examples("furry cats dogs animals", POOL, k=4):
            self.assertGreaterEqual(s.score, 0.0)
            self.assertLessEqual(s.score, 1.0)


class TestSelectionErrors(unittest.TestCase):
    def test_negative_k(self):
        with self.assertRaises(SelectionError):
            select_examples("q", POOL, k=-1)

    def test_unknown_method(self):
        with self.assertRaises(SelectionError):
            select_examples("q", POOL, method="euclidean")

    def test_min_score_out_of_range(self):
        with self.assertRaises(SelectionError):
            select_examples("q", POOL, min_score=1.5)
        with self.assertRaises(SelectionError):
            select_examples("q", POOL, min_score=-0.1)

    def test_duplicate_ids(self):
        pool = [Example("dup", "a", "1"), Example("dup", "b", "2")]
        with self.assertRaises(SelectionError):
            select_examples("q", pool)

    def test_empty_example_id(self):
        with self.assertRaises(SelectionError):
            Example("", "a", "b")

    def test_non_string_query(self):
        with self.assertRaises(SelectionError):
            select_examples(42, POOL)  # type: ignore[arg-type]


class TestFormatExamples(unittest.TestCase):
    def test_format(self):
        selected = select_examples("furry cats", POOL, k=1)
        self.assertEqual(
            format_examples(selected),
            "Input: cats are small furry animals\nOutput: Cats: mammals.",
        )

    def test_format_empty(self):
        self.assertEqual(format_examples([]), "")

    def test_format_custom_labels(self):
        selected = select_examples("furry cats", POOL, k=1)
        text = format_examples(selected, input_label="Q", output_label="A")
        self.assertTrue(text.startswith("Q: "))
        self.assertIn("\nA: ", text)


if __name__ == "__main__":
    unittest.main()
