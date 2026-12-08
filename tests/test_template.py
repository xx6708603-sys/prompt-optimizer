import unittest

from prompt_optimizer import PromptTemplate, TemplateError


class TestParsing(unittest.TestCase):
    def test_variable_names_sorted(self):
        t = PromptTemplate("{z} and {a} and {z}")
        self.assertEqual(t.variable_names, ("a", "z"))

    def test_variables_frozenset(self):
        t = PromptTemplate("{b}{a}")
        self.assertEqual(t.variables, frozenset({"a", "b"}))

    def test_no_variables(self):
        t = PromptTemplate("plain text, no placeholders")
        self.assertEqual(t.variable_names, ())
        self.assertEqual(t.render(), "plain text, no placeholders")

    def test_empty_template(self):
        self.assertEqual(PromptTemplate("").render(), "")

    def test_escaped_braces(self):
        t = PromptTemplate("Use {{name}} literally, {name}.")
        self.assertEqual(t.render(name="Ada"), "Use {name} literally, Ada.")

    def test_escaped_braces_only(self):
        self.assertEqual(PromptTemplate("{{}}").render(), "{}")

    def test_adjacent_variables(self):
        self.assertEqual(PromptTemplate("{a}{b}").render(a="x", b="y"), "xy")

    def test_underscore_and_digits_in_name(self):
        t = PromptTemplate("{user_2}")
        self.assertEqual(t.render(user_2="ok"), "ok")

    def test_unclosed_brace(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("Hello {name")

    def test_unmatched_close_brace(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("Hello name}")

    def test_empty_placeholder(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("Hello {}")

    def test_invalid_name_starting_with_digit(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{2bad}")

    def test_invalid_name_with_space(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{bad name}")

    def test_nested_brace_is_invalid_name(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{a{b}}")

    def test_non_string_source(self):
        with self.assertRaises(TemplateError):
            PromptTemplate(123)  # type: ignore[arg-type]


class TestRendering(unittest.TestCase):
    def test_basic_render(self):
        t = PromptTemplate("Hello {name}, you have {count} messages.")
        self.assertEqual(t.render(name="Ada", count=3), "Hello Ada, you have 3 messages.")

    def test_repeated_variable(self):
        self.assertEqual(PromptTemplate("{x}-{x}").render(x="a"), "a-a")

    def test_missing_variable(self):
        with self.assertRaises(TemplateError) as ctx:
            PromptTemplate("{a} {b}").render(a="1")
        self.assertIn("missing variables: b", str(ctx.exception))

    def test_extra_variable(self):
        with self.assertRaises(TemplateError) as ctx:
            PromptTemplate("{a}").render(a="1", b="2")
        self.assertIn("unexpected variables: b", str(ctx.exception))

    def test_missing_and_extra_both_reported(self):
        with self.assertRaises(TemplateError) as ctx:
            PromptTemplate("{a} {b}").render(a="1", c="2")
        msg = str(ctx.exception)
        self.assertIn("missing variables: b", msg)
        self.assertIn("unexpected variables: c", msg)

    def test_error_names_sorted(self):
        with self.assertRaises(TemplateError) as ctx:
            PromptTemplate("{z} {a}").render()
        self.assertIn("missing variables: a, z", str(ctx.exception))

    def test_none_value_rejected(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{a}").render(a=None)

    def test_non_string_values_converted(self):
        self.assertEqual(PromptTemplate("{n}").render(n=42), "42")
        self.assertEqual(PromptTemplate("{n}").render(n=1.5), "1.5")

    def test_value_with_braces_is_literal(self):
        # Braces inside a *value* are data, not new placeholders.
        self.assertEqual(PromptTemplate("{a}").render(a="{b}"), "{b}")

    def test_render_mapping(self):
        t = PromptTemplate("{a}+{b}")
        self.assertEqual(t.render_mapping({"a": "1", "b": "2"}), "1+2")

    def test_validate_ok(self):
        PromptTemplate("{a}").validate({"a": "x"})  # must not raise

    def test_validate_non_dict(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{a}").validate([("a", "x")])  # type: ignore[arg-type]


class TestPartial(unittest.TestCase):
    def test_partial_fill(self):
        t = PromptTemplate("{greeting}, {name}!")
        t2 = t.partial(greeting="Hi")
        self.assertEqual(t2.variable_names, ("name",))
        self.assertEqual(t2.render(name="Ada"), "Hi, Ada!")

    def test_partial_unknown_variable(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{a}").partial(b="x")

    def test_partial_escapes_braces_in_value(self):
        t2 = PromptTemplate("{a} {b}").partial(a="{not_a_var}")
        self.assertEqual(t2.render(b="done"), "{not_a_var} done")

    def test_partial_none_rejected(self):
        with self.assertRaises(TemplateError):
            PromptTemplate("{a}").partial(a=None)

    def test_equality_and_hash(self):
        self.assertEqual(PromptTemplate("{a}"), PromptTemplate("{a}"))
        self.assertEqual(hash(PromptTemplate("{a}")), hash(PromptTemplate("{a}")))
        self.assertNotEqual(PromptTemplate("{a}"), PromptTemplate("{b}"))


if __name__ == "__main__":
    unittest.main()
