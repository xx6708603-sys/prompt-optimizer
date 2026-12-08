import unittest

from prompt_optimizer import SchemaError, schema_to_prompt, validate_against_schema

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Full name"},
        "age": {"type": "integer"},
        "role": {"type": "string", "enum": ["admin", "user", "guest"]},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


class TestSchemaToPrompt(unittest.TestCase):
    def test_object_prompt_content(self):
        text = schema_to_prompt(PERSON)
        self.assertIn("- type: object", text)
        self.assertIn("- required fields: age, name", text)
        self.assertIn("- age: integer (required)", text)
        self.assertIn("- name: string (required) -- Full name", text)
        self.assertIn("- additional properties: not allowed", text)
        self.assertTrue(text.endswith("Do not include markdown fences or extra text."))

    def test_properties_sorted_alphabetically(self):
        text = schema_to_prompt(PERSON)
        self.assertLess(text.index("- age:"), text.index("- name:"))
        self.assertLess(text.index("- name:"), text.index("- role:"))

    def test_enum_rendered(self):
        text = schema_to_prompt(PERSON)
        self.assertIn("allowed values: 'admin', 'user', 'guest'", text)

    def test_deterministic_regardless_of_dict_order(self):
        reordered = {
            "additionalProperties": False,
            "required": ["age", "name"],
            "properties": {
                "role": {"enum": ["admin", "user", "guest"], "type": "string"},
                "age": {"type": "integer"},
                "name": {"description": "Full name", "type": "string"},
            },
            "type": "object",
        }
        self.assertEqual(schema_to_prompt(PERSON), schema_to_prompt(reordered))

    def test_custom_title(self):
        text = schema_to_prompt(PERSON, title="Answer as JSON:")
        self.assertTrue(text.startswith("Answer as JSON:\n"))

    def test_array_schema(self):
        schema = {"type": "array", "items": {"type": "string"}}
        text = schema_to_prompt(schema)
        self.assertIn("- type: array", text)
        self.assertIn("- items:", text)
        self.assertIn("- type: string", text)

    def test_nested_object(self):
        schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                }
            },
            "required": ["address"],
        }
        text = schema_to_prompt(schema)
        self.assertIn("- address: object (required)", text)
        self.assertIn("- city: string (required)", text)

    def test_scalar_schema(self):
        text = schema_to_prompt({"type": "boolean"})
        self.assertIn("- type: boolean", text)

    def test_schema_without_type(self):
        text = schema_to_prompt({"description": "Anything goes"})
        self.assertIn("- type: any", text)
        self.assertIn("- description: Anything goes", text)


class TestSchemaErrors(unittest.TestCase):
    def test_non_dict_schema(self):
        with self.assertRaises(SchemaError):
            schema_to_prompt("object")  # type: ignore[arg-type]

    def test_unknown_type(self):
        with self.assertRaises(SchemaError):
            schema_to_prompt({"type": "date"})

    def test_required_not_in_properties(self):
        with self.assertRaises(SchemaError):
            schema_to_prompt(
                {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]}
            )

    def test_duplicate_required(self):
        with self.assertRaises(SchemaError):
            schema_to_prompt(
                {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "a"]}
            )

    def test_empty_enum(self):
        with self.assertRaises(SchemaError):
            schema_to_prompt({"type": "string", "enum": []})

    def test_nested_schema_error_path(self):
        with self.assertRaises(SchemaError) as ctx:
            schema_to_prompt(
                {"type": "object", "properties": {"x": {"type": "nope"}}}
            )
        self.assertIn("$.x", str(ctx.exception))


class TestValidateAgainstSchema(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(
            validate_against_schema({"name": "Ada", "age": 36}, PERSON), []
        )

    def test_missing_required(self):
        errors = validate_against_schema({"name": "Ada"}, PERSON)
        self.assertEqual(errors, ["$: missing required field 'age'"])

    def test_wrong_type(self):
        errors = validate_against_schema({"name": "Ada", "age": "old"}, PERSON)
        self.assertEqual(errors, ["$.age: expected integer, got str"])

    def test_bool_is_not_integer(self):
        errors = validate_against_schema({"name": "Ada", "age": True}, PERSON)
        self.assertEqual(errors, ["$.age: expected integer, got bool"])

    def test_int_is_valid_number(self):
        self.assertEqual(validate_against_schema(3, {"type": "number"}), [])
        self.assertEqual(validate_against_schema(3.5, {"type": "number"}), [])

    def test_enum_violation(self):
        errors = validate_against_schema(
            {"name": "Ada", "age": 1, "role": "superuser"}, PERSON
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("$.role", errors[0])

    def test_additional_property_rejected(self):
        errors = validate_against_schema(
            {"name": "Ada", "age": 1, "extra": 2}, PERSON
        )
        self.assertEqual(errors, ["$: additional property 'extra' not allowed"])

    def test_additional_property_allowed_by_default(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        self.assertEqual(validate_against_schema({"a": 1, "b": 2}, schema), [])

    def test_array_items(self):
        schema = {"type": "array", "items": {"type": "integer"}}
        self.assertEqual(validate_against_schema([1, 2, 3], schema), [])
        errors = validate_against_schema([1, "x", 3], schema)
        self.assertEqual(errors, ["$[1]: expected integer, got str"])

    def test_top_level_type_mismatch(self):
        errors = validate_against_schema("text", PERSON)
        self.assertEqual(errors, ["$: expected object, got str"])

    def test_null(self):
        self.assertEqual(validate_against_schema(None, {"type": "null"}), [])
        self.assertEqual(len(validate_against_schema(0, {"type": "null"})), 1)

    def test_multiple_errors_deterministic_order(self):
        errors = validate_against_schema({"age": "x", "zzz": 1}, PERSON)
        # Sorted property visitation + sorted required list.
        self.assertEqual(
            errors,
            [
                "$: missing required field 'name'",
                "$.age: expected integer, got str",
                "$: additional property 'zzz' not allowed",
            ],
        )


if __name__ == "__main__":
    unittest.main()
