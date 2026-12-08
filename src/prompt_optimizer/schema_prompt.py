"""Generate output-format instructions from a JSON Schema subset,
and validate values against the same subset.

Supported schema keywords: ``type`` (object, array, string, number,
integer, boolean, null), ``properties``, ``required``, ``items``,
``enum``, ``description``, and ``additionalProperties`` (boolean form).
Property order in generated text is alphabetical so the output is
deterministic regardless of how the schema dict was constructed.

The validator mirrors the generator's subset: it is intentionally not a
full JSON Schema implementation.  It exists so the scoring framework
can check "did the model actually return the requested shape?".
"""

from __future__ import annotations

__all__ = ["SchemaError", "schema_to_prompt", "validate_against_schema"]

_TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")


class SchemaError(ValueError):
    """Raised for malformed schemas."""


def _check_schema(schema: object, path: str = "$") -> None:
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be an object (dict)")
    type_ = schema.get("type")
    if type_ is not None and type_ not in _TYPES:
        raise SchemaError(f"{path}: unknown type {type_!r}; expected one of {list(_TYPES)}")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise SchemaError(f"{path}: 'properties' must be an object")
        for name in sorted(props):
            _check_schema(props[name], f"{path}.{name}")
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise SchemaError(f"{path}: 'required' must be a list of strings")
        if len(required) != len(set(required)):
            raise SchemaError(f"{path}: 'required' contains duplicates")
        if props is not None:
            unknown = sorted(set(required) - set(props))
            if unknown:
                raise SchemaError(
                    f"{path}: required fields not in properties: {', '.join(unknown)}"
                )
    items = schema.get("items")
    if items is not None:
        _check_schema(items, f"{path}[]")
    enum = schema.get("enum")
    if enum is not None and (not isinstance(enum, list) or not enum):
        raise SchemaError(f"{path}: 'enum' must be a non-empty list")
    desc = schema.get("description")
    if desc is not None and not isinstance(desc, str):
        raise SchemaError(f"{path}: 'description' must be a string")
    addl = schema.get("additionalProperties")
    if addl is not None and not isinstance(addl, bool):
        raise SchemaError(f"{path}: 'additionalProperties' must be a boolean")


def _describe(schema: dict, indent: int) -> list[str]:
    pad = "  " * indent
    lines: list[str] = []
    type_ = schema.get("type", "any")
    lines.append(f"{pad}- type: {type_}")
    desc = schema.get("description")
    if desc:
        lines.append(f"{pad}- description: {desc}")
    enum = schema.get("enum")
    if enum is not None:
        rendered = ", ".join(repr(v) for v in enum)
        lines.append(f"{pad}- allowed values: {rendered}")
    if type_ == "object" or "properties" in schema:
        required = sorted(schema.get("required", []))
        if required:
            lines.append(f"{pad}- required fields: {', '.join(required)}")
        props = schema.get("properties", {})
        if props:
            lines.append(f"{pad}- properties:")
            required_set = set(schema.get("required", []))
            for name in sorted(props):
                sub = props[name]
                sub_type = sub.get("type", "any")
                marker = " (required)" if name in required_set else ""
                sub_desc = sub.get("description")
                suffix = f" -- {sub_desc}" if sub_desc else ""
                lines.append(f"{pad}  - {name}: {sub_type}{marker}{suffix}")
                # Recurse for nested structure (objects, arrays, enums).
                if sub.get("type") in ("object", "array") or "enum" in sub:
                    lines.extend(_describe(sub, indent + 2)[1:])
        if schema.get("additionalProperties") is False:
            lines.append(f"{pad}- additional properties: not allowed")
    if type_ == "array" and "items" in schema:
        lines.append(f"{pad}- items:")
        lines.extend(_describe(schema["items"], indent + 1))
    return lines


def schema_to_prompt(schema: dict, *, title: str | None = None) -> str:
    """Render *schema* as deterministic format instructions for a model.

    The text always ends with the instruction to return only valid JSON,
    with no markdown fences or extra prose.
    """
    _check_schema(schema)
    heading = title if title is not None else "Respond with a JSON value that matches this schema:"
    lines = [heading]
    lines.extend(_describe(schema, 0))
    lines.append("Return only valid JSON. Do not include markdown fences or extra text.")
    return "\n".join(lines)


def _type_matches(value: object, type_: str) -> bool:
    if type_ == "null":
        return value is None
    if type_ == "boolean":
        return isinstance(value, bool)
    if type_ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_ == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_ == "string":
        return isinstance(value, str)
    if type_ == "array":
        return isinstance(value, list)
    if type_ == "object":
        return isinstance(value, dict)
    return False  # pragma: no cover - type_ already validated


def _validate(value: object, schema: dict, path: str, errors: list[str]) -> None:
    type_ = schema.get("type")
    if type_ is not None and not _type_matches(value, type_):
        errors.append(f"{path}: expected {type_}, got {type(value).__name__}")
        return  # deeper checks would only add noise
    enum = schema.get("enum")
    if enum is not None and value not in enum:
        errors.append(f"{path}: value {value!r} not in allowed values {enum!r}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in sorted(schema.get("required", [])):
            if name not in value:
                errors.append(f"{path}: missing required field {name!r}")
        for name in sorted(value):
            if name in props:
                _validate(value[name], props[name], f"{path}.{name}", errors)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: additional property {name!r} not allowed")
    if isinstance(value, list) and "items" in schema:
        for idx, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{idx}]", errors)


def validate_against_schema(value: object, schema: dict) -> list[str]:
    """Return a list of validation errors (empty means valid).

    Error order is deterministic: required fields and properties are
    visited in sorted order, array items in index order.
    """
    _check_schema(schema)
    errors: list[str] = []
    _validate(value, schema, "$", errors)
    return errors
