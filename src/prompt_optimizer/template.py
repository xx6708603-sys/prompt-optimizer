"""Prompt template parsing, validation, and rendering.

Syntax
------
* ``{name}`` is a variable placeholder.  ``name`` must match
  ``[A-Za-z_][A-Za-z0-9_]*``.
* ``{{`` renders as a literal ``{`` and ``}}`` renders as a literal ``}``.
* A single unmatched ``{`` or ``}``, an empty ``{}``, or an invalid
  variable name is a :class:`TemplateError` at parse time.

Rendering is strict: every variable must be supplied exactly once in the
sense that missing variables and unexpected (extra) variables both raise
:class:`TemplateError`.  This strictness is deliberate -- in prompt
engineering a silently dropped or typo'd variable usually means a broken
prompt reaches the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["PromptTemplate", "TemplateError"]

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class TemplateError(ValueError):
    """Raised for malformed templates or invalid render arguments."""


@dataclass(frozen=True)
class _Segment:
    kind: str  # "lit" or "var"
    value: str


class PromptTemplate:
    """An immutable, parsed prompt template.

    >>> t = PromptTemplate("Hello {name}, you have {count} messages.")
    >>> t.variable_names
    ('count', 'name')
    >>> t.render(name="Ada", count=3)
    'Hello Ada, you have 3 messages.'
    """

    __slots__ = ("_source", "_segments", "_variables")

    def __init__(self, source: str) -> None:
        if not isinstance(source, str):
            raise TemplateError(f"template source must be str, got {type(source).__name__}")
        self._source = source
        self._segments = tuple(self._parse(source))
        # Sorted for determinism: callers never depend on insertion order.
        self._variables = tuple(sorted({s.value for s in self._segments if s.kind == "var"}))

    # -- parsing ---------------------------------------------------------

    @staticmethod
    def _parse(source: str) -> list[_Segment]:
        segments: list[_Segment] = []
        literal: list[str] = []
        i = 0
        n = len(source)

        def flush() -> None:
            if literal:
                segments.append(_Segment("lit", "".join(literal)))
                literal.clear()

        while i < n:
            ch = source[i]
            if ch == "{":
                if i + 1 < n and source[i + 1] == "{":
                    literal.append("{")
                    i += 2
                    continue
                end = source.find("}", i + 1)
                if end == -1:
                    raise TemplateError(f"unclosed '{{' at position {i}")
                name = source[i + 1 : end]
                if not name:
                    raise TemplateError(f"empty placeholder '{{}}' at position {i}")
                if not _NAME_RE.match(name):
                    raise TemplateError(f"invalid variable name {name!r} at position {i}")
                flush()
                segments.append(_Segment("var", name))
                i = end + 1
                continue
            if ch == "}":
                if i + 1 < n and source[i + 1] == "}":
                    literal.append("}")
                    i += 2
                    continue
                raise TemplateError(f"unmatched '}}' at position {i}")
            literal.append(ch)
            i += 1
        flush()
        return segments

    # -- introspection ---------------------------------------------------

    @property
    def source(self) -> str:
        """The original template text."""
        return self._source

    @property
    def variable_names(self) -> tuple[str, ...]:
        """Variable names, sorted alphabetically (deterministic)."""
        return self._variables

    @property
    def variables(self) -> frozenset[str]:
        """Variable names as a frozenset."""
        return frozenset(self._variables)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"PromptTemplate({self._source!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PromptTemplate) and other._source == self._source

    def __hash__(self) -> int:
        return hash(self._source)

    # -- validation & rendering ------------------------------------------

    def validate(self, values: dict[str, object]) -> None:
        """Raise :class:`TemplateError` if *values* does not match exactly.

        Both missing variables and extra (unexpected) keys are errors.
        The error message lists the offending names sorted, so messages
        are deterministic.
        """
        if not isinstance(values, dict):
            raise TemplateError(f"values must be a dict, got {type(values).__name__}")
        provided = set(values)
        expected = set(self._variables)
        missing = sorted(expected - provided)
        extra = sorted(provided - expected)
        problems: list[str] = []
        if missing:
            problems.append(f"missing variables: {', '.join(missing)}")
        if extra:
            problems.append(f"unexpected variables: {', '.join(extra)}")
        if problems:
            raise TemplateError("; ".join(problems))

    def render(self, **values: object) -> str:
        """Render with *values*; strict about missing/extra variables.

        Values are converted with ``str()``.  ``None`` is rejected: it is
        almost always a bug, and rendering the text ``"None"`` into a
        prompt would hide it.
        """
        self.validate(values)
        out: list[str] = []
        for seg in self._segments:
            if seg.kind == "lit":
                out.append(seg.value)
            else:
                value = values[seg.value]
                if value is None:
                    raise TemplateError(f"variable {seg.value!r} must not be None")
                out.append(str(value))
        return "".join(out)

    def render_mapping(self, values: dict[str, object]) -> str:
        """Like :meth:`render` but takes a dict (useful for dynamic keys)."""
        self.validate(values)
        out: list[str] = []
        for seg in self._segments:
            if seg.kind == "lit":
                out.append(seg.value)
            else:
                value = values[seg.value]
                if value is None:
                    raise TemplateError(f"variable {seg.value!r} must not be None")
                out.append(str(value))
        return "".join(out)

    def partial(self, **values: object) -> "PromptTemplate":
        """Return a new template with some variables already filled in.

        Supplied names must be real variables; unknown names raise
        :class:`TemplateError`.  Literal braces in supplied values are
        escaped so the resulting template cannot gain new placeholders.
        """
        unknown = sorted(set(values) - set(self._variables))
        if unknown:
            raise TemplateError(f"unexpected variables: {', '.join(unknown)}")
        out: list[str] = []
        for seg in self._segments:
            if seg.kind == "lit":
                out.append(seg.value.replace("{", "{{").replace("}", "}}"))
            elif seg.value in values:
                value = values[seg.value]
                if value is None:
                    raise TemplateError(f"variable {seg.value!r} must not be None")
                out.append(str(value).replace("{", "{{").replace("}", "}}"))
            else:
                out.append("{" + seg.value + "}")
        return PromptTemplate("".join(out))
