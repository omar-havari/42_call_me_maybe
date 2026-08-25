"""Grammars for constrained decoding: function-name choice and schema-typed JSON objects.

Two grammars are used by this project:

- ``ChoiceGrammar``: constrains generation to one of a fixed set of literal
  strings (used to pick the function name).
- ``JSONObjectGrammar``: constrains generation to a JSON object whose keys,
  key order, and value types are fixed by a function's parameter schema.
  Only the *values* are actually chosen by the model; the surrounding
  structure ("{", key names, quotes, commas, "}") is a literal template.
"""

from abc import ABC, abstractmethod
from typing import Callable


class ChoiceGrammar:
    """Constrains generation to one of a fixed set of literal strings."""

    def __init__(self, choices: list[str]) -> None:
        """Store the closed set of valid completions."""
        self.choices = choices

    def validate(self, text: str) -> tuple[bool, bool]:
        """Return (is_valid_prefix, is_complete) for *text*."""
        matches = [c for c in self.choices if c.startswith(text)]
        if not matches:
            return False, False
        return True, text in self.choices


class _Segment(ABC):
    """One piece of the JSON object template."""

    @abstractmethod
    def consume(self, text: str, pos: int) -> tuple[int, bool, bool]:
        """Try to consume this segment starting at *pos* in *text*.

        Returns
        -------
        tuple[int, bool, bool]
            ``(consumed, done, ok)`` where ``consumed`` is how many
            characters (from ``pos``) belong to this segment, ``done``
            is whether the segment is now fully matched, and ``ok`` is
            whether *text* so far is still a valid prefix for it.
        """


class _Literal(_Segment):
    """A fixed, exact-match piece of text (braces, quotes, key names, commas)."""

    def __init__(self, literal: str) -> None:
        self.literal = literal

    def consume(self, text: str, pos: int) -> tuple[int, bool, bool]:
        i = pos
        j = 0
        while i < len(text) and j < len(self.literal):
            if text[i] != self.literal[j]:
                return 0, False, False
            i += 1
            j += 1
        consumed = i - pos
        done = j == len(self.literal)
        return consumed, done, True


class _StringValue(_Segment):
    """The content of a JSON string value, between the surrounding quotes.

    A hard length cap guarantees constrained decoding always terminates: if
    the model has no clear signal for what to write (e.g. it was routed to
    the wrong function and the prompt has no matching content), a JSON
    grammar with an *unbounded* string would let it stall by choosing "one
    more character" forever, and generation would run all the way to
    ``max_steps``. Past the cap, only the closing quote is a valid next
    character, forcing the value to end.
    """

    def __init__(self, max_length: int = 300) -> None:
        self.max_length = max_length

    def consume(self, text: str, pos: int) -> tuple[int, bool, bool]:
        i = pos
        length = 0
        while i < len(text) and length < self.max_length:
            c = text[i]
            if c == '"':
                break
            if c == "\\" and i + 1 < len(text):
                i += 2
                length += 1
                continue
            i += 1
            length += 1
        if length == self.max_length and i < len(text) and text[i] != '"':
            return 0, False, False
        consumed = i - pos
        done = i < len(text) and text[i] == '"'
        return consumed, done, True


class _NumberValue(_Segment):
    """A JSON number value (optionally integer-only).

    Digit counts (integer and fractional part) are capped for the same
    reason as :class:`_StringValue`'s length cap: without a bound, a
    confused model can keep extending "just one more digit" indefinitely,
    since that is always a grammatically valid continuation.
    """

    def __init__(self, integer_only: bool = False, max_digits: int = 25) -> None:
        self.integer_only = integer_only
        self.max_digits = max_digits

    def consume(self, text: str, pos: int) -> tuple[int, bool, bool]:
        i = pos
        if i < len(text) and text[i] == "-":
            i += 1
        digits = 0
        while i < len(text) and text[i].isdigit() and digits < self.max_digits:
            i += 1
            digits += 1
        if digits == self.max_digits and i < len(text) and text[i].isdigit():
            return 0, False, False
        if not self.integer_only and i < len(text) and text[i] == ".":
            if digits == 0:
                return 0, False, False
            i += 1
            frac_digits = 0
            while i < len(text) and text[i].isdigit() and frac_digits < self.max_digits:
                i += 1
                frac_digits += 1
            if frac_digits == self.max_digits and i < len(text) and text[i].isdigit():
                return 0, False, False
        consumed = i - pos
        if consumed == 0:
            if pos < len(text):
                return 0, False, False
            return 0, False, True
        done = i < len(text)
        return consumed, done, True


class _BooleanValue(_Segment):
    """A JSON boolean value: 'true' or 'false'."""

    _LITERALS = ("true", "false")

    def consume(self, text: str, pos: int) -> tuple[int, bool, bool]:
        remaining = text[pos:]
        for lit in self._LITERALS:
            if remaining.startswith(lit):
                return len(lit), True, True
        for lit in self._LITERALS:
            if lit.startswith(remaining):
                return len(remaining), False, True
        return 0, False, remaining == ""


_TYPE_SEGMENTS: dict[str, Callable[[], list[_Segment]]] = {
    "number": lambda: [_NumberValue(integer_only=False)],
    "float": lambda: [_NumberValue(integer_only=False)],
    "integer": lambda: [_NumberValue(integer_only=True)],
    "int": lambda: [_NumberValue(integer_only=True)],
    "boolean": lambda: [_BooleanValue()],
    "bool": lambda: [_BooleanValue()],
    "string": lambda: [_Literal('"'), _StringValue(), _Literal('"')],
}


class JSONObjectGrammar:
    """Constrains generation to a JSON object matching a fixed parameter schema."""

    def __init__(self, parameters: dict[str, str]) -> None:
        """Build the literal template from an ordered param_name -> type map."""
        segments: list[_Segment] = [_Literal("{")]
        for i, (key, ptype) in enumerate(parameters.items()):
            if i > 0:
                segments.append(_Literal(", "))
            segments.append(_Literal(f'"{key}": '))
            segments.extend(_TYPE_SEGMENTS.get(ptype, _TYPE_SEGMENTS["string"])())
        segments.append(_Literal("}"))
        self._segments = segments

    def validate(self, text: str) -> tuple[bool, bool]:
        """Return (is_valid_prefix, is_complete) for *text*."""
        pos = 0
        seg_idx = 0
        while pos < len(text):
            if seg_idx >= len(self._segments):
                return False, False
            consumed, done, ok = self._segments[seg_idx].consume(text, pos)
            if not ok:
                return False, False
            pos += consumed
            if done:
                seg_idx += 1
            elif consumed == 0:
                break
            else:
                break
        complete = seg_idx == len(self._segments)
        return True, complete
