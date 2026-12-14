"""Read the top-level rows one at a time using the standard JSON value decoder."""

import json
import re


READ_CHARS = 1024 * 1024
_SPACE = re.compile(r"[ \t\n\r]*")


class TileReadError(ValueError):
    """The input cannot be read completely. A previous job view must survive."""


class _Values:
    """Keep an incomplete value across reads, including escapes and split exponents."""

    def __init__(self, handle):
        self.handle = handle
        self.decoder = json.JSONDecoder()
        self.text = ""
        self.offset = 0

    def extend(self):
        tail = self.text[self.offset:]
        # Grow geometrically only when one value is larger than a block.
        chunk = self.handle.read(max(READ_CHARS, len(tail)))
        self.text = tail + chunk
        self.offset = 0
        return bool(chunk)

    def peek(self):
        while True:
            self.offset = _SPACE.match(self.text, self.offset).end()
            if self.offset < len(self.text):
                return self.text[self.offset]
            if not self.extend():
                return ""

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"Expected {char!r} in the saved table.")
        self.offset += 1

    def value(self):
        if not self.peek():
            raise ValueError("Missing JSON value in the saved table.")
        while True:
            try:
                value, end = self.decoder.raw_decode(self.text, self.offset)
            except json.JSONDecodeError:
                if self.extend():
                    continue
                raise
            # A decoder can accept a numeric prefix at a block boundary.
            # Look ahead far enough to see a digit after a sign or decimal.
            if type(value) in (int, float) and (
                end == len(self.text)
                or (len(self.text) - end <= 2 and self.text[end] in ".eE")
            ):
                if self.extend():
                    continue
                raise ValueError("Truncated table after a number.")
            self.offset = end
            return value

    def items(self, opening, closing):
        self.take(opening)
        if self.peek() != closing:
            while True:
                yield
                if self.peek() != ",":
                    break
                self.offset += 1
        self.take(closing)


def read_rows(path, fields):
    """Populate ordered metadata as rows are consumed. The rows key marks its original position."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            values = _Values(handle)
            for _ in values.items("{", "}"):
                key = values.value()
                if not isinstance(key, str) or key in fields:
                    raise ValueError("Expected a unique top-level key in the saved table.")
                values.take(":")
                if key == "rows" and values.peek() == "[":
                    fields[key] = None
                    for _ in values.items("[", "]"):
                        yield values.value()
                else:
                    fields[key] = values.value()
            if values.peek():
                raise ValueError("Unexpected data after the saved table.")
    except (OSError, ValueError, RecursionError) as exc:
        raise TileReadError(str(exc)) from exc
