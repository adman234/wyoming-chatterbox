"""Split replies into speakable pieces and clean them up."""

import re

# Shorter pieces are joined to the next one: Chatterbox is unreliable on a word or two.
MIN_CHARS = 20
# Longer ones are split: it drifts into nonsense on long text, and VRAM use grows with length.
MAX_CHARS = 300

# Emoji and similar: not a word character, space, ASCII or common typographic punctuation.
_SYMBOL = r"[^\w\s\x21-\x7e‘’“”«»¿¡–\u2014…°]"

# {_SYMBOL} has no + of its own: inside a repeated group that takes twice as long for
# every extra symbol. The end of a sentence or line. It only counts once the next word has started, so
# "3.5" is never split and emoji after a sentence stay with that sentence, also when
# the text arrives a few characters at a time.
_BOUNDARY = re.compile(
    rf"(?:[.!?…]+[\"')\]”’*_]*(?:\s*{_SYMBOL})*\s+|[ \t]*\n\s*)(?!{_SYMBOL})(?=\S)"
)
_NOT_AN_END = re.compile(r"(?:^\s*\d{1,2}|(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|St|vs|e\.g|i\.e))\.\s*$")

_EMOJI = re.compile(
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\u231a-\u23ff"
    "\u200d\ufe0e\ufe0f\u20e3\U000e0020-\U000e007f]+"
)

_MARKDOWN = [
    (re.compile(r"^[ \t]*(?:```|~~~).*$", re.M), ""),  # code fences
    (re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$", re.M), ""),  # horizontal rules
    (re.compile(r"^[ \t]*\|?(?:\s*:?-{2,}:?\s*\|)+[ \t:|-]*$", re.M), ""),  # table separators
    (re.compile(r"!?\[([^\]]*)\]\([^)\s]*(?:\s+\"[^\"]*\")?\)"), r"\1"),  # links and images
    (re.compile(r"^[ \t]*(?:>\s?)+", re.M), ""),  # quotes
    (re.compile(r"^[ \t]*#{1,6}\s+", re.M), ""),  # headings
    (re.compile(r"^[ \t]*[-*+•]\s+(?:\[[ xX]\]\s+)?", re.M), ""),  # bullets and checkboxes
    (re.compile(r"^[ \t]*\|\s*|\s*\|[ \t]*$", re.M), ""),  # outer table borders
    (re.compile(r"\s+\|\s+"), ", "),  # table cells
    (re.compile(r"`+|~~|\*{2,}|(?<!\w)_{2,}|_{2,}(?!\w)"), ""),
    # single * or _ next to a word, but not "5 * 3" or snake_case
    (re.compile(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)"), ""),
]

_DEGREES = [
    (re.compile(r"\s*°\s?C\b"), " degrees Celsius"),
    (re.compile(r"\s*°\s?F\b"), " degrees Fahrenheit"),
    (re.compile(r"\s*°"), " degrees"),
]


def strip_markdown_emoji(text: str) -> str:
    """Remove Markdown formatting and emoji. Chatterbox tags such as [laugh] stay."""
    for pattern, replacement in _MARKDOWN:
        text = pattern.sub(replacement, text)
    text = _EMOJI.sub(" ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return " ".join(text.split())


def _wrap(text: str) -> tuple[str, str]:
    """Cut text at the last comma, or else the last space, before MAX_CHARS."""
    head = text[:MAX_CHARS]
    for pattern in (r"[,;:]\s", r"\s"):
        cuts = [m.end() for m in re.finditer(pattern, head) if m.end() >= MIN_CHARS]
        if cuts:
            return text[: cuts[-1]], text[cuts[-1] :]
    return head, text[MAX_CHARS:]


class SentenceSplitter:
    """Turns text that arrives in arbitrary chunks into pieces to speak."""

    def __init__(self, strip: bool = True) -> None:
        self._strip = strip
        self._buffer = ""
        self._pending = ""

    def feed(self, text: str) -> list[str]:
        """Add text and return the pieces that are complete."""
        self._buffer += text
        pieces, start = [], 0
        while match := _BOUNDARY.search(self._buffer, start):
            piece = self._buffer[: match.end()]
            if "\n" not in match.group() and _NOT_AN_END.search(piece):
                start = match.end()
                continue
            self._buffer, start = self._buffer[match.end() :], 0
            pieces += self._add(piece)
        while len(self._buffer) > MAX_CHARS:
            piece, self._buffer = _wrap(self._buffer)
            pieces += self._add(piece)
        return pieces

    def flush(self) -> list[str]:
        """Return whatever is left at the end of the text."""
        pieces = self._add(self._buffer)
        if self._pending:
            pieces.append(self._pending)
        self._buffer = self._pending = ""
        return pieces

    def _add(self, raw: str) -> list[str]:
        text = " ".join(raw.split())
        if self._strip:
            text = strip_markdown_emoji(raw)
            # a heading or list item has no full stop to pause at
            if raw.endswith("\n") or "\n" in raw[len(raw.rstrip()) :]:
                if text and text[-1].isalnum():
                    text += "."
        for pattern, replacement in _DEGREES:
            text = pattern.sub(replacement, text)
        if not text:
            return []

        self._pending = f"{self._pending} {text}".strip()
        pieces = []
        while len(self._pending) > MAX_CHARS:
            piece, self._pending = _wrap(self._pending)
            pieces.append(piece.strip())
        if len(self._pending) >= MIN_CHARS:
            pieces.append(self._pending)
            self._pending = ""
        return pieces


def split_text(text: str, strip: bool = True) -> list[str]:
    """Split a complete text, joining a short last piece to the one before."""
    splitter = SentenceSplitter(strip)
    pieces = splitter.feed(text) + splitter.flush()
    if len(pieces) > 1 and len(pieces[-1]) < MIN_CHARS:
        last = pieces.pop()
        pieces[-1] = f"{pieces[-1]} {last}"
    return pieces
