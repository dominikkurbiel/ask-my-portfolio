"""Structure-aware chunking: split markdown into sections by headings.

Each chunk remembers the path of headings above it, which is prepended to the text that gets
embedded (contextual chunking): a short section like "Billing service" still carries the
information about which job and which document it belongs to.

A `<!-- pin -->` comment in a section marks its chunks as pinned: always sent to the model,
whatever the search finds (e.g. the CV's short summary, which broad questions tend to miss).
A pin covers its own section only, up to the next heading at any level: subsections need a
marker of their own. Retrieval honours pins in the owner's content only, never in text from
other sources.
"""

import re
from dataclasses import dataclass

# Bump whenever chunking logic changes: stored documents chunked by an older version are re-chunked
CHUNKER_VERSION = 2

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
_CODE_FENCE = re.compile(r"^\s*```")
# Leading spaces go too, so "text <!-- note --> more" doesn't end up with a double space
_HTML_COMMENT = re.compile(r"[ \t]*<!--.*?-->", re.DOTALL)
# The pin marker, spelled loosely; matched like any comment (with its leading spaces), so the
# section's text is exactly the same with or without it and its embedding can be reused
_PIN_MARKER = re.compile(r"[ \t]*<!--\s*pin\s*-->", re.IGNORECASE)
# Stands in for a pin marker while the document is split into sections: comments are removed
# before splitting, but which section held the marker must survive. NUL never occurs in text.
_PIN = "\x00"
_BLANK_LINE_RUN = re.compile(r"\n{3,}")
_WORD = re.compile(r"\S+")

_PARAGRAPH_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class Chunk:
    """A piece of a markdown document small enough to embed and cite on its own."""

    heading_path: tuple[str, ...]
    content: str
    # Marked with <!-- pin -->: always sent to the model, on top of the search results
    pinned: bool = False

    @property
    def text(self) -> str:
        """What gets embedded: the heading path for context, then the content."""
        if not self.heading_path:
            return self.content
        return f"{' > '.join(self.heading_path)}{_PARAGRAPH_SEPARATOR}{self.content}"


def chunking_fingerprint(max_chars: int) -> str:
    """How a document was chunked, e.g. "markdown-v1/max-1500", stored next to its chunks."""
    return f"markdown-v{CHUNKER_VERSION}/max-{max_chars}"


def chunk_markdown(markdown: str, *, max_chars: int = 1500) -> list[Chunk]:
    """Split markdown into chunks by headings; sections longer than max_chars are split further.

    max_chars is counted in characters as a cheap proxy for tokens: 1500 characters are roughly
    350-450 tokens, safely below the 512-token input limit of the embedding model.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    without_comments = _HTML_COMMENT.sub("", _PIN_MARKER.sub(_PIN, markdown))
    chunks: list[Chunk] = []
    for heading_path, body, pinned in _sections(without_comments):
        content = _normalize(body)
        if content:
            chunks.extend(
                Chunk(heading_path, piece, pinned=pinned) for piece in _split(content, max_chars)
            )
    return chunks


def _sections(markdown: str) -> list[tuple[tuple[str, ...], str, bool]]:
    """Return (heading path, body, pinned) for every section, in document order.

    `markdown` has its pin markers replaced by _PIN; they are removed from the bodies here.
    """
    sections: list[tuple[tuple[str, ...], str, bool]] = []
    path: list[tuple[int, str]] = []  # (heading level, heading text)
    body: list[str] = []
    pinned = False
    in_code_block = False

    for line in markdown.splitlines():
        if _CODE_FENCE.match(line):
            in_code_block = not in_code_block
        heading = None if in_code_block else _HEADING.match(line)
        if heading is None:
            # A marker inside a code block is an example, not an instruction
            pinned = pinned or (_PIN in line and not in_code_block)
            body.append(line.replace(_PIN, ""))
            continue

        sections.append((tuple(text for _, text in path), "\n".join(body), pinned))
        level = len(heading.group(1))
        # A heading closes every open section at its own level or deeper
        path = [(open_level, text) for open_level, text in path if open_level < level]
        title = heading.group(2)
        # "## Profile <!-- pin -->" pins the section it opens
        pinned = _PIN in title
        path.append((level, title.replace(_PIN, "").rstrip()))
        body = []

    sections.append((tuple(text for _, text in path), "\n".join(body), pinned))
    return sections


def _normalize(body: str) -> str:
    """Trim the body and collapse runs of blank lines into a single paragraph separator."""
    lines = (line.rstrip() for line in body.splitlines())
    return _BLANK_LINE_RUN.sub(_PARAGRAPH_SEPARATOR, "\n".join(lines).strip())


def _split(content: str, max_chars: int) -> list[str]:
    """Pack whole paragraphs greedily into pieces of at most max_chars."""
    if len(content) <= max_chars:
        return [content]

    pieces: list[str] = []
    current = ""
    for paragraph in content.split(_PARAGRAPH_SEPARATOR):
        parts = (
            [paragraph] if len(paragraph) <= max_chars else _split_paragraph(paragraph, max_chars)
        )
        for part in parts:
            if current and len(current) + len(_PARAGRAPH_SEPARATOR) + len(part) <= max_chars:
                current += _PARAGRAPH_SEPARATOR + part
            else:
                if current:
                    pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces


def _split_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph at whitespace, keeping the original separators.

    A single word longer than max_chars (e.g. a long URL) is cut, because exceeding the
    embedding model's input limit would silently drop its end anyway.
    """
    pieces: list[str] = []
    start: int | None = None
    end = 0

    for word in _WORD.finditer(paragraph):
        if start is not None and word.end() - start <= max_chars:
            end = word.end()
            continue
        if start is not None:
            pieces.append(paragraph[start:end])
        start = word.start()
        while word.end() - start > max_chars:
            pieces.append(paragraph[start : start + max_chars])
            start += max_chars
        end = word.end()

    if start is not None:
        pieces.append(paragraph[start:end])
    return pieces
