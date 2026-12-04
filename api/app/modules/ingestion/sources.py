"""Reading source files to index."""

from dataclasses import dataclass
from pathlib import Path

# documents.source of the owner's own markdown (the content/ folder). Only this source may pin
# chunks: text from other sources (GitHub repositories) can be written by other people.
CONTENT_SOURCE = "content"


@dataclass(frozen=True)
class SourceFile:
    """A file to index: its path relative to the source root (POSIX style) and its text."""

    path: str
    text: str


def load_markdown_files(directory: Path) -> list[SourceFile]:
    """Every markdown file under directory, sorted by path.

    Skipped: README.md files (they describe the folder for people) and anything whose name, or
    the name of a folder above it, starts with "_" (e.g. _assistant.md, the owner's rules for
    the assistant, or a _private/ folder): neither is content to search and quote.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Content directory not found: {directory}")

    files = [
        SourceFile(path=file.relative_to(directory).as_posix(), text=file.read_text("utf-8"))
        for file in directory.rglob("*.md")
        if file.is_file() and file.name.lower() != "readme.md" and not _is_private(file, directory)
    ]
    return sorted(files, key=lambda file: file.path)


def _is_private(file: Path, directory: Path) -> bool:
    return any(part.startswith("_") for part in file.relative_to(directory).parts)
