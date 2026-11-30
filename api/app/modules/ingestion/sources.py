"""Reading source files to index."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceFile:
    """A file to index: its path relative to the source root (POSIX style) and its text."""

    path: str
    text: str


def load_markdown_files(directory: Path) -> list[SourceFile]:
    """Every markdown file under directory, sorted by path.

    README.md files are skipped: they describe the folder for people, they aren't content.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Content directory not found: {directory}")

    files = [
        SourceFile(path=file.relative_to(directory).as_posix(), text=file.read_text("utf-8"))
        for file in directory.rglob("*.md")
        if file.is_file() and file.name.lower() != "readme.md"
    ]
    return sorted(files, key=lambda file: file.path)
