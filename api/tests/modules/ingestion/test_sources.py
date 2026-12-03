"""Loading markdown content files from a directory."""

from pathlib import Path

import pytest

from app.config import REPO_ROOT
from app.modules.ingestion import SourceFile, load_markdown_files


def write(root: Path, relative: str, text: str) -> None:
    file = root / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def test_returns_markdown_files_recursively_with_posix_relative_paths(tmp_path: Path) -> None:
    write(tmp_path, "cv.md", "# CV\n")
    write(tmp_path, "notes/projects/billing.md", "# Billing\n")

    files = load_markdown_files(tmp_path)

    assert {file.path for file in files} == {"cv.md", "notes/projects/billing.md"}


def test_files_are_sorted_by_path(tmp_path: Path) -> None:
    write(tmp_path, "b.md", "B")
    write(tmp_path, "notes/c.md", "C")
    write(tmp_path, "a.md", "A")

    files = load_markdown_files(tmp_path)

    assert [file.path for file in files] == ["a.md", "b.md", "notes/c.md"]


def test_file_text_is_read_as_utf8_with_polish_characters(tmp_path: Path) -> None:
    text = "# Zażółć gęślą jaźń\n\nŁódź, Kraków — Gdańsk.\n"
    write(tmp_path, "o-mnie.md", text)

    files = load_markdown_files(tmp_path)

    assert files == [SourceFile(path="o-mnie.md", text=text)]


def test_readme_files_are_skipped_in_any_letter_case_and_at_any_depth(tmp_path: Path) -> None:
    write(tmp_path, "README.md", "About this folder")
    write(tmp_path, "notes/readme.md", "About notes")
    write(tmp_path, "notes/deep/Readme.md", "About deep notes")
    write(tmp_path, "notes/deep/content.md", "Real content")

    files = load_markdown_files(tmp_path)

    assert [file.path for file in files] == ["notes/deep/content.md"]


def test_non_markdown_files_are_ignored(tmp_path: Path) -> None:
    write(tmp_path, "cv.md", "# CV\n")
    write(tmp_path, "photo.png", "not really an image")
    write(tmp_path, "notes.txt", "plain text")
    write(tmp_path, "draft.md.bak", "backup")

    files = load_markdown_files(tmp_path)

    assert [file.path for file in files] == ["cv.md"]


def test_empty_directory_returns_no_files(tmp_path: Path) -> None:
    files = load_markdown_files(tmp_path)

    assert files == []


def test_missing_directory_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"

    with pytest.raises(FileNotFoundError):
        load_markdown_files(missing)


def test_sample_content_contains_cv_and_about_only() -> None:
    files = load_markdown_files(REPO_ROOT / "content.example")

    assert sorted(file.path for file in files) == ["about.md", "cv.md"]


def test_files_starting_with_underscore_are_skipped_at_any_depth(tmp_path: Path) -> None:
    write(tmp_path, "_assistant.md", "Rules for the assistant")
    write(tmp_path, "notes/_notes.md", "Private notes")
    write(tmp_path, "notes/deep/_draft.md", "Draft")
    write(tmp_path, "cv.md", "# CV\n")
    write(tmp_path, "notes/deep/content.md", "Real content")

    files = load_markdown_files(tmp_path)

    assert [file.path for file in files] == ["cv.md", "notes/deep/content.md"]


def test_files_inside_folders_starting_with_underscore_are_skipped(tmp_path: Path) -> None:
    write(tmp_path, "_private/notes.md", "Private notes")
    write(tmp_path, "work/_drafts/idea.md", "Draft idea")
    write(tmp_path, "cv.md", "# CV\n")

    files = load_markdown_files(tmp_path)

    assert [file.path for file in files] == ["cv.md"]
