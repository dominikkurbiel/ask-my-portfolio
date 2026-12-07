"""A content file's language from its name: "cv.pl.md" is the Polish version of "cv.md".

The translation's name must match the original's exactly, case included: "cv.pl.md" pairs
with "cv.md", not with "CV.md".
"""

from pathlib import PurePosixPath

from app.modules.language.detection import Language

# The suffix of a Polish translation, before the extension
POLISH_SUFFIX = ".pl"


def language_of_path(path: str) -> Language:
    """Polish for a file named like "cv.pl.md", English (the default) for any other."""
    stem = PurePosixPath(path).stem
    return "pl" if stem.casefold().endswith(POLISH_SUFFIX) else "en"


def original_path(path: str) -> str:
    """The path of the file a translation belongs to: "notes/cv.pl.md" -> "notes/cv.md"."""
    if language_of_path(path) == "en":
        return path
    file = PurePosixPath(path)
    return str(file.with_name(file.stem[: -len(POLISH_SUFFIX)] + file.suffix))
