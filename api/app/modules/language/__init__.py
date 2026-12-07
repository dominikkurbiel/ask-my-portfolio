"""The two languages the assistant works in: telling them apart in text and in file names."""

from app.modules.language.detection import Language, detect_language
from app.modules.language.paths import language_of_path, original_path

__all__ = ["Language", "detect_language", "language_of_path", "original_path"]
