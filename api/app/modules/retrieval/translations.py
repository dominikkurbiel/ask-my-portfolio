"""Which documents a search leaves out so that it reads the question's language.

Measured: with English content only, Haiku pasted cited English sentences into Polish answers.
A file can have a Polish translation next to it ("cv.pl.md" next to "cv.md"). A Polish question
then searches the translation and an English one the original; a file with no translation is
searched for any language, since an English passage is better than none. When the language is
unknown ("Python?"), the originals are searched: both versions would bring the same facts twice.
"""

from collections.abc import Iterable

from app.modules.language import Language, language_of_path, original_path

# (source, path): how a document is identified
type DocumentKey = tuple[str, str]


def skipped_translations(
    documents: Iterable[DocumentKey], language: Language | None
) -> set[DocumentKey]:
    """The documents to leave out for a question in `language` (translations when unknown)."""
    language = language or "en"  # the originals are English
    documents = list(documents)
    # Each original (source, path) with the languages it is available in
    available: dict[DocumentKey, set[Language]] = {}
    for source, path in documents:
        available.setdefault((source, original_path(path)), set()).add(language_of_path(path))
    return {
        (source, path)
        for source, path in documents
        if language_of_path(path) != language
        and language in available[(source, original_path(path))]
    }
