"""skipped_translations: which documents a search leaves out for the question's language.

Measured: with English content, Haiku pasted cited English sentences into Polish answers.
With a Polish translation next to a file (cv.pl.md next to cv.md), a Polish question searches
the translation only, and an English one the original only. A file with no translation is
searched for every language: better an English passage than none.
"""

from app.modules.retrieval import skipped_translations

CONTENT = "content"


def test_unknown_language_reads_the_originals_only() -> None:
    # Both versions would fill the results with the same facts twice
    documents = [(CONTENT, "cv.md"), (CONTENT, "cv.pl.md"), (CONTENT, "about.pl.md")]

    assert skipped_translations(documents, None) == {(CONTENT, "cv.pl.md")}


def test_polish_question_skips_an_english_file_that_has_a_polish_version() -> None:
    documents = [(CONTENT, "cv.md"), (CONTENT, "cv.pl.md")]

    assert skipped_translations(documents, "pl") == {(CONTENT, "cv.md")}


def test_english_question_skips_the_polish_version() -> None:
    documents = [(CONTENT, "cv.md"), (CONTENT, "cv.pl.md")]

    assert skipped_translations(documents, "en") == {(CONTENT, "cv.pl.md")}


def test_file_without_a_translation_is_never_skipped() -> None:
    documents = [(CONTENT, "about.md"), (CONTENT, "notes.pl.md")]

    assert skipped_translations(documents, "pl") == set()
    assert skipped_translations(documents, "en") == set()


def test_only_a_file_in_the_same_folder_counts_as_a_translation() -> None:
    documents = [(CONTENT, "cv.md"), (CONTENT, "old/cv.pl.md")]

    assert skipped_translations(documents, "pl") == set()


def test_only_a_file_of_the_same_source_counts_as_a_translation() -> None:
    documents = [("github:jane/app", "cv.md"), (CONTENT, "cv.pl.md")]

    assert skipped_translations(documents, "pl") == set()
    assert skipped_translations(documents, "en") == set()


def test_each_file_is_paired_with_its_own_translation() -> None:
    documents = [
        (CONTENT, "cv.md"),
        (CONTENT, "cv.pl.md"),
        (CONTENT, "about.md"),
        (CONTENT, "about.pl.md"),
        (CONTENT, "links.md"),
    ]

    assert skipped_translations(documents, "pl") == {(CONTENT, "cv.md"), (CONTENT, "about.md")}
    assert skipped_translations(documents, "en") == {
        (CONTENT, "cv.pl.md"),
        (CONTENT, "about.pl.md"),
    }
