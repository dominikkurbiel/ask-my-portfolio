import pytest

from app.config import REPO_ROOT
from app.modules.ingestion import Chunk, chunk_markdown, chunking_fingerprint

SAMPLE_CV = REPO_ROOT / "content.example" / "cv.md"


def paths(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [chunk.heading_path for chunk in chunks]


# Headings and heading paths


def test_nested_headings_build_full_heading_path() -> None:
    markdown = "# Title\n\n## Section\n\n### Subsection\n\n#### Detail\n\nDeep text.\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Title", "Section", "Subsection", "Detail")
    assert chunks[0].content == "Deep text."


def test_heading_text_is_stripped_of_hashes_and_whitespace() -> None:
    markdown = "##    Spaced heading   \n\nBody.\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0].heading_path == ("Spaced heading",)


def test_all_six_heading_levels_are_recognised() -> None:
    markdown = "# H1\n## H2\n### H3\n#### H4\n##### H5\n###### H6\nBody.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("H1", "H2", "H3", "H4", "H5", "H6")]


def test_hash_without_following_space_is_not_a_heading() -> None:
    markdown = "## Tags\n\n#python #fastapi\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Tags",)
    assert chunks[0].content == "#python #fastapi"


def test_seven_hashes_are_not_a_heading() -> None:
    markdown = "## Section\n\n####### not a heading\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Section",)]
    assert chunks[0].content == "####### not a heading"


def test_skipped_heading_level_keeps_only_existing_ancestors() -> None:
    markdown = "# Title\n\n### Jumped\n\nText.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Title", "Jumped")]


def test_sibling_heading_after_deeper_one_replaces_both_levels() -> None:
    markdown = "# T\n## S\n### A\nText A.\n#### A1\nText A1.\n### B\nText B.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [
        ("T", "S", "A"),
        ("T", "S", "A", "A1"),
        ("T", "S", "B"),
    ]


def test_higher_level_heading_resets_everything_below_it() -> None:
    markdown = "# T\n## First\n### Deep\n#### Deeper\nDeep text.\n## Second\nSecond text.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("T", "First", "Deep", "Deeper"), ("T", "Second")]


# Text outside sub-sections


def test_text_under_top_title_becomes_chunk_with_title_path() -> None:
    markdown = "# Jane Doe\n\nIntro line.\n\n## Profile\n\nProfile text.\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0] == Chunk(heading_path=("Jane Doe",), content="Intro line.")


def test_text_before_any_heading_has_empty_path() -> None:
    markdown = "Preamble text.\n\n# Title\n\nBody.\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0] == Chunk(heading_path=(), content="Preamble text.")
    assert chunks[1].heading_path == ("Title",)


def test_markdown_without_headings_gives_single_chunk_with_empty_path() -> None:
    markdown = "Just some text.\n\nAnd another paragraph.\n"

    chunks = chunk_markdown(markdown)

    assert chunks == [Chunk(heading_path=(), content="Just some text.\n\nAnd another paragraph.")]


# Empty sections


def test_heading_followed_directly_by_subheading_produces_no_chunk() -> None:
    markdown = "# Title\n## Parent\n### Child\nChild text.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Title", "Parent", "Child")]


def test_section_with_only_whitespace_produces_no_chunk() -> None:
    markdown = "## Empty\n\n   \n\t\n\n## Full\n\nText.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Full",)]


def test_trailing_heading_without_body_produces_no_chunk() -> None:
    markdown = "## Full\n\nText.\n\n## Empty at the end\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Full",)]


# HTML comments


def test_inline_html_comment_is_removed() -> None:
    markdown = "## Section\n\nVisible <!-- secret note --> text.\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    assert "secret note" not in chunks[0].content
    assert "<!--" not in chunks[0].content
    assert chunks[0].content.startswith("Visible")
    assert chunks[0].content.endswith("text.")


def test_multiline_html_comment_is_removed() -> None:
    markdown = (
        "## Section\n\nBefore.\n\n<!--\nTODO: rewrite this\nsecond hidden line\n-->\n\nAfter.\n"
    )

    chunks = chunk_markdown(markdown)

    assert chunks == [Chunk(heading_path=("Section",), content="Before.\n\nAfter.")]


def test_section_with_only_a_comment_produces_no_chunk() -> None:
    markdown = "## Hidden\n\n<!-- fill in later\nmaybe next week -->\n\n## Shown\n\nText.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Shown",)]


# Whitespace and paragraphs


def test_content_is_trimmed() -> None:
    markdown = "## Section\n\n\n   Text with surrounding space.   \n\n\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0].content == "Text with surrounding space."


def test_paragraphs_are_separated_by_single_blank_line() -> None:
    markdown = "## Section\n\nFirst paragraph.\n\n\n\nSecond paragraph.\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0].content == "First paragraph.\n\nSecond paragraph."


def test_lines_within_a_paragraph_keep_their_line_breaks() -> None:
    markdown = "## Section\n\n- first item\n- second item\n"

    chunks = chunk_markdown(markdown)

    assert chunks[0].content == "- first item\n- second item"


# Code fences


def test_hash_lines_inside_code_fence_are_not_headings() -> None:
    markdown = "## Setup\n\n```bash\n# install dependencies\nuv sync\n## not a heading\n```\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    assert chunks[0].heading_path == ("Setup",)
    assert "# install dependencies" in chunks[0].content
    assert "## not a heading" in chunks[0].content


def test_heading_after_closed_code_fence_is_recognised_again() -> None:
    markdown = "## Setup\n\n```\n# comment\n```\n\n## Usage\n\nRun it.\n"

    chunks = chunk_markdown(markdown)

    assert paths(chunks) == [("Setup",), ("Usage",)]


# Unicode


def test_polish_characters_are_preserved() -> None:
    markdown = (
        "# Doświadczenie\n\n## Właściwości źródeł\n\nZażółć gęślą jaźń — ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ.\n"
    )

    chunks = chunk_markdown(markdown)

    assert chunks == [
        Chunk(
            heading_path=("Doświadczenie", "Właściwości źródeł"),
            content="Zażółć gęślą jaźń — ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ.",
        )
    ]


# Splitting long sections


def test_section_within_limit_is_not_split() -> None:
    body = "a" * 100

    chunks = chunk_markdown(f"## Section\n\n{body}\n", max_chars=100)

    assert chunks == [Chunk(heading_path=("Section",), content=body)]


def test_long_section_is_split_on_paragraph_boundaries_with_same_path() -> None:
    paragraphs = [f"Paragraph {i} " + "x" * 30 for i in range(6)]
    body = "\n\n".join(paragraphs)

    chunks = chunk_markdown(f"# T\n## S\n\n{body}\n", max_chars=100)

    assert len(chunks) > 1
    assert all(chunk.heading_path == ("T", "S") for chunk in chunks)
    assert all(len(chunk.content) <= 100 for chunk in chunks)
    assert "\n\n".join(chunk.content for chunk in chunks) == body


def test_paragraphs_are_packed_greedily() -> None:
    # 40 chars each: two fit in 100 (40 + 2 + 40 = 82), three do not (124)
    paragraphs = [str(i) * 40 for i in range(5)]
    body = "\n\n".join(paragraphs)

    chunks = chunk_markdown(f"## S\n\n{body}\n", max_chars=100)

    assert [chunk.content for chunk in chunks] == [
        f"{paragraphs[0]}\n\n{paragraphs[1]}",
        f"{paragraphs[2]}\n\n{paragraphs[3]}",
        paragraphs[4],
    ]


def test_split_chunks_keep_document_order_before_next_section() -> None:
    paragraphs = [str(i) * 60 for i in range(3)]
    body = "\n\n".join(paragraphs)
    markdown = f"## Long\n\n{body}\n\n## Next\n\nAfter.\n"

    chunks = chunk_markdown(markdown, max_chars=100)

    assert [chunk.content for chunk in chunks] == [*paragraphs, "After."]
    assert paths(chunks) == [("Long",), ("Long",), ("Long",), ("Next",)]


def test_oversized_paragraph_is_split_at_whitespace_without_losing_text() -> None:
    words = [f"word{i:02d}" for i in range(40)]
    paragraph = " ".join(words)

    chunks = chunk_markdown(f"## S\n\n{paragraph}\n", max_chars=50)

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 50 for chunk in chunks)
    assert " ".join(chunk.content for chunk in chunks) == paragraph


def test_oversized_paragraph_never_cuts_words_in_half() -> None:
    words = [f"słowo{i:02d}" for i in range(40)]
    paragraph = " ".join(words)

    chunks = chunk_markdown(f"## S\n\n{paragraph}\n", max_chars=50)

    pieces = [word for chunk in chunks for word in chunk.content.split()]
    assert pieces == words


def test_oversized_paragraph_sits_between_normally_packed_paragraphs() -> None:
    long_paragraph = " ".join(["word"] * 40)  # 199 chars
    body = f"Short intro.\n\n{long_paragraph}\n\nShort outro."

    chunks = chunk_markdown(f"## S\n\n{body}\n", max_chars=50)

    assert chunks[0].content.startswith("Short intro.")
    assert chunks[-1].content.endswith("Short outro.")
    assert all(len(chunk.content) <= 50 for chunk in chunks)
    all_words = [word for chunk in chunks for word in chunk.content.split()]
    assert all_words == body.split()


# Chunk.text


def test_text_joins_heading_path_and_content() -> None:
    chunk = Chunk(heading_path=("Jane Doe", "Work experience", "Acme"), content="Built things.")

    assert chunk.text == "Jane Doe > Work experience > Acme\n\nBuilt things."


def test_text_with_single_heading() -> None:
    chunk = Chunk(heading_path=("Profile",), content="Engineer.")

    assert chunk.text == "Profile\n\nEngineer."


def test_text_with_empty_path_is_just_content() -> None:
    chunk = Chunk(heading_path=(), content="Loose text.")

    assert chunk.text == "Loose text."


# Empty input


def test_empty_markdown_returns_no_chunks() -> None:
    assert chunk_markdown("") == []


def test_whitespace_only_markdown_returns_no_chunks() -> None:
    assert chunk_markdown("  \n\n\t \n") == []


def test_headings_only_markdown_returns_no_chunks() -> None:
    assert chunk_markdown("# Title\n## Section\n### Sub\n") == []


# Document order


def test_chunks_come_out_in_document_order() -> None:
    markdown = "Intro.\n# A\nText A.\n## B\nText B.\n## C\nText C.\n# D\nText D.\n"

    chunks = chunk_markdown(markdown)

    assert [chunk.content for chunk in chunks] == [
        "Intro.",
        "Text A.",
        "Text B.",
        "Text C.",
        "Text D.",
    ]


# Sample CV


def test_sample_cv_has_nested_billing_service_chunk() -> None:
    chunks = chunk_markdown(SAMPLE_CV.read_text(encoding="utf-8"))

    billing = [chunk for chunk in chunks if chunk.heading_path[-1:] == ("Billing service",)]
    assert len(billing) == 1
    assert "Work experience" in billing[0].heading_path
    assert len(billing[0].heading_path) == 4


def test_sample_cv_heading_without_own_body_produces_no_chunk() -> None:
    chunks = chunk_markdown(SAMPLE_CV.read_text(encoding="utf-8"))

    assert all(chunk.heading_path[-1:] != ("Work experience",) for chunk in chunks)


def test_sample_cv_chunks_are_non_empty_and_within_default_limit() -> None:
    chunks = chunk_markdown(SAMPLE_CV.read_text(encoding="utf-8"))

    assert chunks
    assert all(chunk.content for chunk in chunks)
    assert all(chunk.content == chunk.content.strip() for chunk in chunks)
    assert all(len(chunk.content) <= 1500 for chunk in chunks)


# Chunking fingerprint (stored on documents, so a change in chunking triggers a re-chunk)


def test_chunking_fingerprint_is_stable_for_the_same_max_chars() -> None:
    first = chunking_fingerprint(1500)

    second = chunking_fingerprint(1500)

    assert first == second


def test_chunking_fingerprint_differs_for_different_max_chars() -> None:
    default = chunking_fingerprint(1500)

    smaller = chunking_fingerprint(1000)

    assert default != smaller


def test_chunking_fingerprint_is_a_readable_string_containing_max_chars() -> None:
    fingerprint = chunking_fingerprint(1234)

    assert isinstance(fingerprint, str)
    assert fingerprint.strip()
    assert "1234" in fingerprint


def test_chunking_fingerprint_names_the_current_chunker_version() -> None:
    assert chunking_fingerprint(1500) == "markdown-v2/max-1500"


# Pinned sections (<!-- pin -->): always sent to the model, whatever the question


def pinned_paths(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [chunk.heading_path for chunk in chunks if chunk.pinned]


def test_chunk_is_not_pinned_by_default() -> None:
    chunk = Chunk(("Profile",), "Engineer.")

    assert chunk.pinned is False


def test_chunk_can_be_created_as_pinned() -> None:
    chunk = Chunk(("Profile",), "Engineer.", pinned=True)

    assert chunk.pinned is True


def test_sections_without_a_marker_are_not_pinned() -> None:
    markdown = "# CV\n\n## Profile\n\nEngineer.\n\n## Skills\n\nPython.\n"

    chunks = chunk_markdown(markdown)

    assert chunks
    assert not any(chunk.pinned for chunk in chunks)


def test_pin_marker_pins_its_section() -> None:
    markdown = "# CV\n\n## Profile\n\n<!-- pin -->\n\nEngineer with 8 years of experience.\n"

    chunks = chunk_markdown(markdown)

    assert chunks == [Chunk(("CV", "Profile"), "Engineer with 8 years of experience.", pinned=True)]


def test_pin_marker_pins_only_its_own_section() -> None:
    markdown = (
        "# CV\n\nIntro.\n\n"
        "## Profile\n\n<!-- pin -->\nEngineer.\n\n"
        "## Skills\n\nPython.\n\n"
        "## Languages\n\nPolish.\n"
    )

    chunks = chunk_markdown(markdown)

    assert [(chunk.heading_path, chunk.pinned) for chunk in chunks] == [
        (("CV",), False),
        (("CV", "Profile"), True),
        (("CV", "Skills"), False),
        (("CV", "Languages"), False),
    ]


def test_pin_marker_at_the_end_of_a_section_pins_it() -> None:
    markdown = "## Profile\n\nEngineer.\n\nLikes testing.\n\n<!-- pin -->\n\n## Skills\n\nPython.\n"

    chunks = chunk_markdown(markdown)

    assert pinned_paths(chunks) == [("Profile",)]


def test_pin_marker_inline_in_a_paragraph_pins_the_section() -> None:
    markdown = "## Profile\n\nEngineer. <!-- pin --> Likes testing.\n\n## Skills\n\nPython.\n"

    chunks = chunk_markdown(markdown)

    assert pinned_paths(chunks) == [("Profile",)]


def test_pin_marker_in_parent_section_does_not_pin_its_subsections() -> None:
    markdown = (
        "## Work experience\n\n<!-- pin -->\nTen years in total.\n\n"
        "### Acme\n\nBuilt billing.\n\n"
        "### Bright Studio\n\nBuilt frontends.\n"
    )

    chunks = chunk_markdown(markdown)

    assert [(chunk.heading_path, chunk.pinned) for chunk in chunks] == [
        (("Work experience",), True),
        (("Work experience", "Acme"), False),
        (("Work experience", "Bright Studio"), False),
    ]


def test_pin_marker_in_subsection_does_not_pin_its_parent() -> None:
    markdown = "## Work experience\n\nTen years.\n\n### Acme\n\n<!-- pin -->\nBuilt billing.\n"

    chunks = chunk_markdown(markdown)

    assert [(chunk.heading_path, chunk.pinned) for chunk in chunks] == [
        (("Work experience",), False),
        (("Work experience", "Acme"), True),
    ]


def test_pin_marker_before_any_heading_pins_the_preamble() -> None:
    markdown = "<!-- pin -->\nPreamble.\n\n# Title\n\nBody.\n"

    chunks = chunk_markdown(markdown)

    assert [(chunk.heading_path, chunk.pinned) for chunk in chunks] == [
        ((), True),
        (("Title",), False),
    ]


def test_every_piece_of_a_split_pinned_section_is_pinned() -> None:
    paragraphs = [f"Paragraph {i} " + "x" * 30 for i in range(6)]
    body = "\n\n".join(paragraphs)
    markdown = f"## Profile\n\n<!-- pin -->\n\n{body}\n\n## Skills\n\nPython.\n"

    chunks = chunk_markdown(markdown, max_chars=100)

    profile = [chunk for chunk in chunks if chunk.heading_path == ("Profile",)]
    assert len(profile) > 1
    assert all(chunk.pinned for chunk in profile)
    assert [chunk.pinned for chunk in chunks if chunk.heading_path == ("Skills",)] == [False]


@pytest.mark.parametrize(
    "marker",
    ["<!-- pin -->", "<!--pin-->", "<!-- PIN -->", "<!--  pin  -->", "<!-- Pin -->"],
)
def test_pin_marker_spelling_is_tolerant(marker: str) -> None:
    markdown = f"## Profile\n\n{marker}\nEngineer.\n"

    chunks = chunk_markdown(markdown)

    assert [chunk.pinned for chunk in chunks] == [True]


def test_multiline_pin_marker_with_surrounding_whitespace_pins() -> None:
    markdown = "## Profile\n\n<!--\n  pin\n-->\nEngineer.\n"

    chunks = chunk_markdown(markdown)

    assert [chunk.pinned for chunk in chunks] == [True]


@pytest.mark.parametrize(
    "comment",
    [
        "<!-- note -->",
        "<!-- pinned later? -->",
        "<!-- pin this later -->",
        "<!-- unpin -->",
        "<!-- spin -->",
        "<!---->",
    ],
)
def test_other_comments_do_not_pin(comment: str) -> None:
    markdown = f"## Profile\n\n{comment}\nEngineer.\n"

    chunks = chunk_markdown(markdown)

    assert [chunk.pinned for chunk in chunks] == [False]


def test_word_pin_in_plain_text_does_not_pin() -> None:
    markdown = "## Profile\n\npin -- or <pin> -- are just words here.\n"

    chunks = chunk_markdown(markdown)

    assert [chunk.pinned for chunk in chunks] == [False]


def test_pin_marker_does_not_appear_in_content_or_text() -> None:
    markdown = "## Profile\n\n<!-- pin -->\nEngineer. <!-- PIN --> Likes testing.\n"

    chunks = chunk_markdown(markdown)

    assert len(chunks) == 1
    assert "<!--" not in chunks[0].content
    assert "pin" not in chunks[0].content.lower()
    assert "pin" not in chunks[0].text.lower()


@pytest.mark.parametrize(
    "pinned_markdown",
    [
        "# CV\n\n## Profile\n\n<!-- pin -->\n\nEngineer.\n\nLikes testing.\n",
        "# CV\n\n## Profile\n<!-- pin -->\nEngineer.\n\nLikes testing.\n",
        "# CV\n\n## Profile\n\nEngineer.\n\nLikes testing.\n\n<!-- pin -->\n",
        "# CV\n\n## Profile\n\nEngineer.\n<!-- pin -->\n\nLikes testing.\n",
    ],
)
def test_pin_marker_does_not_change_content_or_text(pinned_markdown: str) -> None:
    plain = chunk_markdown("# CV\n\n## Profile\n\nEngineer.\n\nLikes testing.\n")

    pinned = chunk_markdown(pinned_markdown)

    assert [(chunk.heading_path, chunk.content, chunk.text) for chunk in pinned] == [
        (chunk.heading_path, chunk.content, chunk.text) for chunk in plain
    ]


def test_inline_pin_marker_does_not_change_content() -> None:
    plain = chunk_markdown("## Profile\n\nEngineer. Likes testing.\n")

    pinned = chunk_markdown("## Profile\n\nEngineer. <!-- pin --> Likes testing.\n")

    assert [chunk.content for chunk in pinned] == [chunk.content for chunk in plain]


def test_split_pinned_section_has_the_same_pieces_as_without_the_marker() -> None:
    body = "\n\n".join(f"Akapit {i}: zażółć gęślą jaźń." for i in range(8))
    plain = chunk_markdown(f"## Profil\n\n{body}\n", max_chars=80)

    pinned = chunk_markdown(f"## Profil\n\n<!-- pin -->\n\n{body}\n", max_chars=80)

    assert len(plain) > 1
    assert [(chunk.heading_path, chunk.content) for chunk in pinned] == [
        (chunk.heading_path, chunk.content) for chunk in plain
    ]
    assert all(chunk.pinned for chunk in pinned)


def test_section_with_only_the_pin_marker_produces_no_chunk() -> None:
    markdown = "## Empty\n\n<!-- pin -->\n\n## Full\n\nText.\n"

    chunks = chunk_markdown(markdown)

    assert [(chunk.heading_path, chunk.pinned) for chunk in chunks] == [(("Full",), False)]


def test_pin_marker_inside_a_code_fence_does_not_pin() -> None:
    markdown = "## Setup\n\n```html\n<!-- pin -->\n<p>Hello</p>\n```\n\n## Usage\n\nRun it.\n"

    chunks = chunk_markdown(markdown)

    assert chunks
    assert not any(chunk.pinned for chunk in chunks)


def test_pin_marker_after_a_closed_code_fence_pins() -> None:
    markdown = "## Setup\n\n```bash\nuv sync\n```\n\n<!-- pin -->\n\n## Usage\n\nRun it.\n"

    chunks = chunk_markdown(markdown)

    assert pinned_paths(chunks) == [("Setup",)]


def test_pinned_polish_section_keeps_its_characters() -> None:
    markdown = "# Życiorys\n\n## Podsumowanie\n\n<!-- pin -->\nZażółć gęślą jaźń — ąćęłńóśźż.\n"

    chunks = chunk_markdown(markdown)

    assert chunks == [
        Chunk(("Życiorys", "Podsumowanie"), "Zażółć gęślą jaźń — ąćęłńóśźż.", pinned=True)
    ]


def test_sample_cv_pins_exactly_the_profile_section() -> None:
    chunks = chunk_markdown(SAMPLE_CV.read_text(encoding="utf-8"))

    pinned = [chunk for chunk in chunks if chunk.pinned]
    assert pinned
    assert {chunk.heading_path[-1] for chunk in pinned} == {"Profile"}
    assert [chunk for chunk in chunks if chunk.heading_path[-1:] == ("Profile",)] == pinned
    assert all("<!--" not in chunk.content for chunk in pinned)
