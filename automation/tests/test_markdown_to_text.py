from automation.src.markdown.to_text import build_retrieval_chunks, markdown_to_text


def test_headings_keep_their_text_and_lose_their_markers():
    md = "# CHAPTER I\n\n## GENERAL PROVISIONS\n\n#### Article 1\n\nBody text.\n"
    assert markdown_to_text(md) == (
        "CHAPTER I\n\nGENERAL PROVISIONS\n\nArticle 1\n\nBody text.\n"
    )


def test_trailing_hard_break_spaces_are_dropped():
    # The curated corpus terminates most lines with two spaces.
    md = "a. first item;  \nb. second item;  \n"
    assert markdown_to_text(md) == "a. first item;\nb. second item;\n"


def test_nested_bullets_fall_back_to_their_clause_markers():
    md = "1. numbered item\n   - b. lettered item\n      - i. roman item\n"
    assert markdown_to_text(md) == "1. numbered item\nb. lettered item\ni. roman item\n"


def test_heading_text_that_starts_with_a_bullet_loses_it_too():
    # Real corpus line: "## - BUPATI MINAHASA TENGGARA,".
    assert markdown_to_text("## - BUPATI MINAHASA TENGGARA,\n") == (
        "BUPATI MINAHASA TENGGARA,\n"
    )


def test_a_malformed_heading_marker_is_left_as_body_text():
    # "#: PERATURAN" is not a heading (no space after the #), and guessing at
    # malformed source belongs to corpus curation, not to this converter.
    assert markdown_to_text("#: PERATURAN\n") == "#: PERATURAN\n"


def test_numbered_items_keep_their_markers():
    assert markdown_to_text("1. one\n2. two\n") == "1. one\n2. two\n"


def test_emphasis_code_and_links_are_stripped():
    md = "The **Regional** Government shall *coordinate* `services` [here](http://x.id).\n"
    assert markdown_to_text(md) == (
        "The Regional Government shall coordinate services here.\n"
    )


def test_horizontal_rules_are_dropped():
    assert markdown_to_text("Para one.\n\n---\n\nPara two.\n") == "Para one.\n\nPara two.\n"


def test_blank_line_runs_collapse_to_one():
    assert markdown_to_text("One.\n\n\n\nTwo.\n") == "One.\n\nTwo.\n"


def test_empty_input_produces_empty_output():
    assert markdown_to_text("") == ""
    assert markdown_to_text("\n\n   \n") == ""


def test_output_carries_no_markdown_syntax():
    md = "#### Article 5\n\nText.  \n\n   - a. item;  \n"
    text = markdown_to_text(md)
    assert "#" not in text
    assert "- a." not in text
    assert not any(line.endswith(" ") for line in text.splitlines())


SOURCE_MD = """# BAB I

#### Pasal 1

Isi pasal satu.

#### Pasal 2

Isi pasal dua.
"""

TRANSLATED_MD = """# CHAPTER I

#### Article 1

Content of article one.

#### Article 2

Content of article two.
"""


def test_build_retrieval_chunks_pairs_source_to_translation_when_aligned():
    records, alignment = build_retrieval_chunks(SOURCE_MD, TRANSLATED_MD)

    assert alignment.fully_aligned is True
    assert (alignment.paired, alignment.total) == (2, 2)
    assert len(records) == 2
    assert records[0]["translated_text"].startswith("CHAPTER I")
    assert records[0]["text"].startswith("BAB I")
    assert "Article 2" in records[1]["translated_text"]
    assert "Pasal 2" in records[1]["text"]


def test_build_retrieval_chunks_ignores_a_one_sided_boundary_from_a_broken_heading():
    # The PDF cut the heading line, leaving a stray "body" only the source has.
    source = SOURCE_MD.replace("#### Pasal 1", "#### Pasal 0 Igihano cy'\n\nubusambanyi\n\n#### Pasal 1")
    translated = TRANSLATED_MD.replace("#### Article 1", "#### Article 0: Penalty\n\n#### Article 1")
    # Same in the preamble: only the translation has text before the first heading.
    records, alignment = build_retrieval_chunks(source, "Preamble.\n\n" + translated)

    assert alignment.fully_aligned is True
    assert len(records) == 2
    assert "ubusambanyi" in records[0]["text"]
    assert "Isi pasal satu." in records[0]["text"]
    assert records[0]["heading"] == "CHAPTER I"
    assert "Pasal 2" in records[1]["text"]


def test_build_retrieval_chunks_keeps_one_record_per_heading_section():
    # Retrieval granularity must stay per-Pasal, not per packed translation
    # unit -- rag.retriever cites sentences within a single chunk.
    records, _ = build_retrieval_chunks(SOURCE_MD, TRANSLATED_MD)
    assert [r["section_id"] for r in records] == [0, 1]
    assert all(r["chunk_index"] == 0 for r in records)
    assert all(r["type"] == "structural" for r in records)


def test_build_retrieval_chunks_records_are_plain_text():
    records, _ = build_retrieval_chunks(SOURCE_MD, TRANSLATED_MD)
    assert all("#" not in r["translated_text"] for r in records)


def test_build_retrieval_chunks_still_pairs_a_section_relabelled_by_the_translation():
    # A heading the translation re-levelled ("#### Article 2" -> "### Article 2")
    # used to flip the whole file to unaligned; clause-anchor pairing keeps it.
    drifted = TRANSLATED_MD.replace("#### Article 2", "### Article 2")
    records, alignment = build_retrieval_chunks(SOURCE_MD, drifted)

    assert alignment.fully_aligned is True
    assert len(records) == 2
    assert "Pasal 2" in records[1]["text"]


def test_build_retrieval_chunks_leaves_a_translation_only_section_unpaired():
    # An extra section the source has no counterpart for gets text="" while
    # the sections around it stay paired.
    extended = TRANSLATED_MD + "\n#### Article 3\n\nContent of article three.\n"
    records, alignment = build_retrieval_chunks(SOURCE_MD, extended)

    assert [bool(r["text"]) for r in records] == [True, True, False]
    assert alignment.paired == 2
    assert alignment.total == 3
    assert alignment.unpaired == 1
    assert alignment.fully_aligned is False


def test_build_retrieval_chunks_never_emits_an_empty_translated_text():
    # One empty translated_text makes rag.store discard the whole file, so a
    # section that renders to nothing is dropped instead.
    records, _ = build_retrieval_chunks(SOURCE_MD, TRANSLATED_MD + "\n\n---\n")
    assert all(r["translated_text"].strip() for r in records)
