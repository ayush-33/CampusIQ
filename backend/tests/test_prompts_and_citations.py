"""Offline tests for Phase 7 schemas, grounded prompts, and citation parsing.

Verifies:
- AskRequest validation (question length, trimming, empty rejection, top_k bounds, boolean rejection, document_id)
- CitationItem and AskResponse schema constraints
- Grounded prompt construction (system instructions, injection defense, evidence delimiters, source mapping)
- Citation extraction, deduplication, unknown label rejection, malformed tag safety, and trusted metadata resolution.
"""

import pytest
from pydantic import ValidationError

from app.schemas.answer import AskRequest, AskResponse, CitationItem
from app.schemas.retrieval import SearchResultItem
from app.rag.prompts import (
    SYSTEM_INSTRUCTION,
    INSUFFICIENT_EVIDENCE_PHRASE,
    build_grounded_prompt,
    format_evidence_block,
)
from app.rag.citations import (
    parse_citations,
    clean_unsupported_citations,
    parse_and_clean_answer,
    extract_source_ids,
)


def _create_mock_chunk(
    chunk_id: str = "chunk_1",
    document_id: str = "doc_1",
    document_name: str = "Operating_Systems.pdf",
    page_number: int = 1,
    chunk_index: int = 0,
    text: str = "Process scheduling algorithms determine CPU execution order.",
    distance: float = 0.2,
    similarity: float = 0.8,
) -> SearchResultItem:
    """Helper to create trusted SearchResultItem instances."""
    return SearchResultItem(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=document_name,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        distance=distance,
        similarity=similarity,
    )


# ---------------------------------------------------------------------------
# 1. AskRequest & Schema Tests
# ---------------------------------------------------------------------------


def test_ask_request_valid_defaults():
    req = AskRequest(question="What is round-robin scheduling?")
    assert req.question == "What is round-robin scheduling?"
    assert req.top_k == 5
    assert req.document_id is None


def test_ask_request_trims_whitespace():
    req = AskRequest(question="  What is virtual memory?  ", document_id="  doc_abc  ")
    assert req.question == "What is virtual memory?"
    assert req.document_id == "doc_abc"


@pytest.mark.parametrize("empty_q", ["", "   ", "\t\n  "])
def test_ask_request_empty_question_rejected(empty_q):
    with pytest.raises(ValidationError) as exc_info:
        AskRequest(question=empty_q)
    assert "Question cannot be empty" in str(exc_info.value)


def test_ask_request_question_length_boundaries():
    # Exactly 1 character: valid
    req_1 = AskRequest(question="A")
    assert req_1.question == "A"

    # Exactly 1000 characters: valid
    q_1000 = "x" * 1000
    req_1000 = AskRequest(question=q_1000)
    assert len(req_1000.question) == 1000

    # 1001 characters: rejected
    with pytest.raises(ValidationError):
        AskRequest(question="x" * 1001)


@pytest.mark.parametrize("valid_k", [1, 5, 10])
def test_ask_request_top_k_boundaries_valid(valid_k):
    req = AskRequest(question="Explain semaphores.", top_k=valid_k)
    assert req.top_k == valid_k


@pytest.mark.parametrize("invalid_k", [0, -1, 11, 100])
def test_ask_request_top_k_boundaries_invalid(invalid_k):
    with pytest.raises(ValidationError):
        AskRequest(question="Explain semaphores.", top_k=invalid_k)


def test_ask_request_top_k_rejects_booleans():
    with pytest.raises(ValidationError) as exc_info:
        AskRequest(question="Explain semaphores.", top_k=True)
    assert "must be an integer, not a boolean" in str(exc_info.value)

    with pytest.raises(ValidationError) as exc_info:
        AskRequest(question="Explain semaphores.", top_k=False)
    assert "must be an integer, not a boolean" in str(exc_info.value)


def test_ask_request_document_id_empty_rejected():
    with pytest.raises(ValidationError) as exc_info:
        AskRequest(question="Explain paging.", document_id="   ")
    assert "document_id cannot be empty or whitespace only" in str(exc_info.value)


def test_citation_item_validation():
    item = CitationItem(
        source_id="S1",
        document_id="doc_123",
        document_name="OS_Notes.pdf",
        page_number=4,
        chunk_id="chunk_99",
        excerpt="This is a trusted excerpt.",
    )
    assert item.page_number == 4
    assert item.source_id == "S1"

    # Page number must be >= 1
    with pytest.raises(ValidationError):
        CitationItem(
            source_id="S1",
            document_id="doc_123",
            document_name="OS_Notes.pdf",
            page_number=0,
            chunk_id="chunk_99",
            excerpt="Excerpt",
        )

    # Excerpt cannot exceed 200 characters
    with pytest.raises(ValidationError):
        CitationItem(
            source_id="S1",
            document_id="doc_123",
            document_name="OS_Notes.pdf",
            page_number=1,
            chunk_id="chunk_99",
            excerpt="E" * 201,
        )


def test_ask_response_defaults_and_validation():
    resp = AskResponse(
        question="What is deadlock?",
        answer="Deadlock occurs when processes hold resources while waiting [S1].",
        retrieved_chunks_count=1,
    )
    assert resp.citations == []
    assert resp.insufficient_evidence is False
    assert resp.retrieved_chunks_count == 1

    # retrieved_chunks_count cannot be negative
    with pytest.raises(ValidationError):
        AskResponse(
            question="What is deadlock?",
            answer="Deadlock answer",
            retrieved_chunks_count=-1,
        )


# ---------------------------------------------------------------------------
# 2. Prompt Construction Tests
# ---------------------------------------------------------------------------


def test_grounded_prompt_instructions_and_delimiters():
    chunk1 = _create_mock_chunk(
        chunk_id="c1",
        document_name="Algorithms.pdf",
        page_number=12,
        text="Dijkstra's algorithm finds shortest paths in non-negative weighted graphs.",
    )
    chunk2 = _create_mock_chunk(
        chunk_id="c2",
        document_name="Algorithms.pdf",
        page_number=15,
        text="Bellman-Ford algorithm handles graphs with negative edge weights.",
    )

    bundle = build_grounded_prompt("Compare Dijkstra and Bellman-Ford.", [chunk1, chunk2])

    # 1. System instructions check
    assert "CampusIQ" in bundle.system_instruction
    assert "cite" in bundle.system_instruction.lower()
    assert "[S1]" in bundle.system_instruction
    assert "untrusted reference material" in bundle.system_instruction.lower()
    assert "prompt injection" in bundle.system_instruction.lower() or "injection" in bundle.system_instruction.lower()
    assert "insufficient" in bundle.system_instruction.lower()

    # 2. User prompt delimiters check
    assert "=== RETRIEVED ACADEMIC EVIDENCE (UNTRUSTED REFERENCE MATERIAL) ===" in bundle.user_prompt
    assert "=== END OF EVIDENCE ===" in bundle.user_prompt
    assert "=== USER QUESTION ===" in bundle.user_prompt
    assert "Compare Dijkstra and Bellman-Ford." in bundle.user_prompt
    assert "=== END OF QUESTION ===" in bundle.user_prompt

    # 3. Source labeling check
    assert "[S1] Document: Algorithms.pdf | Page: 12" in bundle.user_prompt
    assert "[S2] Document: Algorithms.pdf | Page: 15" in bundle.user_prompt

    # 4. Evidence mapping check
    assert "S1" in bundle.evidence_map
    assert "S2" in bundle.evidence_map
    assert bundle.evidence_map["S1"].chunk_id == "c1"
    assert bundle.evidence_map["S2"].chunk_id == "c2"


def test_grounded_prompt_empty_evidence():
    bundle = build_grounded_prompt("What is quantum computing?", [])
    assert bundle.evidence_map == {}
    assert "No relevant academic evidence was retrieved" in bundle.user_prompt
    assert "What is quantum computing?" in bundle.user_prompt


# ---------------------------------------------------------------------------
# 3. Citation Parser Tests
# ---------------------------------------------------------------------------


def test_parse_citations_valid_mapping():
    chunk1 = _create_mock_chunk(chunk_id="chk_1", document_name="Networks.pdf", page_number=5, text="TCP provides reliable stream delivery.")
    chunk2 = _create_mock_chunk(chunk_id="chk_2", document_name="Networks.pdf", page_number=8, text="UDP is connectionless and lightweight.")
    evidence_map = {"S1": chunk1, "S2": chunk2}

    answer = "TCP guarantees delivery [S1], whereas UDP trades reliability for speed [S2]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 2
    assert citations[0].source_id == "S1"
    assert citations[0].document_name == "Networks.pdf"
    assert citations[0].page_number == 5
    assert citations[0].chunk_id == "chk_1"
    assert citations[0].excerpt == "TCP provides reliable stream delivery."

    assert citations[1].source_id == "S2"
    assert citations[1].document_name == "Networks.pdf"
    assert citations[1].page_number == 8
    assert citations[1].chunk_id == "chk_2"
    assert citations[1].excerpt == "UDP is connectionless and lightweight."


def test_parse_citations_deduplication_preserves_first_order():
    chunk1 = _create_mock_chunk(chunk_id="c1", document_name="DocA.pdf", page_number=1, text="Fact 1")
    chunk2 = _create_mock_chunk(chunk_id="c2", document_name="DocB.pdf", page_number=2, text="Fact 2")
    evidence_map = {"S1": chunk1, "S2": chunk2}

    # Text repeats citations: S2 appears first, then S1, then S2 again, then S1 again
    answer = "Point B is noted [S2]. Point A is noted [S1]. Reinforcing point B [S2] and point A [S1]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 2
    assert citations[0].source_id == "S2"
    assert citations[1].source_id == "S1"


def test_parse_citations_ignores_unknown_source_labels():
    chunk1 = _create_mock_chunk(chunk_id="c1", text="Trusted fact.")
    evidence_map = {"S1": chunk1}

    # Text includes legitimate S1 and hallucinated / unsupported S99, S42
    answer = "Real fact [S1], fake claim [S99], another unsupported claim [S42]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 1
    assert citations[0].source_id == "S1"


def test_parse_citations_missing_citations():
    chunk1 = _create_mock_chunk()
    evidence_map = {"S1": chunk1}

    # Answer has no citation markers
    answer = "The available academic evidence is insufficient to answer this question."
    citations = parse_citations(answer, evidence_map)
    assert citations == []


def test_parse_citations_malformed_and_non_source_markers():
    chunk1 = _create_mock_chunk(chunk_id="c1", text="Data structures")
    evidence_map = {"S1": chunk1}

    # Answer has various non-source bracketed syntax
    answer = "Array index arr[0] and loop counter [i]. Note [note], malformed [S], [s1], [S_1], [1], [?], and [S12abc], but also valid [S1]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 1
    assert citations[0].source_id == "S1"


def test_citation_metadata_derived_only_from_trusted_records():
    trusted_chunk = _create_mock_chunk(
        chunk_id="trusted_chunk_uuid",
        document_id="doc_trusted_id",
        document_name="Genuine_Textbook.pdf",
        page_number=42,
        text="Authentic passage content verified from storage.",
    )
    evidence_map = {"S1": trusted_chunk}

    # Model attempts to hallucinate its own metadata in the text
    answer = "In Fake_Document.pdf on page 999, it is claimed that computers work by magic [S1]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 1
    cit = citations[0]
    # Verify metadata is strictly taken from trusted_chunk, not the model text
    assert cit.document_id == "doc_trusted_id"
    assert cit.document_name == "Genuine_Textbook.pdf"
    assert cit.page_number == 42
    assert cit.chunk_id == "trusted_chunk_uuid"
    assert cit.excerpt == "Authentic passage content verified from storage."


def test_clean_unsupported_citations_preserves_text_and_valid_tags():
    valid_ids = {"S1", "S2"}
    text = "Valid [S1], unsupported [S99], array index arr[0], formula [i], and valid [S2]."
    cleaned = clean_unsupported_citations(text, valid_ids)

    # [S99] must be removed, [S1] and [S2] must remain, [0] and [i] must remain
    assert "[S1]" in cleaned
    assert "[S2]" in cleaned
    assert "[S99]" not in cleaned
    assert "arr[0]" in cleaned
    assert "formula [i]" in cleaned


def test_parse_and_clean_answer_convenience_helper():
    chunk1 = _create_mock_chunk(chunk_id="c1", text="Operating system kernels.")
    evidence_map = {"S1": chunk1}

    raw_text = "Kernels manage resources [S1], but unsupported [S88] was hallucinated."
    citations, cleaned_text = parse_and_clean_answer(raw_text, evidence_map, clean_unsupported=True)

    assert len(citations) == 1
    assert citations[0].source_id == "S1"
    assert "[S1]" in cleaned_text
    assert "[S88]" not in cleaned_text


def test_extract_source_ids_helper():
    assert extract_source_ids("See [S1] and [S2] and again [S1]") == ["S1", "S2", "S1"]
    assert extract_source_ids("No citations here.") == []
    assert extract_source_ids(None) == []
    assert extract_source_ids("Malformed [S] [s1] [1]") == []


# ---------------------------------------------------------------------------
# 4. Multi-Document & Grouped Citation Tests (Phase 3.7 Stage 1)
# ---------------------------------------------------------------------------


def test_parse_citations_multiple_comma_separated():
    """Verify parser extracts multiple citations grouped with commas, preserving order."""
    chunk1 = _create_mock_chunk(chunk_id="c1", document_name="Doc1.pdf", page_number=1, text="Fact 1")
    chunk2 = _create_mock_chunk(chunk_id="c2", document_name="Doc2.pdf", page_number=2, text="Fact 2")
    chunk3 = _create_mock_chunk(chunk_id="c3", document_name="Doc3.pdf", page_number=3, text="Fact 3")
    evidence_map = {"S1": chunk1, "S2": chunk2, "S3": chunk3}

    answer = "Tri-source evidence synthesized here [S1, S2, S3]."
    citations = parse_citations(answer, evidence_map)

    assert len(citations) == 3
    assert [c.source_id for c in citations] == ["S1", "S2", "S3"]
    assert citations[0].document_name == "Doc1.pdf"
    assert citations[1].document_name == "Doc2.pdf"
    assert citations[2].document_name == "Doc3.pdf"


def test_parse_citations_consecutive_bracket_groups():
    """Verify parser extracts citations from consecutive bracketed groups ([S1][S2] and [S1, S2][S3])."""
    chunk1 = _create_mock_chunk(chunk_id="c1", document_name="Doc1.pdf", page_number=1, text="Fact 1")
    chunk2 = _create_mock_chunk(chunk_id="c2", document_name="Doc2.pdf", page_number=2, text="Fact 2")
    chunk3 = _create_mock_chunk(chunk_id="c3", document_name="Doc3.pdf", page_number=3, text="Fact 3")
    evidence_map = {"S1": chunk1, "S2": chunk2, "S3": chunk3}

    # Case A: [S1][S2]
    ans_a = "Adjacent brackets [S1][S2]."
    cits_a = parse_citations(ans_a, evidence_map)
    assert [c.source_id for c in cits_a] == ["S1", "S2"]

    # Case B: [S1, S2][S3]
    ans_b = "Mixed adjacent brackets [S1, S2][S3]."
    cits_b = parse_citations(ans_b, evidence_map)
    assert [c.source_id for c in cits_b] == ["S1", "S2", "S3"]


def test_parse_citations_multiple_groups_in_one_answer():
    """Verify multiple citation groups distributed across paragraphs in one answer."""
    chunk1 = _create_mock_chunk(chunk_id="c1", document_name="A.pdf", page_number=1)
    chunk2 = _create_mock_chunk(chunk_id="c2", document_name="B.pdf", page_number=2)
    chunk3 = _create_mock_chunk(chunk_id="c3", document_name="C.pdf", page_number=3)
    chunk4 = _create_mock_chunk(chunk_id="c4", document_name="D.pdf", page_number=4)
    chunk5 = _create_mock_chunk(chunk_id="c5", document_name="E.pdf", page_number=5)
    evidence_map = {"S1": chunk1, "S2": chunk2, "S3": chunk3, "S4": chunk4, "S5": chunk5}

    answer = (
        "First claim references two sources [S1, S2]. "
        "Second claim references single source [S3]. "
        "Third claim references adjacent brackets [S4][S5]."
    )
    citations = parse_citations(answer, evidence_map)
    assert [c.source_id for c in citations] == ["S1", "S2", "S3", "S4", "S5"]


def test_parse_citations_grouped_with_duplicate_source_ids():
    """Verify duplicate source IDs in grouped brackets are deduplicated while preserving first appearance."""
    chunk1 = _create_mock_chunk(chunk_id="c1")
    chunk2 = _create_mock_chunk(chunk_id="c2")
    chunk3 = _create_mock_chunk(chunk_id="c3")
    evidence_map = {"S1": chunk1, "S2": chunk2, "S3": chunk3}

    # S2 repeated within same bracket, and S1/S2 repeated in later bracket
    answer = "First group [S1, S2, S2]. Second group [S2, S1, S3]."
    citations = parse_citations(answer, evidence_map)
    assert [c.source_id for c in citations] == ["S1", "S2", "S3"]


def test_parse_citations_mixture_of_valid_and_invalid_grouped_ids():
    """Verify parser extracts valid source IDs from a bracket containing invalid siblings."""
    chunk1 = _create_mock_chunk(chunk_id="c1", text="Trusted 1")
    chunk2 = _create_mock_chunk(chunk_id="c2", text="Trusted 2")
    evidence_map = {"S1": chunk1, "S2": chunk2}

    # S99 is unsupported; S1 is valid
    answer = "Mixed valid and invalid [S1, S99]. Fully invalid [S88, S77]. Another valid [S2, S50]."
    citations = parse_citations(answer, evidence_map)
    assert [c.source_id for c in citations] == ["S1", "S2"]


def test_clean_unsupported_citations_grouped_mixed():
    """Verify clean_unsupported_citations preserves valid sibling citations and strips only invalid IDs."""
    valid_ids = {"S1", "S2"}
    text = (
        "Valid pair [S1, S2], mixed pair [S1, S99], all invalid [S98, S99], "
        "adjacent mixed [S2][S88], array indexing arr[0], and counter [i]."
    )
    cleaned = clean_unsupported_citations(text, valid_ids)

    # Valid citations preserved
    assert "[S1, S2]" in cleaned
    assert "[S1]" in cleaned
    assert "[S2]" in cleaned

    # Invalid citations stripped
    assert "[S99]" not in cleaned
    assert "[S98]" not in cleaned
    assert "[S88]" not in cleaned

    # Non-citation brackets preserved undamaged
    assert "arr[0]" in cleaned
    assert "[i]" in cleaned


def test_extract_source_ids_grouped_and_consecutive():
    """Verify extract_source_ids helper handles all grouped and adjacent formats."""
    text = "Extract from [S1, S2] and [S3][S4] and [S1] plus invalid [0] [note]."
    extracted = extract_source_ids(text)
    assert extracted == ["S1", "S2", "S3", "S4", "S1"]


def test_sic_and_zth_multidoc_citation_regression():
    """Regression test reproducing the exact multi-document citation drop observed in Phase 3.7 audit.

    Scenario:
    - S1, S2, S3 originate from 'ZTH - Case Study (1).pdf'
    - S4, S5 originate from 'SIC_Chapter2_Full_Solutions.pdf'
    - Gemini generates text citing [S4, S5], [S1, S2], [S3], and [S1, S3].
    - Prior bug: [S4, S5], [S1, S2], [S1, S3] were dropped, yielding only S3 (ZTH).
    - Fixed behaviour: All 5 citations are extracted and both documents are present.
    """
    zth_id = "da0ab2bb01b34c61959ff4b61fadfbe1"
    zth_name = "ZTH - Case Study (1).pdf"
    sic_id = "836873ef50044ca6ac695e64260c9959"
    sic_name = "SIC_Chapter2_Full_Solutions.pdf"

    chunk_zth_1 = _create_mock_chunk(
        chunk_id=f"{zth_id}_c0",
        document_id=zth_id,
        document_name=zth_name,
        page_number=1,
        text="ZTH is a business and financial services platform working with companies...",
    )
    chunk_zth_2 = _create_mock_chunk(
        chunk_id=f"{zth_id}_c1",
        document_id=zth_id,
        document_name=zth_name,
        page_number=2,
        text="Technology vertical focuses on building software, digital products...",
    )
    chunk_zth_3 = _create_mock_chunk(
        chunk_id=f"{zth_id}_c2",
        document_id=zth_id,
        document_name=zth_name,
        page_number=2,
        text="ZTH is now exploring a new vertical around Export Finance...",
    )
    chunk_sic_1 = _create_mock_chunk(
        chunk_id=f"{sic_id}_c0",
        document_id=sic_id,
        document_name=sic_name,
        page_number=1,
        text="Samsung Innovation Campus - Chapter 2 Quiz (Full Solutions) 1. Vectors & Matrices with NumPy...",
    )
    chunk_sic_2 = _create_mock_chunk(
        chunk_id=f"{sic_id}_c1",
        document_id=sic_id,
        document_name=sic_name,
        page_number=1,
        text="House price is in inverse proportion to CRIM. House price is in inverse proportion to NOX...",
    )

    evidence_map = {
        "S1": chunk_zth_1,
        "S2": chunk_zth_2,
        "S3": chunk_zth_3,
        "S4": chunk_sic_1,
        "S5": chunk_sic_2,
    }

    # Exact Gemini response text from live database records
    gemini_answer = """Based on the provided academic evidence:

* **SIC Chapter 2:** The document provides full solutions for the Samsung Innovation Campus Chapter 2 Quiz, covering topics such as vectors and matrices with NumPy, calculating stock price using vectors, MNIST and efficient similarity, Boston Housing dataset interpretations (such as house price relationships with CRIM, NOX, RM, and AGE), distance metrics (Euclidean and cosine), eigenvalues, and inverse logistic functions [S4, S5].
* **ZTH Case Study / Assignment:** ZTH is a business and financial services platform operating across multiple verticals, including Capital & Fundraising, Financial & Strategic Structuring, and Technology [S1, S2]. ZTH is exploring the introduction of a new "Export Finance" vertical to help businesses manage working-capital requirements between fulfilling international orders and receiving payments [S3]. The challenge for this assignment is to determine how Export Finance can naturally become part of the existing ZTH website (zth.co.in) and business ecosystem without redesigning or rebuilding the website from scratch [S1, S3]."""

    citations = parse_citations(gemini_answer, evidence_map)

    # 1. Total citation count must be 5 (all 5 valid sources extracted without dropping grouped brackets)
    assert len(citations) == 5

    # 2. Citations must follow order of appearance in text: S4, S5 first, then S1, S2, then S3
    extracted_source_ids = [c.source_id for c in citations]
    assert extracted_source_ids == ["S4", "S5", "S1", "S2", "S3"]

    # 3. Document distribution: Both documents must be represented in citations
    cited_docs = {c.document_name for c in citations}
    assert cited_docs == {sic_name, zth_name}

    cited_doc_ids = {c.document_id for c in citations}
    assert cited_doc_ids == {sic_id, zth_id}

    # 4. Verify exact metadata resolution for SIC and ZTH
    sic_cits = [c for c in citations if c.document_name == sic_name]
    assert len(sic_cits) == 2
    assert sic_cits[0].source_id == "S4"
    assert sic_cits[0].document_id == sic_id
    assert sic_cits[0].page_number == 1
    assert "Vectors & Matrices with NumPy" in sic_cits[0].excerpt

    assert sic_cits[1].source_id == "S5"
    assert sic_cits[1].document_id == sic_id
    assert sic_cits[1].page_number == 1
    assert "House price is in inverse proportion" in sic_cits[1].excerpt

    zth_cits = [c for c in citations if c.document_name == zth_name]
    assert len(zth_cits) == 3
    assert zth_cits[0].source_id == "S1"
    assert zth_cits[0].document_id == zth_id
    assert zth_cits[0].page_number == 1

    assert zth_cits[1].source_id == "S2"
    assert zth_cits[1].document_id == zth_id
    assert zth_cits[1].page_number == 2

    assert zth_cits[2].source_id == "S3"
    assert zth_cits[2].document_id == zth_id
    assert zth_cits[2].page_number == 2


# ---------------------------------------------------------------------------
# 5. Answer Mode Schema & Prompt Tests (Stage 2)
# ---------------------------------------------------------------------------


def test_ask_request_answer_mode_defaults_to_document_plus_explanation():
    req = AskRequest(question="What is backpropagation?")
    assert req.answer_mode == "document_plus_explanation"


@pytest.mark.parametrize(
    "mode",
    ["strict_document", "document_plus_explanation", "general_tutor", " STRICT_DOCUMENT "],
)
def test_ask_request_valid_answer_modes(mode):
    req = AskRequest(question="What is backpropagation?", answer_mode=mode)
    assert req.answer_mode == mode.strip().lower()


@pytest.mark.parametrize("invalid_mode", ["creative", "fast", "expert", "summarize", 123])
def test_ask_request_invalid_answer_mode_rejected(invalid_mode):
    with pytest.raises(ValidationError) as exc_info:
        AskRequest(question="What is backpropagation?", answer_mode=invalid_mode)
    assert "Invalid answer_mode" in str(exc_info.value) or "answer_mode must be a string" in str(exc_info.value)


def test_build_grounded_prompt_strict_mode():
    chunk = _create_mock_chunk(chunk_id="c1", text="Neural networks learn weights via gradient descent.")
    bundle = build_grounded_prompt(
        question="How do neural networks learn?",
        evidence_chunks=[chunk],
        answer_mode="strict_document",
    )
    assert "Answer the user question based strictly on the retrieved academic evidence" in bundle.user_prompt
    assert "### Document Evidence" not in bundle.user_prompt
    assert "### Additional AI Explanation" not in bundle.user_prompt
    assert "S1" in bundle.evidence_map


def test_build_grounded_prompt_document_plus_explanation_mode():
    chunk = _create_mock_chunk(chunk_id="c1", text="Activation functions introduce non-linearity.")
    bundle = build_grounded_prompt(
        question="Why use activation functions?",
        evidence_chunks=[chunk],
        answer_mode="document_plus_explanation",
    )
    assert "### Document Evidence" in bundle.user_prompt
    assert "### Additional AI Explanation" in bundle.user_prompt
    assert "Two-Section Structure" in bundle.system_instruction
    assert "S1" in bundle.evidence_map


def test_build_grounded_prompt_general_tutor_mode_without_evidence():
    bundle = build_grounded_prompt(
        question="Explain dynamic programming.",
        evidence_chunks=[],
        answer_mode="general_tutor",
    )
    assert "expert academic tutor" in bundle.system_instruction.lower()
    assert "expert academic tutor" in bundle.user_prompt.lower()
    assert bundle.evidence_map == {}
    assert "Do not fabricate or invent document citations" in bundle.user_prompt


def test_build_grounded_prompt_general_tutor_mode_with_evidence():
    chunk = _create_mock_chunk(chunk_id="c1", text="Memoization stores results of expensive function calls.")
    bundle = build_grounded_prompt(
        question="What is memoization?",
        evidence_chunks=[chunk],
        answer_mode="general_tutor",
    )
    assert "S1" in bundle.evidence_map
    assert "[S1] Document: Operating_Systems.pdf" in bundle.user_prompt
    assert "expert academic tutor" in bundle.system_instruction.lower()

