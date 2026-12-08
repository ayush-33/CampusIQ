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
from app.schemas.conversation import ConversationTurn
from app.schemas.retrieval import SearchResultItem
from app.rag.prompts import (
    SYSTEM_INSTRUCTION,
    INSUFFICIENT_EVIDENCE_PHRASE,
    REWRITE_QUERY_SYSTEM_INSTRUCTION,
    CONVERSATIONAL_GROUNDING_INSTRUCTION,
    CONVERSATIONAL_TUTOR_NO_EVIDENCE_INSTRUCTION,
    build_grounded_prompt,
    build_query_rewriter_prompt,
    format_conversation_history_block,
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


# ---------------------------------------------------------------------------
# Phase 4.2: Query Rewriter Prompt Tests
# ---------------------------------------------------------------------------


def test_rewrite_query_system_instruction_directives():
    """Verify REWRITE_QUERY_SYSTEM_INSTRUCTION contains all required operational rules."""
    si = REWRITE_QUERY_SYSTEM_INSTRUCTION
    assert isinstance(si, str)
    assert len(si) > 100

    lower_si = si.lower()
    # 1. Resolves pronouns/references
    assert "it" in lower_si and "that" in lower_si
    assert "its advantages" in lower_si or "pronouns" in lower_si
    # 2. Preserves user original intent
    assert "intent" in lower_si
    # 3. Preserves self-contained questions
    assert "self-contained" in lower_si
    # 4. Search suitability
    assert "retrieval query" in lower_si or "search query" in lower_si
    # 5. Never answers
    assert "not attempt to answer" in lower_si or "never answer" in lower_si
    # 6. Never introduces unsupported facts
    assert "never introduce facts" in lower_si or "not supported" in lower_si
    # 7. Strict format: only rewritten query without quotes/markdown
    assert "only" in lower_si and ("quotes" in lower_si or "markdown" in lower_si)


def test_build_query_rewriter_prompt_roles_and_chronology():
    """Verify user/assistant role labeling and strict chronological ordering."""
    history = [
        ConversationTurn(role="user", content="What is CPU scheduling?"),
        ConversationTurn(role="assistant", content="CPU scheduling allocates execution time."),
        ConversationTurn(role="user", content="What is preemptive scheduling?"),
        ConversationTurn(role="assistant", content="Preemptive scheduling interrupts running tasks."),
    ]
    prompt = build_query_rewriter_prompt("Can you give me an example of that?", history)

    # Role labeling
    assert "User: What is CPU scheduling?" in prompt
    assert "Assistant: CPU scheduling allocates execution time." in prompt
    assert "User: What is preemptive scheduling?" in prompt
    assert "Assistant: Preemptive scheduling interrupts running tasks." in prompt

    # Chronological ordering checks
    idx_u1 = prompt.find("User: What is CPU scheduling?")
    idx_a1 = prompt.find("Assistant: CPU scheduling allocates execution time.")
    idx_u2 = prompt.find("User: What is preemptive scheduling?")
    idx_a2 = prompt.find("Assistant: Preemptive scheduling interrupts running tasks.")
    idx_q = prompt.find("Can you give me an example of that?")

    assert idx_u1 < idx_a1 < idx_u2 < idx_a2 < idx_q


def test_build_query_rewriter_prompt_empty_history():
    """Verify empty history list or None safely produces empty-history indicator."""
    prompt_none = build_query_rewriter_prompt("What is Dijkstra's algorithm?", None)
    assert "[No prior conversation history]" in prompt_none
    assert "What is Dijkstra's algorithm?" in prompt_none

    prompt_empty = build_query_rewriter_prompt("What is Dijkstra's algorithm?", [])
    assert "[No prior conversation history]" in prompt_empty
    assert "What is Dijkstra's algorithm?" in prompt_empty


def test_build_query_rewriter_prompt_question_inclusion_and_formatting():
    """Verify current question is cleanly delimited and trimmed."""
    prompt = build_query_rewriter_prompt(
        "   Explain its time complexity.   ",
        [ConversationTurn(role="user", content="What is quicksort?")],
    )
    assert "=== CURRENT QUESTION ===" in prompt
    assert "Explain its time complexity." in prompt
    assert "   Explain its time complexity.   " not in prompt
    assert "=== END OF QUESTION ===" in prompt
    assert "=== CONVERSATION HISTORY ===" in prompt
    assert "=== END OF HISTORY ===" in prompt


def test_format_conversation_history_block_truncates_long_messages():
    """Verify that very long turns are truncated to safe bounds with ellipsis."""
    long_content = "Word " * 200  # 1000 characters
    history = [
        ConversationTurn(role="user", content="Brief query"),
        ConversationTurn(role="assistant", content=long_content),
    ]
    formatted = format_conversation_history_block(history, max_message_chars=150)
    lines = formatted.split("\n")
    assert len(lines) == 2
    assert lines[0] == "User: Brief query"
    assert lines[1].startswith("Assistant: Word ")
    assert lines[1].endswith("...")
    # Truncated length (including 'Assistant: ') should be within safe range
    assert len(lines[1]) <= 150 + len("Assistant: ") + 3


# ---------------------------------------------------------------------------
# Phase 4.3: Conversational Grounded Prompt Builder Tests
# ---------------------------------------------------------------------------


def test_build_grounded_prompt_empty_history_preserves_unchanged_prompt():
    """Verify empty/None history produces exact byte-for-byte unchanged prompt across all modes."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Memory paging divides RAM into fixed frames.")

    for mode in ["strict_document", "document_plus_explanation", "general_tutor"]:
        base_bundle = build_grounded_prompt("What is paging?", [chunk], answer_mode=mode)
        none_bundle = build_grounded_prompt(
            "What is paging?", [chunk], answer_mode=mode, conversation_history=None
        )
        empty_bundle = build_grounded_prompt(
            "What is paging?", [chunk], answer_mode=mode, conversation_history=[]
        )
        tuple_empty_bundle = build_grounded_prompt(
            "What is paging?", [chunk], answer_mode=mode, conversation_history=()
        )

        # Byte-for-byte identical prompts
        assert none_bundle.user_prompt == base_bundle.user_prompt
        assert empty_bundle.user_prompt == base_bundle.user_prompt
        assert tuple_empty_bundle.user_prompt == base_bundle.user_prompt
        assert none_bundle.system_instruction == base_bundle.system_instruction
        assert empty_bundle.system_instruction == base_bundle.system_instruction

        # Dialogue section and conversational instructions absent
        assert "=== CONVERSATION DIALOGUE CONTEXT ===" not in base_bundle.user_prompt
        assert "Conversational Grounding Rules:" not in base_bundle.user_prompt

    # Also test general_tutor without evidence
    base_tutor = build_grounded_prompt("What is paging?", [], answer_mode="general_tutor")
    none_tutor = build_grounded_prompt("What is paging?", [], answer_mode="general_tutor", conversation_history=None)
    empty_tutor = build_grounded_prompt("What is paging?", [], answer_mode="general_tutor", conversation_history=[])
    assert none_tutor.user_prompt == base_tutor.user_prompt
    assert empty_tutor.user_prompt == base_tutor.user_prompt
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" not in base_tutor.user_prompt


def test_build_grounded_prompt_history_chronological_order():
    """Verify that conversation history appears in strict chronological order."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Virtual memory provides memory isolation.")
    history = [
        ConversationTurn(role="user", content="Turn 1: What is virtual memory?"),
        ConversationTurn(role="assistant", content="Turn 2: Virtual memory abstracts physical RAM."),
        ConversationTurn(role="user", content="Turn 3: What is thrashing?"),
        ConversationTurn(role="assistant", content="Turn 4: Thrashing is excessive paging activity."),
    ]
    bundle = build_grounded_prompt(
        "Turn 5: How does the OS resolve it?",
        [chunk],
        conversation_history=history,
    )

    prompt = bundle.user_prompt
    # All turns present
    assert "User: Turn 1: What is virtual memory?" in prompt
    assert "Assistant: Turn 2: Virtual memory abstracts physical RAM." in prompt
    assert "User: Turn 3: What is thrashing?" in prompt
    assert "Assistant: Turn 4: Thrashing is excessive paging activity." in prompt
    assert "Turn 5: How does the OS resolve it?" in prompt

    # Strictly ordered
    idx1 = prompt.find("Turn 1")
    idx2 = prompt.find("Turn 2")
    idx3 = prompt.find("Turn 3")
    idx4 = prompt.find("Turn 4")
    idx5 = prompt.find("Turn 5")
    assert idx1 < idx2 < idx3 < idx4 < idx5


def test_build_grounded_prompt_truncates_long_assistant_messages():
    """Verify long assistant messages are truncated to 350 characters with ellipsis."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Process scheduling.")
    long_assistant_text = "Explanation " * 40  # 480 characters
    history = [
        ConversationTurn(role="user", content="Explain scheduling queues."),
        ConversationTurn(role="assistant", content=long_assistant_text),
    ]

    bundle = build_grounded_prompt(
        "Which queue comes first?",
        [chunk],
        conversation_history=history,
    )

    prompt = bundle.user_prompt
    expected_truncated = long_assistant_text.strip()[:350].rstrip() + "..."
    assert f"Assistant: {expected_truncated}" in prompt
    assert long_assistant_text not in prompt  # Full text is not present
    # User message was not truncated
    assert "User: Explain scheduling queues." in prompt


def test_build_grounded_prompt_limits_history_to_latest_6_messages():
    """Verify history is strictly capped at the most recent 6 messages."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Deadlock prevention algorithms.")
    history = [
        ConversationTurn(role="user", content="Turn 1: History message 1"),
        ConversationTurn(role="assistant", content="Turn 2: History message 2"),
        ConversationTurn(role="user", content="Turn 3: History message 3"),
        ConversationTurn(role="assistant", content="Turn 4: History message 4"),
        ConversationTurn(role="user", content="Turn 5: History message 5"),
        ConversationTurn(role="assistant", content="Turn 6: History message 6"),
        ConversationTurn(role="user", content="Turn 7: History message 7"),
        ConversationTurn(role="assistant", content="Turn 8: History message 8"),
    ]

    bundle = build_grounded_prompt(
        "Current question: Can deadlock occur?",
        [chunk],
        conversation_history=history,
    )

    prompt = bundle.user_prompt
    # Turns 1 and 2 must be excluded (since history has 8 turns and limit is 6)
    assert "Turn 1: History message 1" not in prompt
    assert "Turn 2: History message 2" not in prompt

    # Turns 3 through 8 must be present
    assert "Turn 3: History message 3" in prompt
    assert "Turn 4: History message 4" in prompt
    assert "Turn 5: History message 5" in prompt
    assert "Turn 6: History message 6" in prompt
    assert "Turn 7: History message 7" in prompt
    assert "Turn 8: History message 8" in prompt

    # Chronological ordering preserved for included turns
    idx3 = prompt.find("Turn 3")
    idx4 = prompt.find("Turn 4")
    idx5 = prompt.find("Turn 5")
    idx6 = prompt.find("Turn 6")
    idx7 = prompt.find("Turn 7")
    idx8 = prompt.find("Turn 8")
    idx_q = prompt.find("Current question: Can deadlock occur?")
    assert idx3 < idx4 < idx5 < idx6 < idx7 < idx8 < idx_q


def test_build_grounded_prompt_current_question_separate_from_history():
    """Verify current question is in its own separate section and excluded from history block."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Semaphores.")
    history = [
        ConversationTurn(role="user", content="What is a mutex?"),
        ConversationTurn(role="assistant", content="A mutex provides mutual exclusion."),
    ]
    target_question = "What is a counting semaphore?"

    bundle = build_grounded_prompt(
        target_question,
        [chunk],
        conversation_history=history,
    )

    prompt = bundle.user_prompt
    # Extract dialogue context block
    start_diag = prompt.find("=== CONVERSATION DIALOGUE CONTEXT ===")
    end_diag = prompt.find("=== END OF CONVERSATION DIALOGUE CONTEXT ===")
    assert start_diag != -1 and end_diag != -1
    dialogue_block = prompt[start_diag:end_diag]

    # Current question must NOT be inside dialogue context
    assert target_question not in dialogue_block

    # Current question must be strictly within USER QUESTION section
    start_q = prompt.find("=== USER QUESTION ===")
    end_q = prompt.find("=== END OF QUESTION ===")
    assert start_q != -1 and end_q != -1
    assert end_diag < start_q  # Dialogue context appears before user question

    question_block = prompt[start_q:end_q]
    assert target_question in question_block


def test_build_grounded_prompt_grounding_and_citation_instructions_present():
    """Verify all required operational and citation rules are explicitly present."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Course syllabus.")
    history = [ConversationTurn(role="user", content="Hello")]

    bundle = build_grounded_prompt("Explain topic", [chunk], conversation_history=history)
    prompt = bundle.user_prompt

    # Verify all 5 core directives from Phase 4.3 specification
    assert "Conversation history is only for understanding references and conversational context." in prompt
    assert "Previous assistant responses are not authoritative academic evidence." in prompt
    assert "Only retrieved document evidence can support document-grounded factual claims and citations." in prompt
    assert "Never generate citations from conversation history." in prompt
    assert "If retrieved evidence is insufficient, follow the existing insufficient-evidence behavior for the selected answer mode." in prompt


def test_build_grounded_prompt_all_three_answer_modes_with_history():
    """Verify all 3 answer modes correctly incorporate dialogue context and maintain mode invariants."""
    chunk = _create_mock_chunk(chunk_id="c1", text="Evidence chunk text.")
    history = [
        ConversationTurn(role="user", content="Prior user turn"),
        ConversationTurn(role="assistant", content="Prior assistant response"),
    ]

    # 1. strict_document
    strict_bundle = build_grounded_prompt(
        "Strict question", [chunk], answer_mode="strict_document", conversation_history=history
    )
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in strict_bundle.user_prompt
    assert "Prior user turn" in strict_bundle.user_prompt
    assert "=== RETRIEVED ACADEMIC EVIDENCE" in strict_bundle.user_prompt
    assert "=== USER QUESTION ===" in strict_bundle.user_prompt
    assert "Strict question" in strict_bundle.user_prompt
    assert "Answer the user question based strictly on the retrieved academic evidence above." in strict_bundle.user_prompt
    assert "Never generate citations from conversation history." in strict_bundle.user_prompt

    # 2. document_plus_explanation
    doc_exp_bundle = build_grounded_prompt(
        "DocExp question", [chunk], answer_mode="document_plus_explanation", conversation_history=history
    )
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in doc_exp_bundle.user_prompt
    assert "### Document Evidence" in doc_exp_bundle.user_prompt
    assert "### Additional AI Explanation" in doc_exp_bundle.user_prompt
    assert "DocExp question" in doc_exp_bundle.user_prompt
    assert "Never generate citations from conversation history." in doc_exp_bundle.user_prompt

    # 3. general_tutor (with evidence)
    tutor_ev_bundle = build_grounded_prompt(
        "Tutor question", [chunk], answer_mode="general_tutor", conversation_history=history
    )
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in tutor_ev_bundle.user_prompt
    assert "=== RETRIEVED ACADEMIC EVIDENCE" in tutor_ev_bundle.user_prompt
    assert "expert academic tutor" in tutor_ev_bundle.user_prompt
    assert "Never generate citations from conversation history." in tutor_ev_bundle.user_prompt

    # 4. general_tutor (without evidence)
    tutor_no_ev_bundle = build_grounded_prompt(
        "Tutor no evidence", [], answer_mode="general_tutor", conversation_history=history
    )
    assert "=== CONVERSATION DIALOGUE CONTEXT ===" in tutor_no_ev_bundle.user_prompt
    assert "=== RETRIEVED ACADEMIC EVIDENCE" not in tutor_no_ev_bundle.user_prompt
    assert "expert academic tutor" in tutor_no_ev_bundle.user_prompt
    assert "Never generate citations from conversation history." in tutor_no_ev_bundle.user_prompt


def test_format_conversation_history_block_with_max_assistant_chars():
    """Verify format_conversation_history_block truncates assistant turns specifically."""
    history = [
        ConversationTurn(role="user", content="A normal user query that has some length."),
        ConversationTurn(role="assistant", content="Z" * 500),
    ]

    formatted = format_conversation_history_block(history, max_assistant_chars=350)
    lines = formatted.split("\n")
    assert len(lines) == 2
    assert lines[0] == "User: A normal user query that has some length."
    assert lines[1] == "Assistant: " + ("Z" * 350) + "..."
    assert len(lines[1]) == len("Assistant: ") + 350 + 3



