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
