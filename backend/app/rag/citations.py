"""Citation parsing, validation, and provenance resolution for grounded answers.

Extracts source citations ([S1], [S2], etc.) from generated model text,
validates them against trusted retrieved evidence records, resolves citation
metadata strictly from caller-provided evidence (never model-generated strings),
and safely handles unsupported or malformed markers.

Policy for Unsupported Markers:
1. Source markers in generated text that do not correspond to any trusted item in the
   caller-supplied `evidence_map` (e.g. `[S99]` when only `S1` and `S2` were provided)
   are rejected and NEVER produce CitationItem records.
2. Malformed or non-source bracketed syntax (e.g. `[S]`, `[s1]`, `[0]`, `[note]`, `[?]`)
   are ignored by the parser and do not cause errors or invalid citations.
3. Ordinary text and valid source markers are preserved. When `clean_unsupported_citations`
   is invoked, only unsupported `[S<num>]` markers are stripped, ensuring mathematical
   notations (e.g. `[0]`, `[i]`), code brackets, or general text are left undamaged.
"""

import re
from typing import Container, Dict, List, Mapping, Optional, Set, Tuple
from app.schemas.answer import CitationItem
from app.schemas.retrieval import SearchResultItem


CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def extract_source_ids(text: Optional[str]) -> List[str]:
    """Extract all source IDs (e.g. ['S1', 'S2']) from text in order of appearance.

    Returns an empty list if text is empty or contains no valid [S<digits>] markers.
    """
    if not text or not isinstance(text, str):
        return []
    return CITATION_PATTERN.findall(text)


def parse_citations(
    answer_text: Optional[str],
    evidence_map: Mapping[str, SearchResultItem],
) -> List[CitationItem]:
    """Extract and validate citations from answer text against trusted evidence.

    Args:
        answer_text: The generated answer text potentially containing source markers [S1], [S2].
        evidence_map: Dictionary mapping source label ('S1', 'S2') to trusted SearchResultItem.

    Returns:
        Deduplicated list of CitationItem objects ordered by first appearance in answer_text.
        Only labels validated against evidence_map are included.
    """
    if not answer_text or not isinstance(answer_text, str) or not evidence_map:
        return []

    found_labels = CITATION_PATTERN.findall(answer_text)
    seen_labels: Set[str] = set()
    citations: List[CitationItem] = []

    for label in found_labels:
        if label in seen_labels:
            continue

        if label in evidence_map:
            seen_labels.add(label)
            chunk = evidence_map[label]

            # Generate normalized excerpt strictly from trusted chunk text (max 200 chars)
            normalized_chunk_text = " ".join(chunk.text.split()) if chunk.text else ""
            excerpt = normalized_chunk_text[:200]

            citations.append(
                CitationItem(
                    source_id=label,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    excerpt=excerpt,
                )
            )

    return citations


def clean_unsupported_citations(
    answer_text: Optional[str],
    valid_source_ids: Container[str],
) -> str:
    """Safely strip unsupported [S<digits>] markers from answer text.

    Preserves valid source markers (in valid_source_ids) and all non-source
    bracketed expressions (e.g. [0], [1], [i], [ref], [note]).

    Args:
        answer_text: Generated answer text.
        valid_source_ids: Container of valid source identifiers (e.g. {'S1', 'S2'}).

    Returns:
        Cleaned text with unsupported [S<digits>] tags safely removed.
    """
    if not answer_text or not isinstance(answer_text, str):
        return ""

    def _replace_marker(match: re.Match) -> str:
        source_id = match.group(1)
        if source_id in valid_source_ids:
            return match.group(0)  # Keep valid source marker [S1]
        return ""  # Remove unsupported marker like [S99]

    cleaned = CITATION_PATTERN.sub(_replace_marker, answer_text)
    # Collapse any double spaces introduced by removing markers, without touching newlines
    cleaned = re.sub(r"[ ]{2,}", " ", cleaned)
    return cleaned.strip()


def parse_and_clean_answer(
    answer_text: Optional[str],
    evidence_map: Mapping[str, SearchResultItem],
    clean_unsupported: bool = False,
) -> Tuple[List[CitationItem], str]:
    """Convenience helper to extract valid citations and optionally clean answer text.

    Args:
        answer_text: Model-generated text.
        evidence_map: Mapping from source ID ('S1') to trusted SearchResultItem.
        clean_unsupported: If True, strips unsupported [S<digits>] tags from answer text.

    Returns:
        Tuple of (validated_citations, final_answer_text).
    """
    if not answer_text or not isinstance(answer_text, str):
        return [], ""

    citations = parse_citations(answer_text, evidence_map)
    final_text = (
        clean_unsupported_citations(answer_text, set(evidence_map.keys()))
        if clean_unsupported
        else answer_text
    )
    return citations, final_text
