"""Citation parsing, validation, and provenance resolution for grounded answers.

Extracts source citations ([S1], [S2], [S1, S2], [S1][S2], etc.) from generated model text,
validates them against trusted retrieved evidence records, resolves citation
metadata strictly from caller-provided evidence (never model-generated strings),
and safely handles unsupported or malformed markers.

Policy for Grouped and Unsupported Markers:
1. Source markers in generated text that do not correspond to any trusted item in the
   caller-supplied `evidence_map` (e.g. `[S99]` or `S99` in `[S1, S99]`) are rejected
   and NEVER produce CitationItem records.
2. Grouped citations (e.g. `[S1, S2]`, `[S1, S2, S3]`, `[S1][S2]`, `[S1, S2][S3]`) are
   fully supported: every valid source ID is extracted in order of appearance without duplicates.
3. When `clean_unsupported_citations` is invoked on grouped citations:
   - Valid sibling citations are preserved (e.g. `[S1, S99]` becomes `[S1]`).
   - If all IDs in a bracketed group are unsupported (e.g. `[S98, S99]`), the entire bracket is removed.
4. Malformed or non-source bracketed syntax (e.g. `[S]`, `[s1]`, `[0]`, `[note]`, `[?]`, `[S12abc]`)
   are ignored by the parser and do not cause errors or invalid citations.
5. Ordinary text, mathematical notations (e.g. `arr[0]`, `formula [i]`), code brackets, or general
   text are left undamaged.
"""

import re
from typing import Container, Dict, List, Mapping, Optional, Set, Tuple
from app.schemas.answer import CitationItem
from app.schemas.retrieval import SearchResultItem


# Pattern matching bracketed citation groups containing one or more source IDs (e.g. [S1], [S1, S2], [S1, S2, S3])
CITATION_GROUP_PATTERN = re.compile(r"\[\s*(S\d+(?:(?:\s*,\s*|\s+)S\d+)*)\s*\]")

# Pattern extracting individual source IDs (e.g. 'S1', 'S2')
SOURCE_ID_PATTERN = re.compile(r"S\d+")

# Backwards compatibility alias
CITATION_PATTERN = CITATION_GROUP_PATTERN


def extract_source_ids(text: Optional[str]) -> List[str]:
    """Extract all source IDs (e.g. ['S1', 'S2']) from text in order of appearance.

    Supports single ([S1]) and grouped ([S1, S2], [S1][S2]) citation formats.
    Returns an empty list if text is empty or contains no valid [S<digits>] markers.
    """
    if not text or not isinstance(text, str):
        return []

    source_ids: List[str] = []
    for match in CITATION_GROUP_PATTERN.finditer(text):
        group_content = match.group(1)
        source_ids.extend(SOURCE_ID_PATTERN.findall(group_content))
    return source_ids


def parse_citations(
    answer_text: Optional[str],
    evidence_map: Mapping[str, SearchResultItem],
) -> List[CitationItem]:
    """Extract and validate citations from answer text against trusted evidence.

    Supports single citations ([S1]) and grouped citations ([S1, S2], [S1, S2, S3],
    [S1][S2], [S1, S2][S3]).

    Args:
        answer_text: The generated answer text potentially containing source markers.
        evidence_map: Dictionary mapping source label ('S1', 'S2') to trusted SearchResultItem.

    Returns:
        Deduplicated list of CitationItem objects ordered by first appearance in answer_text.
        Only labels validated against evidence_map are included.
    """
    if not answer_text or not isinstance(answer_text, str) or not evidence_map:
        return []

    seen_labels: Set[str] = set()
    citations: List[CitationItem] = []

    for match in CITATION_GROUP_PATTERN.finditer(answer_text):
        group_content = match.group(1)
        found_labels = SOURCE_ID_PATTERN.findall(group_content)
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
    When a bracketed group contains multiple source IDs (e.g. [S1, S99]),
    valid IDs are preserved and invalid ones are removed (e.g. [S1]).
    If all IDs in a bracketed group are unsupported, the entire bracket is removed.

    Args:
        answer_text: Generated answer text.
        valid_source_ids: Container of valid source identifiers (e.g. {'S1', 'S2'}).

    Returns:
        Cleaned text with unsupported [S<digits>] tags safely removed.
    """
    if not answer_text or not isinstance(answer_text, str):
        return ""

    def _replace_group(match: re.Match) -> str:
        group_content = match.group(1)
        found_ids = SOURCE_ID_PATTERN.findall(group_content)
        valid_in_group: List[str] = []
        seen: Set[str] = set()
        for sid in found_ids:
            if sid in valid_source_ids and sid not in seen:
                valid_in_group.append(sid)
                seen.add(sid)

        if not valid_in_group:
            return ""  # Entire group is unsupported, strip it completely

        # Reconstruct clean bracketed citation with valid siblings preserved
        return f"[{', '.join(valid_in_group)}]"

    cleaned = CITATION_GROUP_PATTERN.sub(_replace_group, answer_text)
    # Collapse any double spaces introduced by removing markers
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
