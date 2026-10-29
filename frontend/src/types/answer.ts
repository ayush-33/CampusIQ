/**
 * CampusIQ Grounded AI Answer Types
 * Aligned with backend Pydantic models in app/schemas/answer.py
 */

export interface AskRequest {
  question: string;
  top_k?: number;
  document_id?: string | null;
}

export interface CitationItem {
  source_id: string;
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
  excerpt: string;
}


export interface AskResponse {
  question: string;
  answer: string;
  citations: CitationItem[];
  retrieved_chunks_count: number;
  insufficient_evidence: boolean;
}
