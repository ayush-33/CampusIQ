/**
 * VidyaAI Semantic Retrieval Types
 * Aligned with backend Pydantic models in app/schemas/retrieval.py
 */

export interface SearchRequest {
  query: string;
  top_k?: number;
  document_id?: string | null;
  document_ids?: string[] | null;
}

export interface SearchResultItem {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number;
  chunk_index: number;
  text: string;
  distance: number;
  similarity: number;
}

export interface SearchResponse {
  query: string;
  results_count: number;
  results: SearchResultItem[];
}
