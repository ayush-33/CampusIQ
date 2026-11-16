/**
 * VidyaAI Document Types
 * Aligned with backend Pydantic models in app/schemas/document.py
 */

export interface DocumentMetadata {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  uploaded_at: string;
  sha256_hash?: string;
  indexing_status?: string;
}

export interface DocumentListResponse {
  documents: DocumentMetadata[];
  total: number;
}

export interface DocumentUploadResponse {
  message: string;
  document: DocumentMetadata;
}

export interface DocumentDeleteResponse {
  message: string;
  document_id: string;
}

export interface ProcessingSummary {
  message: string;
  document_id: string;
  document_name: string;
  total_pages: number;
  total_chunks: number;
  total_characters: number;
}

export interface IndexingSummary {
  message: string;
  document_id: string;
  document_name: string;
  chunks_indexed: number;
  embedding_model: string;
  embedding_dimension: number;
  collection_name: string;
}

/**
 * Session-only state for tracking processing and indexing status in the UI.
 * This state is NOT persisted by the backend document-list endpoint and is
 * reset if the page is reloaded.
 */
export interface DocumentSessionStatus {
  isProcessed?: boolean;
  processingSummary?: ProcessingSummary;
  isIndexed?: boolean;
  indexingSummary?: IndexingSummary;
  lastError?: string | null;
}

