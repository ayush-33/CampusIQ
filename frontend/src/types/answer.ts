/**
 * VidyaAI Grounded AI Answer Types
 * Aligned with backend Pydantic models in app/schemas/answer.py
 */

export type AnswerMode = 'strict_document' | 'document_plus_explanation' | 'general_tutor';

export interface AskRequest {
  question: string;
  top_k?: number;
  answer_mode?: AnswerMode;
  conversation_id?: string | null;
  document_id?: string | null;
  document_ids?: string[] | null;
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
  conversation_id?: string | null;
  user_message_id?: string | null;
  assistant_message_id?: string | null;
  answer_mode?: AnswerMode;
}
