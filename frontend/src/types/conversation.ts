/**
 * VidyaAI Conversation and Study Session Types
 * Aligned with backend Pydantic models in app/schemas/conversation.py
 */

export interface ConversationCreate {
  title?: string;
}

export interface ConversationUpdate {
  title: string;
}

export interface AttachedDocumentResponse {
  id: string;
  title?: string | null;
  filename: string;
  content_type: string;
  file_size: number;
  processing_status: string;
  indexing_status: string;
  total_pages: number;
  total_chunks: number;
  sha256_hash?: string | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  document_count: number;
  message_count: number;
}

export interface ConversationDetail {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  document_count: number;
  message_count: number;
  documents: AttachedDocumentResponse[];
}

export interface CitationResponse {
  id: string;
  message_id: string;
  document_id: string;
  source_id: string;
  document_name: string;
  page_number: number;
  chunk_id: string;
  excerpt: string;
  created_at: string;
}

export interface MessageResponse {
  id: string;
  conversation_id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  insufficient_evidence: boolean;
  retrieved_chunks_count: number;
  created_at: string;
  citations: CitationResponse[];
}

export interface ConversationListResponse {
  conversations: ConversationSummary[];
  total: number;
  skip: number;
  limit: number;
}

export interface MessageListResponse {
  messages: MessageResponse[];
  total: number;
  skip: number;
  limit: number;
}

export interface AttachDocumentRequest {
  document_id: string;
}

// ---------------------------------------------------------------------------
// Stage 3.2E: Queued Question Submission Types
// ---------------------------------------------------------------------------

export type QueuedQuestionStatus = 'pending' | 'executing' | 'paused' | 'failed' | 'completed';

export interface QueuedQuestion {
  id: string;
  conversationId: string; // real conversation ID or 'staged'
  question: string;
  topK: number;
  answerMode: 'strict_document' | 'document_plus_explanation' | 'general_tutor';
  selectedDocIds?: string[];
  documentIds?: string[];
  requiredUploadIds: string[];
  status: QueuedQuestionStatus;
  createdAt: string;
  optimisticMessageId?: string;
  failedUploadId?: string;
  failedDocName?: string;
  errorMessage?: string;
}

