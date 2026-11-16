/**
 * VidyaAI Conversation Management Service
 * Typed client methods for conversation sessions, attached documents, and message history.
 */

import { apiRequest } from './apiClient'
import type {
  ConversationCreate,
  ConversationUpdate,
  ConversationDetail,
  ConversationListResponse,
  AttachedDocumentResponse,
  MessageListResponse,
  AttachDocumentRequest,
} from '../types/conversation'

/**
 * Creates a new study session conversation with an optional custom title.
 */
export async function createConversation(
  data?: ConversationCreate
): Promise<ConversationDetail> {
  return apiRequest<ConversationDetail>('/conversations', {
    method: 'POST',
    body: JSON.stringify(data ?? {}),
  })
}

/**
 * Retrieves paginated conversation summaries ordered by last interaction.
 */
export async function listConversations(
  skip: number = 0,
  limit: number = 20
): Promise<ConversationListResponse> {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  })
  return apiRequest<ConversationListResponse>(`/conversations?${params.toString()}`, {
    method: 'GET',
  })
}

/**
 * Retrieves full details and attached documents for a single conversation.
 */
export async function getConversation(id: string): Promise<ConversationDetail> {
  return apiRequest<ConversationDetail>(`/conversations/${encodeURIComponent(id)}`, {
    method: 'GET',
  })
}

/**
 * Renames a conversation session.
 */
export async function updateConversation(
  id: string,
  data: ConversationUpdate
): Promise<ConversationDetail> {
  return apiRequest<ConversationDetail>(`/conversations/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    body: JSON.stringify(data),
  })
}

/**
 * Deletes a conversation session, cascading to messages and association records.
 * Document library files and vectors are preserved.
 */
export async function deleteConversation(id: string): Promise<void> {
  await apiRequest<void>(`/conversations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  })
}

/**
 * Associates an academic document with a conversation session.
 * Idempotent: repeated calls safely return the existing association.
 */
export async function attachDocument(
  conversationId: string,
  documentId: string
): Promise<AttachedDocumentResponse> {
  const payload: AttachDocumentRequest = { document_id: documentId }
  return apiRequest<AttachedDocumentResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/documents`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    }
  )
}

/**
 * Retrieves all academic documents attached to a conversation.
 */
export async function listAttachedDocuments(
  conversationId: string
): Promise<AttachedDocumentResponse[]> {
  return apiRequest<AttachedDocumentResponse[]>(
    `/conversations/${encodeURIComponent(conversationId)}/documents`,
    {
      method: 'GET',
    }
  )
}

/**
 * Removes a document association from a conversation session.
 * Preserves the document record, PDF file, chunks, and ChromaDB vectors.
 */
export async function detachDocument(
  conversationId: string,
  documentId: string
): Promise<void> {
  await apiRequest<void>(
    `/conversations/${encodeURIComponent(conversationId)}/documents/${encodeURIComponent(documentId)}`,
    {
      method: 'DELETE',
    }
  )
}

/**
 * Retrieves chronological message history with citations for a conversation session.
 */
export async function listConversationMessages(
  conversationId: string,
  skip: number = 0,
  limit: number = 50
): Promise<MessageListResponse> {
  const params = new URLSearchParams({
    skip: String(skip),
    limit: String(limit),
  })
  return apiRequest<MessageListResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages?${params.toString()}`,
    {
      method: 'GET',
    }
  )
}

