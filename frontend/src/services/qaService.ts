/**
 * VidyaAI Question & Answer and Semantic Retrieval Service
 * Typed client methods for semantic vector search and grounded AI question answering.
 */

import { apiRequest } from './apiClient'
import type { SearchRequest, SearchResponse } from '../types/retrieval'
import type { AskRequest, AskResponse } from '../types/answer'

/**
 * Executes semantic vector search across indexed academic document chunks.
 *
 * @param request Search parameters (query, top_k: 1-50, optional document_id, optional document_ids)
 */
export async function searchDocuments(request: SearchRequest): Promise<SearchResponse> {
  const payload: Record<string, unknown> = {
    query: request.query,
    top_k: request.top_k,
    document_id: request.document_id || null,
  }
  if (request.document_ids !== undefined) {
    payload.document_ids = request.document_ids
  }

  return apiRequest<SearchResponse>('/search', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

/**
 * Submits an academic question for grounded answer generation via Google Gemini with citations.
 * Supports active study sessions via conversation_id (with strict document isolation).
 *
 * @param request Question parameters (question, top_k: 1-10, optional conversation_id, optional document_id, optional document_ids)
 */
export async function askQuestion(request: AskRequest): Promise<AskResponse> {
  const payload: Record<string, unknown> = {
    question: request.question,
    top_k: request.top_k,
    answer_mode: request.answer_mode || 'document_plus_explanation',
  }

  if (request.conversation_id) {
    // When conversation_id is present, document scope is derived exclusively from attached documents.
    // Direct document filters must be omitted to prevent HTTP 422 errors.
    payload.conversation_id = request.conversation_id
  } else {
    payload.document_id = request.document_id || null
    if (request.document_ids !== undefined) {
      payload.document_ids = request.document_ids
    }
  }

  return apiRequest<AskResponse>('/ask', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}
