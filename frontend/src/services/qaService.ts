/**
 * CampusIQ Question & Answer and Semantic Retrieval Service
 * Typed client methods for semantic vector search and grounded AI question answering.
 */

import { apiRequest } from './apiClient'
import type { SearchRequest, SearchResponse } from '../types/retrieval'
import type { AskRequest, AskResponse } from '../types/answer'

/**
 * Executes semantic vector search across indexed academic document chunks.
 *
 * @param request Search parameters (query, top_k: 1-50, optional document_id)
 */
export async function searchDocuments(request: SearchRequest): Promise<SearchResponse> {
  return apiRequest<SearchResponse>('/search', {
    method: 'POST',
    body: JSON.stringify({
      query: request.query,
      top_k: request.top_k,
      document_id: request.document_id || null,
    }),
  })
}

/**
 * Submits an academic question for grounded answer generation via Google Gemini with citations.
 *
 * @param request Question parameters (question, top_k: 1-10, optional document_id)
 */
export async function askQuestion(request: AskRequest): Promise<AskResponse> {
  return apiRequest<AskResponse>('/ask', {
    method: 'POST',
    body: JSON.stringify({
      question: request.question,
      top_k: request.top_k,
      document_id: request.document_id || null,
    }),
  })
}
