import { describe, it, expect, vi, beforeEach } from 'vitest'
import { searchDocuments, askQuestion } from './qaService'
import * as apiClient from './apiClient'

describe('qaService', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  describe('searchDocuments', () => {
    it('calls /search with POST and JSON body', async () => {
      const mockSearchResponse = {
        query: 'supervised learning algorithms',
        results_count: 1,
        results: [
          {
            chunk_id: 'chk_123',
            document_id: 'doc_1',
            document_name: 'ML_Intro.pdf',
            page_number: 2,
            chunk_index: 0,
            text: 'Supervised learning involves training on labeled data.',
            distance: 0.15,
            similarity: 0.85,
          },
        ],
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockSearchResponse)

      const result = await searchDocuments({
        query: 'supervised learning algorithms',
        top_k: 5,
        document_id: 'doc_1',
      })

      expect(result).toEqual(mockSearchResponse)
      expect(spy).toHaveBeenCalledWith('/search', {
        method: 'POST',
        body: JSON.stringify({
          query: 'supervised learning algorithms',
          top_k: 5,
          document_id: 'doc_1',
        }),
      })
    })
  })

  describe('askQuestion', () => {
    it('calls /ask with POST and JSON body', async () => {
      const mockAskResponse = {
        question: 'What is supervised learning?',
        answer: 'Supervised learning is machine learning using labeled training data [S1].',
        citations: [
          {
            source_id: 'S1',
            document_id: 'doc_1',
            document_name: 'ML_Intro.pdf',
            page_number: 2,
            chunk_id: 'chk_123',
            excerpt: 'Supervised learning involves training on labeled data.',
          },
        ],
        retrieved_chunks_count: 1,
        insufficient_evidence: false,
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockAskResponse)

      const result = await askQuestion({
        question: 'What is supervised learning?',
        top_k: 3,
        document_id: null,
      })

      expect(result).toEqual(mockAskResponse)
      expect(spy).toHaveBeenCalledWith('/ask', {
        method: 'POST',
        body: JSON.stringify({
          question: 'What is supervised learning?',
          top_k: 3,
          answer_mode: 'document_plus_explanation',
          document_id: null,
        }),
      })
    })

    it('calls /ask with conversation_id and omits document_id/document_ids', async () => {
      const mockAskResponse = {
        question: 'What is regularization?',
        answer: 'Regularization prevents overfitting [S1].',
        citations: [],
        retrieved_chunks_count: 2,
        insufficient_evidence: false,
        conversation_id: 'conv_abc',
        user_message_id: 'msg_user_1',
        assistant_message_id: 'msg_asst_1',
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockAskResponse)

      const result = await askQuestion({
        question: 'What is regularization?',
        top_k: 5,
        conversation_id: 'conv_abc',
        document_id: 'should_be_omitted',
        document_ids: ['should_also_be_omitted'],
      })

      expect(result).toEqual(mockAskResponse)
      expect(spy).toHaveBeenCalledWith('/ask', {
        method: 'POST',
        body: JSON.stringify({
          question: 'What is regularization?',
          top_k: 5,
          answer_mode: 'document_plus_explanation',
          conversation_id: 'conv_abc',
        }),
      })
    })

    it('forwards custom answer_mode to /ask payload', async () => {
      const mockAskResponse = {
        question: 'Explain recursion.',
        answer: 'Recursion is...',
        citations: [],
        retrieved_chunks_count: 0,
        insufficient_evidence: false,
        answer_mode: 'general_tutor' as const,
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockAskResponse)

      const result = await askQuestion({
        question: 'Explain recursion.',
        top_k: 5,
        answer_mode: 'general_tutor',
      })

      expect(result).toEqual(mockAskResponse)
      expect(spy).toHaveBeenCalledWith('/ask', {
        method: 'POST',
        body: JSON.stringify({
          question: 'Explain recursion.',
          top_k: 5,
          answer_mode: 'general_tutor',
          document_id: null,
        }),
      })
    })
  })
})
