import { describe, it, expect, vi, beforeEach } from 'vitest'
import {
  createConversation,
  listConversations,
  getConversation,
  updateConversation,
  deleteConversation,
  attachDocument,
  listAttachedDocuments,
  detachDocument,
  listConversationMessages,
} from './conversationService'
import * as apiClient from './apiClient'

describe('conversationService', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  describe('createConversation', () => {
    it('calls /conversations with POST and empty body by default', async () => {
      const mockDetail = {
        id: 'conv_1',
        title: 'New Study Session',
        created_at: '2026-11-07T12:00:00Z',
        updated_at: '2026-11-07T12:00:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDetail)

      const res = await createConversation()
      expect(res).toEqual(mockDetail)
      expect(spy).toHaveBeenCalledWith('/conversations', {
        method: 'POST',
        body: JSON.stringify({}),
      })
    })

    it('calls /conversations with custom title', async () => {
      const mockDetail = {
        id: 'conv_1',
        title: 'Machine Learning Midterm Prep',
        created_at: '2026-11-07T12:00:00Z',
        updated_at: '2026-11-07T12:00:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDetail)

      const res = await createConversation({ title: 'Machine Learning Midterm Prep' })
      expect(res).toEqual(mockDetail)
      expect(spy).toHaveBeenCalledWith('/conversations', {
        method: 'POST',
        body: JSON.stringify({ title: 'Machine Learning Midterm Prep' }),
      })
    })
  })

  describe('listConversations', () => {
    it('calls /conversations with default pagination query params', async () => {
      const mockList = {
        conversations: [
          {
            id: 'conv_1',
            title: 'Neural Networks',
            created_at: '2026-11-07T10:00:00Z',
            updated_at: '2026-11-07T11:00:00Z',
            document_count: 2,
            message_count: 4,
          },
        ],
        total: 1,
        skip: 0,
        limit: 20,
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockList)

      const res = await listConversations()
      expect(res).toEqual(mockList)
      expect(spy).toHaveBeenCalledWith('/conversations?skip=0&limit=20', {
        method: 'GET',
      })
    })

    it('passes custom skip and limit values', async () => {
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue({
        conversations: [],
        total: 50,
        skip: 20,
        limit: 10,
      })

      await listConversations(20, 10)
      expect(spy).toHaveBeenCalledWith('/conversations?skip=20&limit=10', {
        method: 'GET',
      })
    })
  })

  describe('getConversation', () => {
    it('calls /conversations/{id} with encoded conversation_id', async () => {
      const mockDetail = {
        id: 'conv_123',
        title: 'Deep Learning',
        created_at: '2026-11-07T10:00:00Z',
        updated_at: '2026-11-07T11:00:00Z',
        document_count: 1,
        message_count: 2,
        documents: [],
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDetail)

      const res = await getConversation('conv_123')
      expect(res).toEqual(mockDetail)
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123', {
        method: 'GET',
      })
    })
  })

  describe('updateConversation', () => {
    it('calls PATCH /conversations/{id} with new title payload', async () => {
      const mockDetail = {
        id: 'conv_123',
        title: 'Updated Title',
        created_at: '2026-11-07T10:00:00Z',
        updated_at: '2026-11-07T11:30:00Z',
        document_count: 1,
        message_count: 2,
        documents: [],
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDetail)

      const res = await updateConversation('conv_123', { title: 'Updated Title' })
      expect(res).toEqual(mockDetail)
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123', {
        method: 'PATCH',
        body: JSON.stringify({ title: 'Updated Title' }),
      })
    })
  })

  describe('deleteConversation', () => {
    it('calls DELETE /conversations/{id}', async () => {
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(undefined)

      await deleteConversation('conv_123')
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123', {
        method: 'DELETE',
      })
    })
  })

  describe('attachDocument', () => {
    it('calls POST /conversations/{id}/documents with document_id', async () => {
      const mockAttached = {
        id: 'doc_456',
        title: 'Paper.pdf',
        filename: 'Paper.pdf',
        content_type: 'application/pdf',
        file_size: 10240,
        processing_status: 'completed',
        indexing_status: 'indexed',
        total_pages: 5,
        total_chunks: 12,
        created_at: '2026-11-07T09:00:00Z',
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockAttached)

      const res = await attachDocument('conv_123', 'doc_456')
      expect(res).toEqual(mockAttached)
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123/documents', {
        method: 'POST',
        body: JSON.stringify({ document_id: 'doc_456' }),
      })
    })
  })

  describe('listAttachedDocuments', () => {
    it('calls GET /conversations/{id}/documents', async () => {
      const mockDocs = [
        {
          id: 'doc_1',
          filename: 'Notes.pdf',
          content_type: 'application/pdf',
          file_size: 5000,
          processing_status: 'completed',
          indexing_status: 'indexed',
          total_pages: 2,
          total_chunks: 4,
          created_at: '2026-11-07T08:00:00Z',
        },
      ]
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDocs)

      const res = await listAttachedDocuments('conv_123')
      expect(res).toEqual(mockDocs)
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123/documents', {
        method: 'GET',
      })
    })
  })

  describe('detachDocument', () => {
    it('calls DELETE /conversations/{id}/documents/{doc_id}', async () => {
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(undefined)

      await detachDocument('conv_123', 'doc_456')
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123/documents/doc_456', {
        method: 'DELETE',
      })
    })
  })

  describe('listConversationMessages', () => {
    it('calls GET /conversations/{id}/messages with pagination params', async () => {
      const mockMsgList = {
        messages: [
          {
            id: 'msg_1',
            conversation_id: 'conv_123',
            role: 'user',
            content: 'Explain transformers',
            insufficient_evidence: false,
            retrieved_chunks_count: 0,
            created_at: '2026-11-07T10:00:00Z',
            citations: [],
          },
        ],
        total: 1,
        skip: 0,
        limit: 50,
      }
      const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockMsgList)

      const res = await listConversationMessages('conv_123', 0, 50)
      expect(res).toEqual(mockMsgList)
      expect(spy).toHaveBeenCalledWith('/conversations/conv_123/messages?skip=0&limit=50', {
        method: 'GET',
      })
    })
  })
})

