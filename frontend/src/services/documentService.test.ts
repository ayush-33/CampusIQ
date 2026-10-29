import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import {
  listDocuments,
  uploadDocument,
  processDocument,
  indexDocument,
  deleteDocument,
} from './documentService'
import * as apiClient from './apiClient'

describe('documentService', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('listDocuments calls /documents with GET', async () => {
    const mockResponse = {
      documents: [
        {
          id: 'doc-1',
          filename: 'syllabus.pdf',
          content_type: 'application/pdf',
          size_bytes: 2048,
          uploaded_at: '2026-10-27T12:00:00Z',
        },
      ],
      total: 1,
    }
    const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockResponse)

    const result = await listDocuments()
    expect(result).toEqual(mockResponse)
    expect(spy).toHaveBeenCalledWith('/documents', { method: 'GET' })
  })

  it('uploadDocument appends file to FormData and posts to /documents/upload', async () => {
    const mockUploadResponse = {
      message: 'Document uploaded successfully',
      document: {
        id: 'doc-2',
        filename: 'notes.pdf',
        content_type: 'application/pdf',
        size_bytes: 4096,
        uploaded_at: '2026-10-27T12:00:00Z',
      },
    }
    const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockUploadResponse)

    const testFile = new File(['content'], 'notes.pdf', { type: 'application/pdf' })
    const result = await uploadDocument(testFile)

    expect(result).toEqual(mockUploadResponse)
    expect(spy).toHaveBeenCalledWith(
      '/documents/upload',
      expect.objectContaining({
        method: 'POST',
        body: expect.any(FormData),
      })
    )
  })

  it('processDocument calls /documents/{id}/process with POST', async () => {
    const mockSummary = {
      message: 'Document processed successfully',
      document_id: 'doc-123',
      document_name: 'lecture.pdf',
      total_pages: 5,
      total_chunks: 14,
      total_characters: 9200,
    }
    const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockSummary)

    const result = await processDocument('doc-123')
    expect(result).toEqual(mockSummary)
    expect(spy).toHaveBeenCalledWith('/documents/doc-123/process', { method: 'POST' })
  })

  it('indexDocument calls /documents/{id}/index with POST', async () => {
    const mockIndexSummary = {
      message: 'Document indexed successfully',
      document_id: 'doc-123',
      document_name: 'lecture.pdf',
      chunks_indexed: 14,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    }
    const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockIndexSummary)

    const result = await indexDocument('doc-123')
    expect(result).toEqual(mockIndexSummary)
    expect(spy).toHaveBeenCalledWith('/documents/doc-123/index', { method: 'POST' })
  })

  it('deleteDocument calls /documents/{id} with DELETE', async () => {
    const mockDelete = {
      message: 'Document deleted successfully',
      document_id: 'doc-123',
    }
    const spy = vi.spyOn(apiClient, 'apiRequest').mockResolvedValue(mockDelete)

    const result = await deleteDocument('doc-123')
    expect(result).toEqual(mockDelete)
    expect(spy).toHaveBeenCalledWith('/documents/doc-123', { method: 'DELETE' })
  })
})
