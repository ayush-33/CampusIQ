import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { DocumentLibrary } from './DocumentLibrary'
import { ConversationDocumentModal } from '../conversations/ConversationDocumentModal'
import * as documentService from '../../services/documentService'
import * as conversationContext from '../../context/ConversationContext'
import { ApiError, apiRequest } from '../../services/apiClient'
import type { DocumentMetadata, ProcessingSummary, IndexingSummary } from '../../types/document'

const makeDoc = (overrides: Partial<DocumentMetadata> = {}): DocumentMetadata => ({
  id: 'doc-1',
  filename: 'lecture_notes.pdf',
  content_type: 'application/pdf',
  size_bytes: 1024 * 512,
  uploaded_at: '2026-06-01T10:00:00Z',
  storage_path: '/tmp/lecture_notes.pdf',
  ...overrides,
})

describe('DocumentLibrary Hybrid OCR & Status UI (Phase 2.6)', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('displays persisted Digital, Gemini OCR, Hybrid, and Pending Indexing badges across reload', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        makeDoc({
          id: 'doc-digital',
          filename: 'digital_syllabus.pdf',
          processing_status: 'completed',
          indexing_status: 'completed',
          ocr_status: 'not_required',
          extraction_method: 'pymupdf',
          total_pages: 4,
          total_chunks: 12,
        }),
        makeDoc({
          id: 'doc-ocr',
          filename: 'handwritten_math.pdf',
          processing_status: 'completed',
          indexing_status: 'pending',
          ocr_status: 'completed',
          extraction_method: 'gemini_ocr',
          ocr_retry_count: 1,
          total_pages: 3,
          total_chunks: 8,
        }),
        makeDoc({
          id: 'doc-hybrid',
          filename: 'mixed_lab_report.pdf',
          processing_status: 'completed',
          indexing_status: 'completed',
          ocr_status: 'completed',
          extraction_method: 'hybrid',
          total_pages: 6,
          total_chunks: 19,
        }),
      ],
      total: 3,
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('digital_syllabus.pdf')).toBeInTheDocument()
      expect(screen.getByText('handwritten_math.pdf')).toBeInTheDocument()
      expect(screen.getByText('mixed_lab_report.pdf')).toBeInTheDocument()
    })

    expect(screen.getByText('Digital Extraction Completed')).toBeInTheDocument()
    expect(screen.getByText('Gemini OCR Completed')).toBeInTheDocument()
    expect(screen.getByText('Hybrid Extraction Completed')).toBeInTheDocument()
    expect(screen.getByText('Indexing Pending')).toBeInTheDocument()
    expect(screen.getByText('OCR Retries:')).toBeInTheDocument()
    expect(
      screen.getByText(/Digital \(PyMuPDF\) • 4 pages • 12 chunks/i)
    ).toBeInTheDocument()
  })

  it('renders OCR Disabled state, error alert, Retry Process action, and disables Index', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        makeDoc({
          id: 'doc-disabled',
          filename: 'scanned_exam.pdf',
          processing_status: 'failed',
          indexing_status: 'pending',
          ocr_status: 'disabled',
          ocr_error_message:
            'Gemini OCR is disabled on this deployment; cannot extract scanned PDF pages.',
        }),
      ],
      total: 1,
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('scanned_exam.pdf')).toBeInTheDocument()
    })

    expect(screen.getByText('OCR Disabled')).toBeInTheDocument()
    expect(
      screen.getByText(/Gemini OCR is disabled on this deployment/i)
    ).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Retry Process/i })).toBeEnabled()
    expect(screen.getByRole('button', { name: /^Index$/i })).toBeDisabled()
  })

  it('renders OCR Partially Failed state cleanly and disables Index', async () => {
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        makeDoc({
          id: 'doc-partial',
          filename: 'partial_scan.pdf',
          processing_status: 'failed',
          indexing_status: 'pending',
          ocr_status: 'partially_failed',
          ocr_retry_count: 2,
          ocr_error_message:
            'OCR failed on 1 of 3 pages (page 2). No partial index was committed.',
        }),
      ],
      total: 1,
    })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('OCR Partially Failed')).toBeInTheDocument()
    })

    expect(screen.getByText('OCR Retries:')).toBeInTheDocument()
    expect(screen.getByText('2')).toBeInTheDocument()
    expect(screen.getByText(/OCR failed on 1 of 3 pages/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Index$/i })).toBeDisabled()
  })

  it('resets Indexed status back to Indexing Pending upon reprocessing until re-indexed', async () => {
    const initialDoc = makeDoc({
      id: 'doc-reproc',
      filename: 'course_packet.pdf',
      processing_status: 'completed',
      indexing_status: 'completed',
      extraction_method: 'pymupdf',
      ocr_status: 'not_required',
      total_pages: 5,
      total_chunks: 10,
    })
    const reprocessedDoc = makeDoc({
      ...initialDoc,
      indexing_status: 'pending',
      extraction_method: 'hybrid',
      ocr_status: 'completed',
      total_chunks: 14,
    })
    const reindexedDoc = makeDoc({
      ...reprocessedDoc,
      indexing_status: 'completed',
    })

    const listSpy = vi
      .spyOn(documentService, 'listDocuments')
      .mockResolvedValueOnce({ documents: [initialDoc], total: 1 })
      .mockResolvedValueOnce({ documents: [reprocessedDoc], total: 1 })
      .mockResolvedValueOnce({ documents: [reindexedDoc], total: 1 })

    const processSummary: ProcessingSummary = {
      document_id: 'doc-reproc',
      document_name: 'course_packet.pdf',
      total_pages: 5,
      total_chunks: 14,
      chunks_file_path: '/tmp/chunks.json',
      processed_at: '2026-06-01T10:15:00Z',
      extraction_method: 'hybrid',
      ocr_status: 'completed',
      ocr_retry_count: 1,
      failed_ocr_pages: [],
    }
    vi.spyOn(documentService, 'processDocument').mockResolvedValue(processSummary)

    const indexSummary: IndexingSummary = {
      document_id: 'doc-reproc',
      document_name: 'course_packet.pdf',
      chunks_indexed: 14,
      vectors_upserted: 14,
      vectors_deleted: 10,
      collection_name: 'campusiq_docs',
      embedding_model: 'all-MiniLM-L6-v2',
      indexed_at: '2026-06-01T10:16:00Z',
    }
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue(indexSummary)

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('Indexed in ChromaDB')).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: /Re-Process/i }))

    await waitFor(() => {
      expect(screen.getByText('Hybrid Extraction Completed')).toBeInTheDocument()
      expect(screen.getByText('Indexing Pending')).toBeInTheDocument()
    })
    expect(screen.queryByText('Indexed in ChromaDB')).not.toBeInTheDocument()
    expect(listSpy).toHaveBeenCalledTimes(2)

    fireEvent.click(screen.getByRole('button', { name: /^Index$/i }))

    await waitFor(() => {
      expect(screen.getByText('Indexed in ChromaDB')).toBeInTheDocument()
    })
    expect(listSpy).toHaveBeenCalledTimes(3)
  })

  it('refreshes backend state and renders sanitized 429 / 504 OCR errors on Retry', async () => {
    const pendingDoc = makeDoc({
      id: 'doc-retry',
      filename: 'dense_handwriting.pdf',
      processing_status: 'pending',
      indexing_status: 'pending',
    })
    const failedDoc = makeDoc({
      ...pendingDoc,
      processing_status: 'failed',
      ocr_status: 'failed',
      ocr_error_message: 'Gemini OCR rate limit exceeded. Wait before retrying.',
    })
    const fixedDoc = makeDoc({
      ...pendingDoc,
      processing_status: 'completed',
      ocr_status: 'completed',
      extraction_method: 'gemini_ocr',
      total_pages: 2,
      total_chunks: 6,
    })

    vi.spyOn(documentService, 'listDocuments')
      .mockResolvedValueOnce({ documents: [pendingDoc], total: 1 })
      .mockResolvedValueOnce({ documents: [failedDoc], total: 1 })
      .mockResolvedValueOnce({ documents: [fixedDoc], total: 1 })

    vi.spyOn(documentService, 'processDocument')
      .mockRejectedValueOnce(
        new ApiError('Gemini OCR rate limit exceeded. Wait before retrying.', 429)
      )
      .mockResolvedValueOnce({
        document_id: 'doc-retry',
        document_name: 'dense_handwriting.pdf',
        total_pages: 2,
        total_chunks: 6,
        chunks_file_path: '/tmp/c.json',
        processed_at: '2026-06-01T10:20:00Z',
        extraction_method: 'gemini_ocr',
        ocr_status: 'completed',
        ocr_retry_count: 1,
      })

    render(<DocumentLibrary />)

    await waitFor(() => {
      expect(screen.getByText('dense_handwriting.pdf')).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole('button', { name: /^Process$/i }))

    await waitFor(() => {
      expect(screen.getByText('OCR Failed')).toBeInTheDocument()
      expect(
        screen.getAllByText(/Gemini OCR rate limit exceeded/i).length
      ).toBeGreaterThanOrEqual(1)
    })

    fireEvent.click(screen.getByRole('button', { name: /Retry Process/i }))

    await waitFor(() => {
      expect(screen.getByText('Gemini OCR Completed')).toBeInTheDocument()
    })
  })
})

describe('ConversationDocumentModal OCR Readiness Blocking', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('prevents attaching failed, partial OCR, or unindexed docs while allowing ready docs', async () => {
    const attachSpy = vi.fn()
    vi.spyOn(conversationContext, 'useConversationSafe').mockReturnValue({
      conversations: [],
      isLoadingConversations: false,
      conversationsError: null,
      totalConversations: 0,
      hasMoreConversations: false,
      loadMoreConversations: vi.fn(),
      refreshConversations: vi.fn(),
      activeConversationId: 'conv-1',
      activeConversation: {
        id: 'conv-1',
        title: 'OCR Check',
        created_at: '2026-06-01T00:00:00Z',
        updated_at: '2026-06-01T00:00:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      },
      isLoadingActiveConversation: false,
      activeConversationError: null,
      setActiveConversationId: vi.fn(),
      createConversation: vi.fn(),
      renameConversation: vi.fn(),
      deleteConversation: vi.fn(),
      attachedDocuments: [],
      isLoadingAttachedDocs: false,
      attachDocument: attachSpy,
      detachDocument: vi.fn(),
      messages: [],
      isLoadingMessages: false,
      messagesError: null,
      totalMessages: 0,
      hasOlderMessages: false,
      isLoadingOlderMessages: false,
      loadOlderMessages: vi.fn(),
      refreshMessages: vi.fn(),
      isSubmittingTurn: false,
      turnError: null,
      clearTurnError: vi.fn(),
      submitTurn: vi.fn(),
    })

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        makeDoc({
          id: 'doc-ready',
          filename: 'ready_ocr.pdf',
          processing_status: 'completed',
          indexing_status: 'completed',
          ocr_status: 'completed',
          extraction_method: 'gemini_ocr',
        }),
        makeDoc({
          id: 'doc-partial',
          filename: 'partial_ocr.pdf',
          processing_status: 'failed',
          indexing_status: 'pending',
          ocr_status: 'partially_failed',
        }),
        makeDoc({
          id: 'doc-unindexed',
          filename: 'unindexed_doc.pdf',
          processing_status: 'completed',
          indexing_status: 'pending',
          ocr_status: 'not_required',
        }),
      ],
      total: 3,
    })

    render(<ConversationDocumentModal isOpen={true} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText('ready_ocr.pdf')).toBeInTheDocument()
      expect(screen.getByText('partial_ocr.pdf')).toBeInTheDocument()
      expect(screen.getByText('unindexed_doc.pdf')).toBeInTheDocument()
    })

    expect(screen.getByText(/Gemini OCR/i)).toBeInTheDocument()
    expect(screen.getByText(/OCR Partial/i)).toBeInTheDocument()
    expect(screen.getByText(/Not Indexed/i)).toBeInTheDocument()

    const attachButtons = screen.getAllByRole('button', { name: /Attach/i })
    expect(attachButtons[0]).toBeEnabled()
    expect(attachButtons[1]).toBeDisabled()
    expect(attachButtons[2]).toBeDisabled()

    fireEvent.click(attachButtons[0])
    await waitFor(() => {
      expect(attachSpy).toHaveBeenCalledWith('doc-ready')
    })
  })
})

describe('apiClient OCR HTTP Status Fallbacks', () => {
  const originalFetch = globalThis.fetch

  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  it.each([
    [422, /query or document could not be processed/i],
    [429, /rate limit/i],
    [502, /upstream ai service encountered an error/i],
    [504, /ai request timed out/i],
  ])('maps HTTP %i without detail to friendly sanitized ApiError', async (status, pattern) => {
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response('', {
        status,
        headers: { 'Content-Type': 'text/plain' },
      })
    ) as unknown as typeof fetch

    await expect(apiRequest('/api/documents/doc-1/process', { method: 'POST' })).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof ApiError && err.status === status && pattern.test(err.message)
    )
  })
})
