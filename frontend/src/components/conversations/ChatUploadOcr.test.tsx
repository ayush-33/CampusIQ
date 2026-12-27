import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { ChatUploadQueue, type ChatUploadItem } from './ChatUploadQueue'
import { QuestionWorkspace } from '../qa/QuestionWorkspace'
import * as documentService from '../../services/documentService'
import * as conversationContext from '../../context/ConversationContext'
import { ApiError } from '../../services/apiClient'
import type { DocumentMetadata } from '../../types/document'

describe('ChatUploadQueue Hybrid OCR Progress & Error Rendering', () => {
  it('renders clear OCR processing, embedding, and completion metadata without fake percentages', () => {
    const file1 = new File(['%PDF-1.4'], 'scanned_notes.pdf', { type: 'application/pdf' })
    const file2 = new File(['%PDF-1.4'], 'handwritten_hw.pdf', { type: 'application/pdf' })
    const file3 = new File(['%PDF-1.4'], 'failed_scan.pdf', { type: 'application/pdf' })

    const items: ChatUploadItem[] = [
      {
        id: 'u1',
        file: file1,
        targetConversationId: 'conv-1',
        stage: 'processing',
      },
      {
        id: 'u2',
        file: file2,
        targetConversationId: 'conv-1',
        stage: 'completed',
        extractionMethod: 'gemini_ocr',
        ocrStatus: 'completed',
        totalPages: 3,
        totalChunks: 9,
      },
      {
        id: 'u3',
        file: file3,
        targetConversationId: 'conv-1',
        stage: 'error',
        errorMessage:
          'OCR timed out while transcribing handwritten page 2. Retry processing when ready.',
      },
    ]

    const onRetry = vi.fn()
    render(
      <ChatUploadQueue
        items={items}
        onRetry={onRetry}
        onDismiss={vi.fn()}
        onClearCompleted={vi.fn()}
      />
    )

    expect(screen.getByText('Analysing & Extracting...')).toBeInTheDocument()
    expect(
      screen.getByText(/Analysing pages • Digital text \/ Gemini OCR • Creating chunks/i)
    ).toBeInTheDocument()
    expect(screen.getByText('Attached')).toBeInTheDocument()
    expect(screen.getByText(/Gemini OCR • 3 pages • 9 chunks/i)).toBeInTheDocument()

    const alertEl = screen.getByRole('alert')
    expect(alertEl).toHaveTextContent(
      /OCR timed out while transcribing handwritten page 2/i
    )
    expect(alertEl.className).toContain('break-words')

    fireEvent.click(screen.getByRole('button', { name: /Retry/i }))
    expect(onRetry).toHaveBeenCalledWith('u3')
  })
})

describe('QuestionWorkspace Chat Upload OCR Fail-Closed & Retry Flow', () => {
  const attachSpy = vi.fn()

  beforeEach(() => {
    vi.restoreAllMocks()
    attachSpy.mockReset().mockResolvedValue(undefined)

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
        title: 'Handwritten Study Session',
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
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('halts before indexing/attaching when OCR fails (504), displays backend error, and completes on Retry', async () => {
    const uploadedDoc: DocumentMetadata = {
      id: 'doc-ocr-fail',
      filename: 'scanned_handwriting.pdf',
      content_type: 'application/pdf',
      size_bytes: 2048,
      uploaded_at: '2026-06-01T10:00:00Z',
      storage_path: '/tmp/scanned_handwriting.pdf',
      processing_status: 'pending',
      indexing_status: 'pending',
    }

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: uploadedDoc,
    })
    const processSpy = vi
      .spyOn(documentService, 'processDocument')
      .mockRejectedValueOnce(
        new ApiError('OCR processing timed out on scanned page 2.', 504)
      )
      .mockResolvedValueOnce({
        document_id: 'doc-ocr-fail',
        document_name: 'scanned_handwriting.pdf',
        total_pages: 2,
        total_chunks: 5,
        chunks_file_path: '/tmp/c.json',
        processed_at: '2026-06-01T10:01:00Z',
        extraction_method: 'gemini_ocr',
        ocr_status: 'completed',
        ocr_retry_count: 1,
      })
    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      document_id: 'doc-ocr-fail',
      document_name: 'scanned_handwriting.pdf',
      chunks_indexed: 5,
      vectors_upserted: 5,
      vectors_deleted: 0,
      collection_name: 'campusiq_docs',
      embedding_model: 'all-MiniLM-L6-v2',
      indexed_at: '2026-06-01T10:02:00Z',
    })

    render(<QuestionWorkspace />)

    const input = screen.getByTestId('chat-file-input')
    const pdf = new File(['%PDF-1.4 scan'], 'scanned_handwriting.pdf', {
      type: 'application/pdf',
    })
    fireEvent.change(input, { target: { files: [pdf] } })

    await waitFor(() => {
      expect(
        screen.getByText(/OCR processing timed out on scanned page 2\./i)
      ).toBeInTheDocument()
    })

    expect(processSpy).toHaveBeenCalledTimes(1)
    expect(indexSpy).not.toHaveBeenCalled()
    expect(attachSpy).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: /Retry/i }))

    await waitFor(() => {
      expect(screen.getByText('Attached')).toBeInTheDocument()
    })

    expect(processSpy).toHaveBeenCalledTimes(2)
    expect(indexSpy).toHaveBeenCalledWith('doc-ocr-fail')
    expect(attachSpy).toHaveBeenCalledWith('doc-ocr-fail', 'conv-1')
    expect(screen.getByText(/Gemini OCR • 2 pages • 5 chunks/i)).toBeInTheDocument()
  })

  it('fails closed and never indexes when processDocument returns partially_failed OCR status', async () => {
    const uploadedDoc: DocumentMetadata = {
      id: 'doc-partial-chat',
      filename: 'partial_chat_scan.pdf',
      content_type: 'application/pdf',
      size_bytes: 2048,
      uploaded_at: '2026-06-01T10:00:00Z',
      storage_path: '/tmp/partial_chat_scan.pdf',
      processing_status: 'pending',
      indexing_status: 'pending',
    }

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: uploadedDoc,
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      document_id: 'doc-partial-chat',
      document_name: 'partial_chat_scan.pdf',
      total_pages: 3,
      total_chunks: 4,
      chunks_file_path: '/tmp/c.json',
      processed_at: '2026-06-01T10:01:00Z',
      extraction_method: 'hybrid',
      ocr_status: 'partially_failed',
      ocr_error_message: 'Page 3 OCR failed due to Gemini quota limit.',
    })
    const indexSpy = vi.spyOn(documentService, 'indexDocument')

    render(<QuestionWorkspace />)

    const input = screen.getByTestId('chat-file-input')
    const pdf = new File(['%PDF-1.4 partial'], 'partial_chat_scan.pdf', {
      type: 'application/pdf',
    })
    fireEvent.change(input, { target: { files: [pdf] } })

    await waitFor(() => {
      expect(
        screen.getByText(/Page 3 OCR failed due to Gemini quota limit\./i)
      ).toBeInTheDocument()
    })

    expect(indexSpy).not.toHaveBeenCalled()
    expect(attachSpy).not.toHaveBeenCalled()
  })

  it('does not reuse a library document whose OCR/processing previously failed', async () => {
    const failedLibDoc: DocumentMetadata = {
      id: 'doc-lib-failed',
      filename: 'retry_me.pdf',
      content_type: 'application/pdf',
      size_bytes: 1024,
      uploaded_at: '2026-06-01T09:00:00Z',
      storage_path: '/tmp/retry_me.pdf',
      processing_status: 'failed',
      indexing_status: 'completed',
      ocr_status: 'partially_failed',
    }

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [failedLibDoc],
      total: 1,
    })
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Document already exists',
      document: failedLibDoc,
    })
    const processSpy = vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      document_id: 'doc-lib-failed',
      document_name: 'retry_me.pdf',
      total_pages: 1,
      total_chunks: 3,
      chunks_file_path: '/tmp/c.json',
      processed_at: '2026-06-01T10:05:00Z',
      extraction_method: 'gemini_ocr',
      ocr_status: 'completed',
    })
    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      document_id: 'doc-lib-failed',
      document_name: 'retry_me.pdf',
      chunks_indexed: 3,
      vectors_upserted: 3,
      vectors_deleted: 0,
      collection_name: 'campusiq_docs',
      embedding_model: 'all-MiniLM-L6-v2',
      indexed_at: '2026-06-01T10:06:00Z',
    })

    render(<QuestionWorkspace />)

    const input = screen.getByTestId('chat-file-input')
    const pdf = new File(['%PDF-1.4 retry'], 'retry_me.pdf', {
      type: 'application/pdf',
    })
    fireEvent.change(input, { target: { files: [pdf] } })

    await waitFor(() => {
      expect(screen.getByText('Attached')).toBeInTheDocument()
    })

    expect(uploadSpy).toHaveBeenCalled()
    expect(processSpy).toHaveBeenCalledWith('doc-lib-failed')
    expect(indexSpy).toHaveBeenCalledWith('doc-lib-failed')
    expect(attachSpy).toHaveBeenCalledWith('doc-lib-failed', 'conv-1')
  })
})
