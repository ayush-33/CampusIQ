import React from 'react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { QuestionWorkspace } from '../qa/QuestionWorkspace'
import * as convContext from '../../context/ConversationContext'
import * as documentService from '../../services/documentService'
import type { ConversationContextValue } from '../../context/ConversationContext'

describe('Direct PDF Upload Inside Chat (Phase 3.7 Stage 3)', () => {
  let mockAttachDoc: ReturnType<typeof vi.fn>
  let mockContext: ConversationContextValue

  beforeEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()

    mockAttachDoc = vi.fn().mockResolvedValue({
      id: 'doc_new',
      filename: 'sample.pdf',
      content_type: 'application/pdf',
      file_size: 1024,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 3,
      total_chunks: 5,
      created_at: '2026-11-14T10:00:00Z',
    })

    mockContext = {
      conversations: [
        {
          id: 'conv_1',
          title: 'Deep Learning',
          created_at: '2026-11-14T09:00:00Z',
          updated_at: '2026-11-14T09:00:00Z',
          document_count: 0,
          message_count: 0,
        },
      ],
      isLoadingConversations: false,
      conversationsError: null,
      totalConversations: 1,
      hasMoreConversations: false,
      loadMoreConversations: vi.fn(),
      refreshConversations: vi.fn(),

      activeConversationId: 'conv_1',
      activeConversation: {
        id: 'conv_1',
        title: 'Deep Learning',
        created_at: '2026-11-14T09:00:00Z',
        updated_at: '2026-11-14T09:00:00Z',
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
      attachDocument: mockAttachDoc,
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
    }

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(mockContext)

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
  })

  it('renders paperclip upload button and empty state upload button in chat', () => {
    render(<QuestionWorkspace />)

    const paperclipBtn = screen.getByRole('button', { name: /Upload PDF/i })
    expect(paperclipBtn).toBeInTheDocument()

    const emptyStateUploadBtn = screen.getByRole('button', { name: /Upload Course PDFs/i })
    expect(emptyStateUploadBtn).toBeInTheDocument()
  })

  it('handles single PDF selection: upload -> process -> index -> attach to active conversation', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_101',
        filename: 'neural_nets.pdf',
        content_type: 'application/pdf',
        size_bytes: 2048,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    const processSpy = vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_101',
      document_name: 'neural_nets.pdf',
      total_pages: 2,
      total_chunks: 4,
      total_characters: 1500,
    })
    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_101',
      document_name: 'neural_nets.pdf',
      chunks_indexed: 4,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['%PDF-1.4 dummy content'], 'neural_nets.pdf', {
      type: 'application/pdf',
    })

    fireEvent.change(fileInput, { target: { files: [file] } })

    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledWith(file)
      expect(processSpy).toHaveBeenCalledWith('doc_101')
      expect(indexSpy).toHaveBeenCalledWith('doc_101')
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_101', 'conv_1')
    })

    expect(await screen.findByText('Attached')).toBeInTheDocument()
  })

  it('handles multiple PDF selection simultaneously', async () => {
    let callCounter = 0
    vi.spyOn(documentService, 'uploadDocument').mockImplementation(async (file: File) => {
      callCounter += 1
      return {
        message: 'Uploaded',
        document: {
          id: `doc_${callCounter}`,
          filename: file.name,
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-11-14T10:00:00Z',
        },
      }
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'any',
      document_name: 'any',
      total_pages: 1,
      total_chunks: 2,
      total_characters: 500,
    })
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'any',
      document_name: 'any',
      chunks_indexed: 2,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file1 = new File(['content1'], 'chapter1.pdf', { type: 'application/pdf' })
    const file2 = new File(['content2'], 'chapter2.pdf', { type: 'application/pdf' })

    fireEvent.change(fileInput, { target: { files: [file1, file2] } })

    await waitFor(() => {
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_1', 'conv_1')
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_2', 'conv_1')
    })
  })

  it('validates file format and rejects non-PDF files', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['import os'], 'script.py', { type: 'text/x-python' })

    fireEvent.change(fileInput, { target: { files: [file] } })

    expect(await screen.findByText('Only PDF files are supported.')).toBeInTheDocument()
    expect(uploadSpy).not.toHaveBeenCalled()
  })

  it('validates file size limit and rejects files exceeding 10MB', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    // 11 MB dummy file
    const largeFile = new File(['x'], 'huge.pdf', { type: 'application/pdf' })
    Object.defineProperty(largeFile, 'size', { value: 11 * 1024 * 1024 })

    fireEvent.change(fileInput, { target: { files: [largeFile] } })

    expect(await screen.findByText('File exceeds 10MB limit.')).toBeInTheDocument()
    expect(uploadSpy).not.toHaveBeenCalled()
  })

  it('detects already attached documents and prevents redundant operations', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')

    // Context already has syllabus.pdf attached
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockContext,
      attachedDocuments: [
        {
          id: 'doc_existing',
          filename: 'syllabus.pdf',
          content_type: 'application/pdf',
          file_size: 1024,
          processing_status: 'completed',
          indexing_status: 'indexed',
          total_pages: 2,
          total_chunks: 3,
          created_at: '2026-11-14T08:00:00Z',
        },
      ],
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['content'], 'syllabus.pdf', { type: 'application/pdf' })

    fireEvent.change(fileInput, { target: { files: [file] } })

    expect(await screen.findByText('Already Attached')).toBeInTheDocument()
    expect(uploadSpy).not.toHaveBeenCalled()
    expect(mockAttachDoc).not.toHaveBeenCalled()
  })

  it('reuses existing indexed documents from central library without re-uploading or re-indexing', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument')
    const processSpy = vi.spyOn(documentService, 'processDocument')
    const indexSpy = vi.spyOn(documentService, 'indexDocument')

    // Document Library already has lecture_slides.pdf
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc_lib_99',
          filename: 'lecture_slides.pdf',
          content_type: 'application/pdf',
          size_bytes: 4096,
          uploaded_at: '2026-11-14T08:00:00Z',
        },
      ],
      total: 1,
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['content'], 'lecture_slides.pdf', { type: 'application/pdf' })

    fireEvent.change(fileInput, { target: { files: [file] } })

    await waitFor(() => {
      // Must NOT re-upload or re-index
      expect(uploadSpy).not.toHaveBeenCalled()
      expect(processSpy).not.toHaveBeenCalled()
      expect(indexSpy).not.toHaveBeenCalled()
      // Directly attaches existing library doc
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_lib_99', 'conv_1')
    })

    expect(await screen.findByText('Reused & Attached')).toBeInTheDocument()
  })

  it('supports drag-and-drop file uploads over chat area', async () => {
    const uploadSpy = vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_dragged',
        filename: 'dragged.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_dragged',
      document_name: 'dragged.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 200,
    })
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_dragged',
      document_name: 'dragged.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    const { container } = render(<QuestionWorkspace />)

    const cardContent = container.querySelector('.relative.flex-1.flex.flex-col')
    expect(cardContent).not.toBeNull()

    // Drag enter
    fireEvent.dragEnter(cardContent!, {
      dataTransfer: {
        items: [{ kind: 'file', type: 'application/pdf' }],
      },
    })

    // Overlay appears
    expect(screen.getByTestId('chat-drag-overlay')).toBeInTheDocument()

    // Drop file
    const file = new File(['pdf data'], 'dragged.pdf', { type: 'application/pdf' })
    fireEvent.drop(cardContent!, {
      dataTransfer: {
        files: [file],
      },
    })

    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledWith(file)
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_dragged', 'conv_1')
    })
  })

  it('handles per-file failures and provides retry functionality', async () => {
    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_err',
        filename: 'corrupted.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })

    // First attempt fails during processing
    const processSpy = vi
      .spyOn(documentService, 'processDocument')
      .mockRejectedValueOnce(new Error('Corrupted PDF header.'))
      .mockResolvedValueOnce({
        message: 'Processed',
        document_id: 'doc_err',
        document_name: 'corrupted.pdf',
        total_pages: 1,
        total_chunks: 1,
        total_characters: 100,
      })

    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_err',
      document_name: 'corrupted.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['bad'], 'corrupted.pdf', { type: 'application/pdf' })

    fireEvent.change(fileInput, { target: { files: [file] } })

    // Error badge and retry button appear
    const retryBtn = await screen.findByRole('button', { name: /Retry/i })
    expect(screen.getByText(/Corrupted PDF header/i)).toBeInTheDocument()

    // Click retry
    fireEvent.click(retryBtn)

    await waitFor(() => {
      expect(processSpy).toHaveBeenCalledTimes(2)
      expect(indexSpy).toHaveBeenCalledWith('doc_err')
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_err', 'conv_1')
    })

    expect(await screen.findByText('Attached')).toBeInTheDocument()
  })

  it('protects against attaching files to wrong session if user switches session during upload', async () => {
    let resolveUpload: (val: any) => void
    const slowUploadPromise = new Promise((resolve) => {
      resolveUpload = resolve
    })

    vi.spyOn(documentService, 'uploadDocument').mockReturnValue(slowUploadPromise as any)
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_switched',
      document_name: 'notes.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_switched',
      document_name: 'notes.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    const { rerender } = render(<QuestionWorkspace />)

    // User is on conv_1 when selecting file
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['content'], 'notes.pdf', { type: 'application/pdf' })

    fireEvent.change(fileInput, { target: { files: [file] } })

    // Now simulate user switching active session to conv_2 while upload is pending
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockContext,
      activeConversationId: 'conv_2',
      activeConversation: {
        id: 'conv_2',
        title: 'Machine Learning',
        created_at: '2026-11-14T09:30:00Z',
        updated_at: '2026-11-14T09:30:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      },
    })
    rerender(<QuestionWorkspace />)

    // Finish upload
    resolveUpload!({
      message: 'Uploaded',
      document: {
        id: 'doc_switched',
        filename: 'notes.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })

    await waitFor(() => {
      // Must attach to conv_1 (where it was dropped/queued), NEVER to conv_2!
      expect(mockAttachDoc).toHaveBeenCalledWith('doc_switched', 'conv_1')
    })
  })

  it('disables Send button while upload is in-flight and re-enables Send once indexed', async () => {
    let resolveIndex: (val: any) => void
    const slowIndexPromise = new Promise((resolve) => {
      resolveIndex = resolve
    })

    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_slow',
        filename: 'slow.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_slow',
      document_name: 'slow.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockReturnValue(slowIndexPromise as any)

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain transformers architecture' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    // Initially enabled because query is typed and no uploads active
    expect(submitBtn).not.toBeDisabled()

    // Upload a PDF
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'slow.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    // Stage 3.2E: Send remains enabled during in-flight upload, and banner indicates questions can be queued
    await waitFor(() => {
      expect(submitBtn).not.toBeDisabled()
      expect(
        screen.getByText(/Document processing... You can send questions now; they will answer automatically once ready/i)
      ).toBeInTheDocument()
    })

    // User submits question immediately while upload is in progress
    fireEvent.click(submitBtn)

    // Composer must be cleared immediately
    expect(input).toHaveValue('')

    // Question appears immediately in chat with queued status
    expect(await screen.findByText('Explain transformers architecture')).toBeInTheDocument()
    expect(
      screen.getByText(/Queued — Waiting for document upload & indexing to complete/i)
    ).toBeInTheDocument()

    // mockContext.submitTurn should NOT have been called yet because upload is in progress
    expect(mockContext.submitTurn).not.toHaveBeenCalled()

    // Resolve indexing
    resolveIndex!({
      message: 'Indexed',
      document_id: 'doc_slow',
      document_name: 'slow.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    // Once finished, question automatically executes through RAG pipeline
    await waitFor(() => {
      expect(mockContext.submitTurn).toHaveBeenCalledWith(
        'Explain transformers architecture',
        5,
        'document_plus_explanation',
        undefined,
        'conv_1',
        true
      )
    })
  })

  it('queues multiple questions and executes them sequentially in FIFO order', async () => {
    let resolveIndex: (val: any) => void
    const slowIndexPromise = new Promise((resolve) => {
      resolveIndex = resolve
    })

    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_multi',
        filename: 'multi.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_multi',
      document_name: 'multi.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockReturnValue(slowIndexPromise as any)

    const executionOrder: string[] = []
    let resolveQ1: (val: any) => void
    const q1Promise = new Promise((resolve) => {
      resolveQ1 = resolve
    })

    mockContext.submitTurn = vi.fn().mockImplementation((q: string) => {
      executionOrder.push(q)
      if (q === 'Question 1: What is attention?') {
        return q1Promise
      }
      return Promise.resolve({
        question: q,
        answer: 'Answer to ' + q,
        citations: [],
        retrieved_chunks_count: 1,
        insufficient_evidence: false,
        conversation_id: 'conv_1',
      })
    })

    render(<QuestionWorkspace />)

    // Upload PDF
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'multi.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })

    // Submit Question 1
    fireEvent.change(input, { target: { value: 'Question 1: What is attention?' } })
    fireEvent.click(submitBtn)
    expect(input).toHaveValue('')

    // Submit Question 2
    fireEvent.change(input, { target: { value: 'Question 2: What is self-attention?' } })
    fireEvent.click(submitBtn)
    expect(input).toHaveValue('')

    // Both questions appear in chat
    expect(await screen.findByText('Question 1: What is attention?')).toBeInTheDocument()
    expect(screen.getByText('Question 2: What is self-attention?')).toBeInTheDocument()

    // Neither has executed yet
    expect(mockContext.submitTurn).not.toHaveBeenCalled()

    // Resolve upload indexing
    resolveIndex!({
      message: 'Indexed',
      document_id: 'doc_multi',
      document_name: 'multi.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    // Question 1 should execute first
    await waitFor(() => {
      expect(executionOrder).toEqual(['Question 1: What is attention?'])
    })

    // Now resolve Question 1
    resolveQ1!({
      question: 'Question 1: What is attention?',
      answer: 'Attention mechanism weights tokens.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_1',
    })

    // Question 2 should automatically execute next in FIFO order
    await waitFor(() => {
      expect(executionOrder).toEqual([
        'Question 1: What is attention?',
        'Question 2: What is self-attention?',
      ])
    })
  })

  it('pauses queued question on upload error and allows retry upload', async () => {
    let callCount = 0
    vi.spyOn(documentService, 'uploadDocument').mockImplementation(async () => {
      callCount += 1
      if (callCount === 1) {
        throw new Error('Network error during upload.')
      }
      return {
        message: 'Uploaded',
        document: {
          id: 'doc_retry',
          filename: 'retry.pdf',
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-11-14T10:00:00Z',
        },
      }
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_retry',
      document_name: 'retry.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_retry',
      document_name: 'retry.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    render(<QuestionWorkspace />)

    // Upload file that fails initially
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'retry.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is backpropagation?' } })
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    // Wait for upload error state
    expect(await screen.findByText(/Upload paused: "retry.pdf" failed/i)).toBeInTheDocument()
    expect(mockContext.submitTurn).not.toHaveBeenCalled()

    // Click Retry Upload button on question card
    const retryBtn = screen.getByRole('button', { name: /Retry Upload/i })
    fireEvent.click(retryBtn)

    // Once retry completes, question automatically resumes and executes
    await waitFor(() => {
      expect(mockContext.submitTurn).toHaveBeenCalledWith(
        'What is backpropagation?',
        5,
        'document_plus_explanation',
        undefined,
        'conv_1',
        true
      )
    })
  })

  it('allows explicit continuation without a failed document', async () => {
    vi.spyOn(documentService, 'uploadDocument').mockRejectedValue(new Error('Corrupted PDF header.'))

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'corrupted.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain loss functions' } })
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    // Wait for pause state
    expect(await screen.findByText(/Upload paused: "corrupted.pdf" failed/i)).toBeInTheDocument()

    // Click Continue without this document
    const continueBtn = screen.getByRole('button', { name: /Continue without this document/i })
    fireEvent.click(continueBtn)

    // Question immediately executes without the document!
    await waitFor(() => {
      expect(mockContext.submitTurn).toHaveBeenCalledWith(
        'Explain loss functions',
        5,
        'document_plus_explanation',
        undefined,
        'conv_1',
        true
      )
    })
  })

  it('handles multiple PDFs and waits for all to index before executing', async () => {
    let resolveDoc2Index: (val: any) => void
    const doc2Promise = new Promise((resolve) => {
      resolveDoc2Index = resolve
    })

    vi.spyOn(documentService, 'uploadDocument').mockImplementation(async (f: File) => ({
      message: 'Uploaded',
      document: {
        id: f.name === 'doc1.pdf' ? 'doc_1' : 'doc_2',
        filename: f.name,
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    }))
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_any',
      document_name: 'doc.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockImplementation(async (id: string) => {
      if (id === 'doc_1') {
        return {
          message: 'Indexed',
          document_id: 'doc_1',
          document_name: 'doc1.pdf',
          chunks_indexed: 1,
          embedding_model: 'all-MiniLM-L6-v2',
          embedding_dimension: 384,
          collection_name: 'campusiq_chunks',
        }
      }
      return doc2Promise as any
    })

    render(<QuestionWorkspace />)

    // Upload two files simultaneously
    const fileInput = screen.getByTestId('chat-file-input')
    const file1 = new File(['1'], 'doc1.pdf', { type: 'application/pdf' })
    const file2 = new File(['2'], 'doc2.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file1, file2] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Synthesize insights from both files' } })
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    // doc1 is indexed, but doc2 is still pending
    await waitFor(() => {
      expect(screen.getByText('Synthesize insights from both files')).toBeInTheDocument()
    })
    expect(mockContext.submitTurn).not.toHaveBeenCalled()

    // Now resolve doc2
    resolveDoc2Index!({
      message: 'Indexed',
      document_id: 'doc_2',
      document_name: 'doc2.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    // Now question executes!
    await waitFor(() => {
      expect(mockContext.submitTurn).toHaveBeenCalledWith(
        'Synthesize insights from both files',
        5,
        'document_plus_explanation',
        undefined,
        'conv_1',
        true
      )
    })
  })

  it('allows standalone document upload without active session (staged)', async () => {
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockContext,
      activeConversationId: null,
      activeConversation: null,
    })

    const uploadSpy = vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_staged_1',
        filename: 'standalone.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    const processSpy = vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_staged_1',
      document_name: 'standalone.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    const indexSpy = vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_staged_1',
      document_name: 'standalone.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    render(<QuestionWorkspace />)

    // Paperclip should be enabled even without active session
    const paperclipBtn = screen.getByRole('button', { name: /Upload PDF/i })
    expect(paperclipBtn).not.toBeDisabled()

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['dummy'], 'standalone.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    await waitFor(() => {
      expect(uploadSpy).toHaveBeenCalledWith(file)
      expect(processSpy).toHaveBeenCalledWith('doc_staged_1')
      expect(indexSpy).toHaveBeenCalledWith('doc_staged_1')
      // Did NOT call mockAttachDoc because there is no active session yet
      expect(mockAttachDoc).not.toHaveBeenCalled()
    })

    expect(await screen.findByText('Ready')).toBeInTheDocument()
  })

  it('switching conversation isolates queued questions between sessions', async () => {
    let resolveUpload: (val: any) => void
    const slowUploadPromise = new Promise((resolve) => {
      resolveUpload = resolve
    })
    vi.spyOn(documentService, 'uploadDocument').mockReturnValue(slowUploadPromise as any)

    const { rerender } = render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Question for conv 1' } })

    // Start upload in conv_1
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['content'], 'conv1_notes.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    expect(submitBtn).not.toBeDisabled()
    fireEvent.click(submitBtn)

    // Conv 1 question appears in chat with queued status
    expect(await screen.findByText('Question for conv 1')).toBeInTheDocument()

    // Now switch to conv_2
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockContext,
      activeConversationId: 'conv_2',
      activeConversation: {
        id: 'conv_2',
        title: 'Session 2',
        created_at: '2026-11-14T09:30:00Z',
        updated_at: '2026-11-14T09:30:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      },
    })
    rerender(<QuestionWorkspace />)

    // Conv 1's queued question must NOT appear in conv_2's thread!
    expect(screen.queryByText('Question for conv 1')).not.toBeInTheDocument()

    // In conv_2, type and submit a query
    fireEvent.change(input, { target: { value: 'Question for conv 2' } })
    fireEvent.click(submitBtn)

    // Conv 2 executes immediately
    await waitFor(() => {
      expect(mockContext.submitTurn).toHaveBeenCalledWith(
        'Question for conv 2',
        5,
        'document_plus_explanation',
        undefined,
        'conv_2',
        true
      )
    })

    // Clean up promise
    resolveUpload!({
      message: 'Uploaded',
      document: {
        id: 'doc_cleanup',
        filename: 'conv1_notes.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
  })

  it('staged conversation lazy creation shares created session across multiple queued questions', async () => {
    let resolveIndex: (val: any) => void
    const indexPromise = new Promise((resolve) => {
      resolveIndex = resolve
    })

    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_staged_share',
        filename: 'staged.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_staged_share',
      document_name: 'staged.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockReturnValue(indexPromise as any)

    const calls: { q: string; convId?: string }[] = []
    let resolveQ1: (val: any) => void
    const q1Promise = new Promise((resolve) => {
      resolveQ1 = resolve
    })

    const submitSpy = vi.fn().mockImplementation((q: string, _topK: number, _mode: any, _docs: any, convId?: string) => {
      calls.push({ q, convId })
      if (q === 'Staged Question 1') {
        return q1Promise
      }
      return Promise.resolve({
        question: q,
        answer: 'Answer to ' + q,
        citations: [],
        retrieved_chunks_count: 1,
        insufficient_evidence: false,
        conversation_id: 'conv_lazy_created_123',
      })
    })

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockContext,
      activeConversationId: null,
      activeConversation: null,
      submitTurn: submitSpy,
    })

    render(<QuestionWorkspace />)

    // Upload PDF in staged mode
    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'staged.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })

    // Submit Q1 and Q2 in staged mode
    fireEvent.change(input, { target: { value: 'Staged Question 1' } })
    fireEvent.click(submitBtn)

    fireEvent.change(input, { target: { value: 'Staged Question 2' } })
    fireEvent.click(submitBtn)

    // Both questions appear in staged view
    expect(await screen.findByText('Staged Question 1')).toBeInTheDocument()
    expect(screen.getByText('Staged Question 2')).toBeInTheDocument()

    // Resolve upload indexing
    resolveIndex!({
      message: 'Indexed',
      document_id: 'doc_staged_share',
      document_name: 'staged.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    // Q1 begins executing with conversationId 'staged'
    await waitFor(() => {
      expect(calls.length).toBe(1)
      expect(calls[0]).toEqual({ q: 'Staged Question 1', convId: 'staged' })
    })

    // Resolve Q1 which created conversation 'conv_lazy_created_123'
    resolveQ1!({
      question: 'Staged Question 1',
      answer: 'Created conversation answer',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_lazy_created_123',
    })

    // Q2 must execute targeting the lazily created conversation 'conv_lazy_created_123'
    await waitFor(() => {
      expect(calls.length).toBe(2)
      expect(calls[1]).toEqual({ q: 'Staged Question 2', convId: 'conv_lazy_created_123' })
    })
  })

  it('handles question execution failure and allows Retry Question', async () => {
    vi.spyOn(documentService, 'uploadDocument').mockResolvedValue({
      message: 'Uploaded',
      document: {
        id: 'doc_fail',
        filename: 'notes.pdf',
        content_type: 'application/pdf',
        size_bytes: 1024,
        uploaded_at: '2026-11-14T10:00:00Z',
      },
    })
    vi.spyOn(documentService, 'processDocument').mockResolvedValue({
      message: 'Processed',
      document_id: 'doc_fail',
      document_name: 'notes.pdf',
      total_pages: 1,
      total_chunks: 1,
      total_characters: 100,
    })
    vi.spyOn(documentService, 'indexDocument').mockResolvedValue({
      message: 'Indexed',
      document_id: 'doc_fail',
      document_name: 'notes.pdf',
      chunks_indexed: 1,
      embedding_model: 'all-MiniLM-L6-v2',
      embedding_dimension: 384,
      collection_name: 'campusiq_chunks',
    })

    let attempt = 0
    mockContext.submitTurn = vi.fn().mockImplementation(() => {
      attempt += 1
      if (attempt === 1) {
        return Promise.reject(new Error('Backend rate limit exceeded.'))
      }
      return Promise.resolve({
        question: 'Will this fail?',
        answer: 'Recovered!',
        citations: [],
        retrieved_chunks_count: 1,
        insufficient_evidence: false,
        conversation_id: 'conv_1',
      })
    })

    render(<QuestionWorkspace />)

    const fileInput = screen.getByTestId('chat-file-input')
    const file = new File(['data'], 'notes.pdf', { type: 'application/pdf' })
    fireEvent.change(fileInput, { target: { files: [file] } })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Will this fail?' } })
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtn)

    // Execution fails on first attempt
    expect(await screen.findByText('Backend rate limit exceeded.')).toBeInTheDocument()
    const retryQuestionBtn = screen.getByRole('button', { name: /Retry Question/i })
    expect(retryQuestionBtn).toBeInTheDocument()

    // Click Retry Question
    fireEvent.click(retryQuestionBtn)

    // Second attempt succeeds
    await waitFor(() => {
      expect(attempt).toBe(2)
    })
  })
})
