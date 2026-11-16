import React from 'react'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ConversationDocumentModal } from './ConversationDocumentModal'
import * as convContext from '../../context/ConversationContext'
import * as documentService from '../../services/documentService'
import type { ConversationContextValue } from '../../context/ConversationContext'

describe('ConversationDocumentModal', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  const mockContextDefaults: ConversationContextValue = {
    conversations: [],
    isLoadingConversations: false,
    conversationsError: null,
    totalConversations: 0,
    hasMoreConversations: false,
    loadMoreConversations: vi.fn(),
    refreshConversations: vi.fn(),

    activeConversationId: 'conv_1',
    activeConversation: {
      id: 'conv_1',
      title: 'Machine Learning Study',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 1,
      message_count: 0,
      documents: [
        {
          id: 'doc_1',
          filename: 'Lecture1.pdf',
          content_type: 'application/pdf',
          file_size: 1024,
          processing_status: 'completed',
          indexing_status: 'indexed',
          total_pages: 5,
          total_chunks: 10,
          created_at: '2026-11-07T09:00:00Z',
        },
      ],
    },
    isLoadingActiveConversation: false,
    activeConversationError: null,
    setActiveConversationId: vi.fn(),

    createConversation: vi.fn(),
    renameConversation: vi.fn(),
    deleteConversation: vi.fn(),

    attachedDocuments: [
      {
        id: 'doc_1',
        filename: 'Lecture1.pdf',
        content_type: 'application/pdf',
        file_size: 1024,
        processing_status: 'completed',
        indexing_status: 'indexed',
        total_pages: 5,
        total_chunks: 10,
        created_at: '2026-11-07T09:00:00Z',
      },
    ],
    isLoadingAttachedDocs: false,
    attachDocument: vi.fn(),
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

  it('renders library documents and reflects attachment status', async () => {
    vi.spyOn(convContext, 'useConversation').mockReturnValue(mockContextDefaults)
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(mockContextDefaults)
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc_1',
          filename: 'Lecture1.pdf',
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-11-07T09:00:00Z',
        },
        {
          id: 'doc_2',
          filename: 'Textbook.pdf',
          content_type: 'application/pdf',
          size_bytes: 2048,
          uploaded_at: '2026-11-07T09:30:00Z',
        },
      ],
      total: 2,
    })

    render(<ConversationDocumentModal isOpen={true} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText('Lecture1.pdf')).toBeInTheDocument()
      expect(screen.getByText('Textbook.pdf')).toBeInTheDocument()
    })

    expect(screen.getByRole('button', { name: /Attached/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Attach$/i })).toBeInTheDocument()
  })

  it('calls attachDocument when clicking Attach on an unattached document', async () => {
    const attachSpy = vi.fn().mockResolvedValue(undefined)
    const contextWithAttach = {
      ...mockContextDefaults,
      attachDocument: attachSpy,
    }
    vi.spyOn(convContext, 'useConversation').mockReturnValue(contextWithAttach)
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(contextWithAttach)
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc_2',
          filename: 'Textbook.pdf',
          content_type: 'application/pdf',
          size_bytes: 2048,
          uploaded_at: '2026-11-07T09:30:00Z',
        },
      ],
      total: 1,
    })

    render(<ConversationDocumentModal isOpen={true} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText('Textbook.pdf')).toBeInTheDocument()
    })

    const attachBtn = screen.getByRole('button', { name: /Attach$/i })
    await React.act(async () => {
      fireEvent.click(attachBtn)
    })

    expect(attachSpy).toHaveBeenCalledWith('doc_2')
  })

  it('calls detachDocument when clicking Attached on an attached document', async () => {
    const detachSpy = vi.fn().mockResolvedValue(undefined)
    const contextWithDetach = {
      ...mockContextDefaults,
      detachDocument: detachSpy,
    }
    vi.spyOn(convContext, 'useConversation').mockReturnValue(contextWithDetach)
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(contextWithDetach)
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc_1',
          filename: 'Lecture1.pdf',
          content_type: 'application/pdf',
          size_bytes: 1024,
          uploaded_at: '2026-11-07T09:00:00Z',
        },
      ],
      total: 1,
    })

    render(<ConversationDocumentModal isOpen={true} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText('Lecture1.pdf')).toBeInTheDocument()
    })

    const attachedBtn = screen.getByRole('button', { name: /Attached/i })
    await React.act(async () => {
      fireEvent.click(attachedBtn)
    })

    expect(detachSpy).toHaveBeenCalledWith('doc_1')
  })
})
