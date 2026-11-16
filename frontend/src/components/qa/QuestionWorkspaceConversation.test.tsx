import React from 'react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { QuestionWorkspace } from './QuestionWorkspace'
import * as convContext from '../../context/ConversationContext'
import * as qaService from '../../services/qaService'
import * as documentService from '../../services/documentService'
import type { ConversationContextValue } from '../../context/ConversationContext'

describe('QuestionWorkspace with ConversationContext', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })
  })

  const mockActiveContext: ConversationContextValue = {
    conversations: [
      {
        id: 'conv_1',
        title: 'Neural Networks 101',
        created_at: '2026-11-07T10:00:00Z',
        updated_at: '2026-11-07T11:00:00Z',
        document_count: 2,
        message_count: 2,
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
      title: 'Neural Networks 101',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 2,
      message_count: 2,
      documents: [
        {
          id: 'doc_1',
          filename: 'Lecture_NN.pdf',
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
        filename: 'Lecture_NN.pdf',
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

    messages: [
      {
        id: 'msg_1',
        conversation_id: 'conv_1',
        role: 'user',
        content: 'What is a perceptron?',
        insufficient_evidence: false,
        retrieved_chunks_count: 0,
        created_at: '2026-11-07T10:00:00Z',
        citations: [],
      },
      {
        id: 'msg_2',
        conversation_id: 'conv_1',
        role: 'assistant',
        content: 'A perceptron is a single-layer neural unit.',
        insufficient_evidence: false,
        retrieved_chunks_count: 2,
        created_at: '2026-11-07T10:00:05Z',
        citations: [],
      },
    ],
    isLoadingMessages: false,
    messagesError: null,
    totalMessages: 2,
    hasOlderMessages: false,
    isLoadingOlderMessages: false,
    loadOlderMessages: vi.fn(),
    refreshMessages: vi.fn(),

    isSubmittingTurn: false,
    turnError: null,
    clearTurnError: vi.fn(),
    submitTurn: vi.fn(),
  }

  it('renders active conversation title and message thread when session is active', () => {
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(mockActiveContext)

    render(<QuestionWorkspace />)

    expect(screen.getByText('Neural Networks 101')).toBeInTheDocument()
    expect(screen.getByText(/1 document attached/i)).toBeInTheDocument()
    expect(screen.getByText('What is a perceptron?')).toBeInTheDocument()
    expect(screen.getByText('A perceptron is a single-layer neural unit.')).toBeInTheDocument()
  })

  it('submits question through context submitTurn in conversation mode', async () => {
    const submitSpy = vi.fn().mockResolvedValue({
      question: 'What is backprop?',
      answer: 'Backpropagation calculates gradients.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_1',
    })

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockActiveContext,
      submitTurn: submitSpy,
    })

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is backprop?' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    await React.act(async () => {
      fireEvent.click(submitBtn)
    })

    expect(submitSpy).toHaveBeenCalledWith('What is backprop?', 5, 'document_plus_explanation')
  })

  it('submits question with selected answer mode in conversation mode', async () => {
    const submitSpy = vi.fn().mockResolvedValue({
      question: 'Explain gradient descent',
      answer: 'Gradient descent minimizes loss.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      conversation_id: 'conv_1',
    })

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockActiveContext,
      submitTurn: submitSpy,
    })

    render(<QuestionWorkspace />)

    // Select Strict Document mode
    const strictBtn = screen.getByRole('button', { name: /Strict Document/i })
    fireEvent.click(strictBtn)
    expect(strictBtn).toHaveAttribute('aria-pressed', 'true')

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain gradient descent' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    await React.act(async () => {
      fireEvent.click(submitBtn)
    })

    expect(submitSpy).toHaveBeenCalledWith('Explain gradient descent', 5, 'strict_document')
  })

  it('shows welcome state with Start New Study Session button when no session is active', () => {
    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockActiveContext,
      activeConversationId: null,
      activeConversation: null,
    })

    render(<QuestionWorkspace />)

    expect(screen.getByText('No Study Session Selected')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Start New Study Session/i })).toBeInTheDocument()
  })

  it('allows submitting a question without active session (lazy conversation creation)', async () => {
    const submitSpy = vi.fn().mockResolvedValue({
      question: 'What is dynamic programming?',
      answer: 'Dynamic programming solves problems by breaking them into subproblems.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      conversation_id: 'conv_lazy_new',
    })

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue({
      ...mockActiveContext,
      activeConversationId: null,
      activeConversation: null,
      submitTurn: submitSpy,
    })

    render(<QuestionWorkspace />)

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'What is dynamic programming?' } })

    const submitBtn = screen.getByRole('button', { name: /Submit question/i })
    await React.act(async () => {
      fireEvent.click(submitBtn)
    })

    expect(submitSpy).toHaveBeenCalledWith('What is dynamic programming?', 5, 'document_plus_explanation')
    expect(screen.queryByText('Please select or create a study session first.')).not.toBeInTheDocument()
  })

  it('preserves search mode when switching to Search Passages in conversation context', async () => {
    const searchSpy = vi.spyOn(qaService, 'searchDocuments').mockResolvedValue({
      query: 'gradient descent',
      results_count: 0,
      results: [],
    })

    vi.spyOn(convContext, 'useConversationSafe').mockReturnValue(mockActiveContext)

    render(<QuestionWorkspace />)

    const searchModeBtn = screen.getByRole('button', { name: /Search Passages/i })
    fireEvent.click(searchModeBtn)

    expect(screen.getByText('Direct Vector Passage Retrieval')).toBeInTheDocument()

    const input = screen.getByLabelText(/Search academic passages/i)
    fireEvent.change(input, { target: { value: 'gradient descent' } })

    const submitBtn = screen.getByRole('button', { name: /Submit search/i })
    await React.act(async () => {
      fireEvent.click(submitBtn)
    })

    expect(searchSpy).toHaveBeenCalledTimes(1)
  })
})
