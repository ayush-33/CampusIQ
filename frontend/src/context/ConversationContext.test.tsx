import React from 'react'
import { renderHook, act, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ConversationProvider, useConversation, generateConversationTitle } from './ConversationContext'
import * as conversationService from '../services/conversationService'
import * as qaService from '../services/qaService'

describe('ConversationContext', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  it('renders initial state with empty conversations without auto-creating one', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    expect(result.current.conversations).toEqual([])
    expect(result.current.activeConversationId).toBeNull()
    expect(result.current.activeConversation).toBeNull()
    expect(result.current.messages).toEqual([])
  })

  it('opens fresh workspace with null active conversation on initial mount even when list is not empty', async () => {
    const mockSummary = {
      id: 'conv_1',
      title: 'Session 1',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 1,
      message_count: 2,
    }
    const mockDetail = {
      ...mockSummary,
      documents: [
        {
          id: 'doc_1',
          filename: 'Doc1.pdf',
          content_type: 'application/pdf',
          file_size: 1024,
          processing_status: 'completed',
          indexing_status: 'indexed',
          total_pages: 1,
          total_chunks: 2,
          created_at: '2026-11-07T09:00:00Z',
        },
      ],
    }
    const mockMessages = {
      messages: [
        {
          id: 'msg_1',
          conversation_id: 'conv_1',
          role: 'user' as const,
          content: 'Hello',
          insufficient_evidence: false,
          retrieved_chunks_count: 0,
          created_at: '2026-11-07T10:05:00Z',
          citations: [],
        },
      ],
      total: 1,
      skip: 0,
      limit: 50,
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [mockSummary],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue(mockDetail)
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue(mockMessages)

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    // Issue 2: Must NOT automatically select the conversation on mount
    expect(result.current.conversations).toHaveLength(1)
    expect(result.current.activeConversationId).toBeNull()
    expect(result.current.activeConversation).toBeNull()
    expect(result.current.messages).toEqual([])

    // Selecting it explicitly loads conversation details and messages
    await act(async () => {
      await result.current.setActiveConversationId('conv_1')
    })

    expect(result.current.activeConversationId).toBe('conv_1')
    expect(result.current.activeConversation).toEqual(mockDetail)
    expect(result.current.attachedDocuments).toEqual(mockDetail.documents)
    expect(result.current.messages).toHaveLength(1)
  })

  it('creates a new conversation and sets it active', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })
    const newDetail = {
      id: 'conv_new',
      title: 'New Study Session',
      created_at: '2026-11-07T12:00:00Z',
      updated_at: '2026-11-07T12:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    }
    vi.spyOn(conversationService, 'createConversation').mockResolvedValue(newDetail)
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue(newDetail)
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.createConversation('New Study Session')
    })

    expect(result.current.activeConversationId).toBe('conv_new')
    expect(result.current.conversations).toHaveLength(1)
    expect(result.current.conversations[0].title).toBe('New Study Session')
  })

  it('renames a conversation and updates state', async () => {
    const mockSummary = {
      id: 'conv_1',
      title: 'Old Title',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
    }
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [mockSummary],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...mockSummary,
      documents: [],
    })
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })
    vi.spyOn(conversationService, 'updateConversation').mockResolvedValue({
      ...mockSummary,
      title: 'Renamed Title',
      updated_at: '2026-11-07T11:30:00Z',
      documents: [],
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_1')
    })

    await act(async () => {
      await result.current.renameConversation('conv_1', 'Renamed Title')
    })

    expect(result.current.conversations[0].title).toBe('Renamed Title')
    expect(result.current.activeConversation?.title).toBe('Renamed Title')
  })

  it('deletes a conversation and falls back cleanly', async () => {
    const conv1 = {
      id: 'conv_1',
      title: 'Session 1',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
    }
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [conv1],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...conv1,
      documents: [],
    })
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })
    vi.spyOn(conversationService, 'deleteConversation').mockResolvedValue(undefined)

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_1')
    })

    await act(async () => {
      await result.current.deleteConversation('conv_1')
    })

    expect(result.current.conversations).toHaveLength(0)
    expect(result.current.activeConversationId).toBeNull()
  })

  it('lazily creates conversation with deterministic title and submits turn if no conversation is active', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })

    const createSpy = vi.spyOn(conversationService, 'createConversation').mockResolvedValue({
      id: 'conv_lazy_1',
      title: 'Backpropagation',
      created_at: '2026-11-14T10:00:00Z',
      updated_at: '2026-11-14T10:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    })

    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'What is backpropagation?',
      answer: 'Backpropagation computes gradients via chain rule.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      conversation_id: 'conv_lazy_1',
      user_message_id: 'user_1',
      assistant_message_id: 'asst_1',
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    expect(result.current.activeConversationId).toBeNull()

    await act(async () => {
      await result.current.submitTurn('What is backpropagation?')
    })

    expect(createSpy).toHaveBeenCalledWith({ title: 'Backpropagation' })
    expect(askSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        question: 'What is backpropagation?',
        conversation_id: 'conv_lazy_1',
      })
    )
    expect(result.current.activeConversationId).toBe('conv_lazy_1')
    expect(result.current.messages).toHaveLength(2)
  })

  it('prevents duplicate conversation creation on rapid submission', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })

    let resolveCreate: (value: any) => void
    const createPromise = new Promise((resolve) => {
      resolveCreate = resolve
    })

    const createSpy = vi.spyOn(conversationService, 'createConversation').mockImplementation(() => createPromise as any)

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    let firstPromise: Promise<any>
    act(() => {
      firstPromise = result.current.submitTurn('Explain quantum entanglement')
    })

    // Second call immediately while first is in-flight must be rejected synchronously
    let duplicateError: Error | null = null
    await act(async () => {
      try {
        await result.current.submitTurn('Explain quantum entanglement')
      } catch (e) {
        duplicateError = e as Error
      }
    })

    expect(duplicateError?.message).toBe('A question submission is already in progress.')
    expect(createSpy).toHaveBeenCalledTimes(1)

    // Complete the first call
    vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'Explain quantum entanglement',
      answer: 'Entangled particles share quantum states.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      conversation_id: 'conv_quantum',
    })

    await act(async () => {
      resolveCreate!({
        id: 'conv_quantum',
        title: 'Quantum entanglement',
        created_at: '2026-11-14T10:00:00Z',
        updated_at: '2026-11-14T10:00:00Z',
        document_count: 0,
        message_count: 0,
        documents: [],
      })
      await firstPromise!
    })

    expect(createSpy).toHaveBeenCalledTimes(1)
  })

  it('preserves manually renamed conversation title upon submitting a turn', async () => {
    const customConv = {
      id: 'conv_custom',
      title: 'My Custom Exam Notes',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [customConv],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue(customConv)
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })
    vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'Explain depth-first search',
      answer: 'DFS traverses deep into graph nodes.',
      citations: [],
      retrieved_chunks_count: 0,
      insufficient_evidence: false,
      conversation_id: 'conv_custom',
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_custom')
    })

    await waitFor(() => {
      expect(result.current.activeConversationId).toBe('conv_custom')
    })

    await act(async () => {
      await result.current.submitTurn('Explain depth-first search')
    })

    expect(result.current.activeConversation?.title).toBe('My Custom Exam Notes')
    expect(result.current.conversations[0].title).toBe('My Custom Exam Notes')
  })

  it('generates deterministic titles and handles greetings and length limits', () => {
    expect(generateConversationTitle('hi')).toBe('General Inquiry')
    expect(generateConversationTitle('hello')).toBe('General Inquiry')
    expect(generateConversationTitle('hi how are you doing')).toBe('General Inquiry')
    expect(generateConversationTitle('good morning')).toBe('General Inquiry')
    expect(generateConversationTitle('thanks')).toBe('General Inquiry')
    expect(generateConversationTitle('thank you')).toBe('General Inquiry')
    expect(generateConversationTitle('what is dynamic programming?')).toBe('Dynamic programming')
    expect(generateConversationTitle('can you explain neural networks')).toBe('Neural networks')
    expect(generateConversationTitle('hi, explain vectors from my PDF')).toBe('Vectors from my PDF')
    expect(generateConversationTitle('hello, summarize chapter 2')).toBe('Chapter 2')
    expect(generateConversationTitle('')).toBe('New Chat')

    const longQ = 'explain the intricate details of distributed consensus algorithms like Raft and Paxos in modern cloud databases'
    const title = generateConversationTitle(longQ)
    expect(title.length).toBeLessThanOrEqual(40)
    expect(title.endsWith('...')).toBe(true)
  })

  it('optimistically appends user message and persists turn with server IDs', async () => {
    const conv1 = {
      id: 'conv_1',
      title: 'Session 1',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
    }
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [conv1],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...conv1,
      documents: [],
    })
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })

    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'What is overfitting?',
      answer: 'Overfitting occurs when a model learns noise [S1].',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc_1',
          document_name: 'ML.pdf',
          page_number: 14,
          chunk_id: 'chk_1',
          excerpt: 'Overfitting occurs when a model fits noise.',
        },
      ],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_1',
      user_message_id: 'user_msg_101',
      assistant_message_id: 'asst_msg_202',
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_1')
    })

    await act(async () => {
      await result.current.submitTurn('What is overfitting?', 5)
    })

    expect(askSpy).toHaveBeenCalledWith({
      question: 'What is overfitting?',
      top_k: 5,
      conversation_id: 'conv_1',
      answer_mode: 'document_plus_explanation',
    })

    expect(result.current.messages).toHaveLength(2)
    expect(result.current.messages[0].id).toBe('user_msg_101')
    expect(result.current.messages[0].content).toBe('What is overfitting?')
    expect(result.current.messages[1].id).toBe('asst_msg_202')
    expect(result.current.messages[1].content).toContain('Overfitting occurs')
    expect(result.current.messages[1].citations).toHaveLength(1)
  })

  it('attaches and detaches documents correctly', async () => {
    const conv1 = {
      id: 'conv_1',
      title: 'Session 1',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
    }
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [conv1],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...conv1,
      documents: [],
    })
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })

    const mockAttached = {
      id: 'doc_100',
      title: 'Syllabus.pdf',
      filename: 'Syllabus.pdf',
      content_type: 'application/pdf',
      file_size: 2048,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 2,
      total_chunks: 5,
      created_at: '2026-11-07T08:00:00Z',
    }
    vi.spyOn(conversationService, 'attachDocument').mockResolvedValue(mockAttached)
    vi.spyOn(conversationService, 'detachDocument').mockResolvedValue(undefined)

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_1')
    })

    await act(async () => {
      await result.current.attachDocument('doc_100')
    })

    expect(result.current.attachedDocuments).toHaveLength(1)
    expect(result.current.attachedDocuments[0].id).toBe('doc_100')
    expect(result.current.activeConversation?.document_count).toBe(1)

    await act(async () => {
      await result.current.detachDocument('doc_100')
    })

    expect(result.current.attachedDocuments).toHaveLength(0)
    expect(result.current.activeConversation?.document_count).toBe(0)
  })

  it('attaches staged documents during lazy conversation creation before asking question', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })

    const newConvDetail = {
      id: 'conv_lazy_with_docs',
      title: 'Graph Theory',
      created_at: '2026-11-14T11:00:00Z',
      updated_at: '2026-11-14T11:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    }

    const createSpy = vi.spyOn(conversationService, 'createConversation').mockResolvedValue(newConvDetail)
    const attachSpy = vi.spyOn(conversationService, 'attachDocument').mockResolvedValue({
      id: 'doc_graph',
      filename: 'graphs.pdf',
      content_type: 'application/pdf',
      file_size: 1024,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 5,
      total_chunks: 10,
      created_at: '2026-11-14T10:00:00Z',
    })
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'What is Dijkstra algorithm?',
      answer: 'Dijkstra finds the shortest path [S1].',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc_graph',
          document_name: 'graphs.pdf',
          page_number: 1,
          chunk_id: 'chk_1',
          excerpt: 'Dijkstra finds shortest paths.',
        },
      ],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_lazy_with_docs',
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    expect(result.current.activeConversationId).toBeNull()

    await act(async () => {
      await result.current.submitTurn('What is Dijkstra algorithm?', 5, 'strict_document', ['doc_graph'])
    })

    expect(createSpy).toHaveBeenCalledWith({ title: 'Dijkstra algorithm' })
    expect(attachSpy).toHaveBeenCalledWith('conv_lazy_with_docs', 'doc_graph')
    expect(askSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        question: 'What is Dijkstra algorithm?',
        conversation_id: 'conv_lazy_with_docs',
        answer_mode: 'strict_document',
      })
    )
    expect(result.current.attachedDocuments).toHaveLength(1)
    expect(result.current.attachedDocuments[0].id).toBe('doc_graph')
  })

  it('attaches staged documents to existing active conversation before asking question', async () => {
    const existingConv = {
      id: 'conv_existing',
      title: 'Algorithms',
      created_at: '2026-11-14T09:00:00Z',
      updated_at: '2026-11-14T09:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [existingConv],
      total: 1,
      skip: 0,
      limit: 20,
    })
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue(existingConv)
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      skip: 0,
      limit: 50,
    })

    const attachSpy = vi.spyOn(conversationService, 'attachDocument').mockResolvedValue({
      id: 'doc_sort',
      filename: 'sorting.pdf',
      content_type: 'application/pdf',
      file_size: 2048,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 3,
      total_chunks: 6,
      created_at: '2026-11-14T09:30:00Z',
    })
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'Explain Quicksort',
      answer: 'Quicksort is divide and conquer [S1].',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_existing',
    })

    const wrapper: React.FC<{ children: React.ReactNode }> = ({ children }) => (
      <ConversationProvider>{children}</ConversationProvider>
    )

    const { result } = renderHook(() => useConversation(), { wrapper })

    await waitFor(() => {
      expect(result.current.isLoadingConversations).toBe(false)
    })

    await act(async () => {
      await result.current.setActiveConversationId('conv_existing')
    })

    await act(async () => {
      await result.current.submitTurn('Explain Quicksort', 5, 'document_plus_explanation', ['doc_sort'])
    })

    expect(attachSpy).toHaveBeenCalledWith('conv_existing', 'doc_sort')
    expect(askSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        question: 'Explain Quicksort',
        conversation_id: 'conv_existing',
      })
    )
    expect(result.current.attachedDocuments).toHaveLength(1)
    expect(result.current.attachedDocuments[0].id).toBe('doc_sort')
  })
})
