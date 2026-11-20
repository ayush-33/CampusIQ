import React from 'react'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { App } from './App'
import * as conversationService from './services/conversationService'
import * as documentService from './services/documentService'
import * as qaService from './services/qaService'

describe('App End-to-End Component Flow', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
    window.HTMLElement.prototype.scrollIntoView = vi.fn()

    // Default document library mock
    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [
        {
          id: 'doc_1',
          filename: 'Algorithms_101.pdf',
          size_bytes: 2048,
          content_type: 'application/pdf',
          status: 'indexed',
          created_at: '2026-11-07T09:00:00Z',
          updated_at: '2026-11-07T09:00:00Z',
        },
      ],
      total: 1,
    })
  })

  it('renders initial view with empty conversations without auto-creating any session', async () => {
    const listSpy = vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })
    const createSpy = vi.spyOn(conversationService, 'createConversation')

    render(<App />)

    // Wait for conversations list to finish loading
    await waitFor(() => {
      expect(listSpy).toHaveBeenCalledTimes(1)
    })

    // Expect empty session indicators in the DOM
    expect(screen.getAllByText(/No sessions found/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/No Study Session Selected/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Start New Study Session/i).length).toBeGreaterThan(0)

    // Verify strict requirement: no auto-creation on empty load
    expect(createSpy).not.toHaveBeenCalled()
  })

  it('creates a new study session when Start New Study Session is clicked', async () => {
    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })

    const newConv = {
      id: 'conv_100',
      title: 'New Study Session',
      created_at: '2026-11-07T12:00:00Z',
      updated_at: '2026-11-07T12:00:00Z',
      document_count: 0,
      message_count: 0,
    }

    vi.spyOn(conversationService, 'createConversation').mockResolvedValue(newConv)
    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...newConv,
      documents: [],
    })
    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      limit: 50,
      offset: 0,
    })

    render(<App />)

    await waitFor(() => {
      expect(screen.getAllByText(/No Study Session Selected/i).length).toBeGreaterThan(0)
    })

    // Click Start New Study Session button
    const startBtns = screen.getAllByRole('button', { name: /Start New Study Session/i })
    fireEvent.click(startBtns[0])

    // Verify conversation created and active session view rendered
    await waitFor(() => {
      expect(screen.getAllByText(/Academic Study Session/i).length).toBeGreaterThan(0)
    })

    expect(screen.getAllByText(/No Documents Attached/i).length).toBeGreaterThan(0)
    expect(screen.getAllByRole('button', { name: /Manage Docs/i }).length).toBeGreaterThan(0)
  })

  it('opens document modal and attaches a document to the active session', async () => {
    const activeConv = {
      id: 'conv_100',
      title: 'Algorithms Midterm',
      created_at: '2026-11-07T12:00:00Z',
      updated_at: '2026-11-07T12:00:00Z',
      document_count: 0,
      message_count: 0,
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [activeConv],
      total: 1,
      skip: 0,
      limit: 20,
    })

    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...activeConv,
      documents: [],
    })

    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      limit: 50,
      offset: 0,
    })

    const attachSpy = vi.spyOn(conversationService, 'attachDocument').mockResolvedValue({
      id: 'doc_1',
      filename: 'Algorithms_101.pdf',
      content_type: 'application/pdf',
      file_size: 2048,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 10,
      total_chunks: 25,
      created_at: '2026-11-07T09:00:00Z',
    })

    render(<App />)

    // Select the study session from sidebar
    await waitFor(() => {
      expect(screen.getByText('Algorithms Midterm')).toBeInTheDocument()
    })
    fireEvent.click(screen.getByText('Algorithms Midterm'))

    // Wait for active conversation to load
    await waitFor(() => {
      expect(screen.getAllByRole('button', { name: /Manage Docs/i }).length).toBeGreaterThan(0)
    })

    // Click Manage Docs to open modal
    const manageBtns = screen.getAllByRole('button', { name: /Manage Docs/i })
    fireEvent.click(manageBtns[0])

    // Modal should be open
    await waitFor(() => {
      expect(screen.getByText(/Attached Academic Documents/i)).toBeInTheDocument()
    })
    expect(screen.getAllByText('Algorithms_101.pdf').length).toBeGreaterThan(0)

    // Click Attach button
    const attachBtn = screen.getByRole('button', { name: /^Attach$/i })
    fireEvent.click(attachBtn)

    await waitFor(() => {
      expect(attachSpy).toHaveBeenCalledWith('conv_100', 'doc_1')
    })
  })

  it('submits a question and renders user question and assistant answer with citations', async () => {
    const activeConv = {
      id: 'conv_100',
      title: 'Algorithms Midterm',
      created_at: '2026-11-07T12:00:00Z',
      updated_at: '2026-11-07T12:00:00Z',
      document_count: 1,
      message_count: 0,
    }

    const attachedDoc = {
      id: 'doc_1',
      filename: 'Algorithms_101.pdf',
      content_type: 'application/pdf',
      file_size: 2048,
      processing_status: 'completed',
      indexing_status: 'indexed',
      total_pages: 10,
      total_chunks: 25,
      created_at: '2026-11-07T09:00:00Z',
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [activeConv],
      total: 1,
      skip: 0,
      limit: 20,
    })

    vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...activeConv,
      documents: [attachedDoc],
    })

    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      limit: 50,
      offset: 0,
    })

    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'What is quicksort worst-case time complexity?',
      answer: 'Quicksort worst-case time complexity is O(n^2) when partitions are unbalanced [S1].',
      citations: [
        {
          source_id: 'S1',
          document_id: 'doc_1',
          document_name: 'Algorithms_101.pdf',
          page_number: 4,
          chunk_id: 'doc_1_c4',
          excerpt: 'The worst-case running time of quicksort is O(n^2).',
        },
      ],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_100',
      user_message_id: 'user_msg_10',
      assistant_message_id: 'asst_msg_10',
    })

    render(<App />)

    // Select the study session from sidebar
    await waitFor(() => {
      expect(screen.getByText('Algorithms Midterm')).toBeInTheDocument()
    })
    fireEvent.click(screen.getByText('Algorithms Midterm'))

    await waitFor(() => {
      expect(
        screen.getAllByLabelText(/Ask academic question/i).length
      ).toBeGreaterThan(0)
    })

    // Type question and submit
    const inputs = screen.getAllByLabelText(/Ask academic question/i)
    fireEvent.change(inputs[0], {
      target: { value: 'What is quicksort worst-case time complexity?' },
    })

    const submitBtns = screen.getAllByRole('button', { name: /Submit question/i })
    fireEvent.click(submitBtns[0])

    // Wait for submission and message render
    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          question: 'What is quicksort worst-case time complexity?',
          conversation_id: 'conv_100',
        })
      )
    })

    await waitFor(() => {
      expect(screen.getAllByText('What is quicksort worst-case time complexity?').length).toBeGreaterThan(0)
      expect(
        screen.getAllByText(/Quicksort worst-case time complexity is O\(n\^2\) when partitions are unbalanced/i).length
      ).toBeGreaterThan(0)
      expect(screen.getAllByText('Algorithms_101.pdf').length).toBeGreaterThan(0)
    })
  })

  it('opens with a fresh workspace on mount and loads conversation when clicked from sidebar', async () => {
    localStorage.setItem('vidyaai_active_conversation_id', 'conv_restored')

    const conv1 = {
      id: 'conv_1',
      title: 'Operating Systems',
      created_at: '2026-11-07T10:00:00Z',
      updated_at: '2026-11-07T10:00:00Z',
      document_count: 0,
      message_count: 0,
    }
    const convRestored = {
      id: 'conv_restored',
      title: 'Database Internals',
      created_at: '2026-11-07T11:00:00Z',
      updated_at: '2026-11-07T11:00:00Z',
      document_count: 0,
      message_count: 0,
    }

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [conv1, convRestored],
      total: 2,
      skip: 0,
      limit: 20,
    })

    const getConvSpy = vi.spyOn(conversationService, 'getConversation').mockResolvedValue({
      ...convRestored,
      documents: [],
    })

    vi.spyOn(conversationService, 'listConversationMessages').mockResolvedValue({
      messages: [],
      total: 0,
      limit: 50,
      offset: 0,
    })

    render(<App />)

    // On mount, conversations are listed in sidebar but no conversation is auto-loaded
    await waitFor(() => {
      expect(screen.getAllByText('Database Internals').length).toBeGreaterThan(0)
      expect(screen.getAllByText('Operating Systems').length).toBeGreaterThan(0)
    })
    expect(getConvSpy).not.toHaveBeenCalled()

    // Clicking a conversation in the sidebar loads it
    const convItem = screen.getAllByText('Database Internals')[0]
    fireEvent.click(convItem)

    await waitFor(() => {
      expect(getConvSpy).toHaveBeenCalledWith('conv_restored')
    })
  })
})
