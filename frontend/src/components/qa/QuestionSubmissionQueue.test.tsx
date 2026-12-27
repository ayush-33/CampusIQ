import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { ConversationProvider } from '../../context/ConversationContext'
import { QuestionWorkspace } from './QuestionWorkspace'
import * as conversationService from '../../services/conversationService'
import * as documentService from '../../services/documentService'
import * as qaService from '../../services/qaService'
import type { AskResponse } from '../../types/answer'

describe('Question Input Clearing & Queued Submission Flow', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
    window.HTMLElement.prototype.scrollIntoView = vi.fn()

    vi.spyOn(documentService, 'listDocuments').mockResolvedValue({
      documents: [],
      total: 0,
    })

    vi.spyOn(conversationService, 'listConversations').mockResolvedValue({
      conversations: [],
      total: 0,
      skip: 0,
      limit: 20,
    })
  })

  it('clears input immediately on Enter while response is still pending and keeps question visible', async () => {
    let resolveAsk: (val: AskResponse) => void
    const pendingAsk = new Promise<AskResponse>((resolve) => {
      resolveAsk = resolve
    })

    vi.spyOn(conversationService, 'createConversation').mockResolvedValue({
      id: 'conv_enter_1',
      title: 'Expert systems',
      created_at: '2026-12-08T10:00:00Z',
      updated_at: '2026-12-08T10:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    })
    vi.spyOn(qaService, 'askQuestion').mockReturnValue(pendingAsk)

    render(
      <ConversationProvider>
        <QuestionWorkspace />
      </ConversationProvider>
    )

    await waitFor(() => {
      expect(conversationService.listConversations).toHaveBeenCalledTimes(1)
    })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain the concept of an expert system.' } })
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false })

    // Input clears IMMEDIATELY without waiting for the backend response
    expect(input).toHaveValue('')

    // User can immediately start typing a follow-up while the first request is in-flight
    fireEvent.change(input, { target: { value: 'Give a medical example' } })
    expect(input).toHaveValue('Give a medical example')

    // Optimistic user message appears in thread once session creation finishes
    expect(await screen.findByText('Explain the concept of an expert system.')).toBeInTheDocument()

    resolveAsk!({
      question: 'Explain the concept of an expert system.',
      answer: 'An expert system emulates human expert decision-making.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_enter_1',
      user_message_id: 'u_1',
      assistant_message_id: 'a_1',
    })

    expect(
      await screen.findByText(/An expert system emulates human expert decision-making/i)
    ).toBeInTheDocument()
  })

  it('clears input immediately on Send click and queues follow-up questions in FIFO order', async () => {
    const convDetail = {
      id: 'conv_fifo',
      title: 'AI Fundamentals',
      created_at: '2026-12-08T10:00:00Z',
      updated_at: '2026-12-08T10:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    }
    vi.spyOn(conversationService, 'createConversation').mockResolvedValue(convDetail)

    let resolveQ1: (val: AskResponse) => void
    const q1Promise = new Promise<AskResponse>((resolve) => {
      resolveQ1 = resolve
    })
    let resolveQ2: (val: AskResponse) => void
    const q2Promise = new Promise<AskResponse>((resolve) => {
      resolveQ2 = resolve
    })

    const askedQuestions: string[] = []
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockImplementation(async (req) => {
      askedQuestions.push(req.question)
      if (req.question === 'First question?') return q1Promise
      return q2Promise
    })

    render(
      <ConversationProvider>
        <QuestionWorkspace />
      </ConversationProvider>
    )

    await waitFor(() => {
      expect(conversationService.listConversations).toHaveBeenCalledTimes(1)
    })

    const input = screen.getByLabelText(/Ask academic question/i)
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })

    // Submit Q1 via Send button
    fireEvent.change(input, { target: { value: 'First question?' } })
    fireEvent.click(submitBtn)
    expect(input).toHaveValue('')

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledTimes(1)
    })

    // Submit Q2 while Q1 is still awaiting backend
    fireEvent.change(input, { target: { value: 'Second question?' } })
    fireEvent.click(submitBtn)
    expect(input).toHaveValue('')

    // Q2 is shown in chat as queued while Q1 is still executing
    expect(await screen.findByText('Second question?')).toBeInTheDocument()
    expect(screen.getByText(/Queued — Waiting for previous turn to finish/i)).toBeInTheDocument()
    expect(askSpy).toHaveBeenCalledTimes(1)

    // Resolve Q1 -> Q2 should auto-execute next in FIFO order
    resolveQ1!({
      question: 'First question?',
      answer: 'Answer one.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_fifo',
      user_message_id: 'u1',
      assistant_message_id: 'a1',
    })

    expect(await screen.findByText('Answer one.')).toBeInTheDocument()

    await waitFor(() => {
      expect(askedQuestions).toEqual(['First question?', 'Second question?'])
    })

    resolveQ2!({
      question: 'Second question?',
      answer: 'Answer two.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_fifo',
      user_message_id: 'u2',
      assistant_message_id: 'a2',
    })

    expect(await screen.findByText('Answer two.')).toBeInTheDocument()
  })

  it('prevents accidental duplicate submissions on rapid repeated clicks', async () => {
    vi.spyOn(conversationService, 'createConversation').mockResolvedValue({
      id: 'conv_dup',
      title: 'Duplicate Guard',
      created_at: '2026-12-08T10:00:00Z',
      updated_at: '2026-12-08T10:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    })
    const askSpy = vi.spyOn(qaService, 'askQuestion').mockResolvedValue({
      question: 'What is caching?',
      answer: 'Caching stores computed results.',
      citations: [],
      retrieved_chunks_count: 1,
      insufficient_evidence: false,
      conversation_id: 'conv_dup',
      user_message_id: 'u1',
      assistant_message_id: 'a1',
    })

    render(
      <ConversationProvider>
        <QuestionWorkspace />
      </ConversationProvider>
    )

    await waitFor(() => {
      expect(conversationService.listConversations).toHaveBeenCalledTimes(1)
    })

    const input = screen.getByLabelText(/Ask academic question/i)
    const submitBtn = screen.getByRole('button', { name: /Submit question/i })

    fireEvent.change(input, { target: { value: 'What is caching?' } })
    fireEvent.click(submitBtn)
    fireEvent.click(submitBtn)

    await waitFor(() => {
      expect(askSpy).toHaveBeenCalledTimes(1)
    })
  })

  it('preserves failed question in thread with Retry Question button when generation fails', async () => {
    vi.spyOn(conversationService, 'createConversation').mockResolvedValue({
      id: 'conv_retry_imm',
      title: 'Retry Flow',
      created_at: '2026-12-08T10:00:00Z',
      updated_at: '2026-12-08T10:00:00Z',
      document_count: 0,
      message_count: 0,
      documents: [],
    })

    let calls = 0
    vi.spyOn(qaService, 'askQuestion').mockImplementation(async () => {
      calls += 1
      if (calls === 1) {
        throw new Error('Temporary Gemini timeout.')
      }
      return {
        question: 'Explain reinforcement learning.',
        answer: 'Reinforcement learning optimizes cumulative reward.',
        citations: [],
        retrieved_chunks_count: 1,
        insufficient_evidence: false,
        conversation_id: 'conv_retry_imm',
        user_message_id: 'u1',
        assistant_message_id: 'a1',
      }
    })

    render(
      <ConversationProvider>
        <QuestionWorkspace />
      </ConversationProvider>
    )

    await waitFor(() => {
      expect(conversationService.listConversations).toHaveBeenCalledTimes(1)
    })

    const input = screen.getByLabelText(/Ask academic question/i)
    fireEvent.change(input, { target: { value: 'Explain reinforcement learning.' } })
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false })

    expect(input).toHaveValue('')

    // Failed question remains visible with error and Retry Question button
    expect(await screen.findByText('Temporary Gemini timeout.')).toBeInTheDocument()
    expect(screen.getByText('Explain reinforcement learning.')).toBeInTheDocument()
    const retryBtn = screen.getByRole('button', { name: /Retry Question/i })

    fireEvent.click(retryBtn)

    expect(
      await screen.findByText('Reinforcement learning optimizes cumulative reward.')
    ).toBeInTheDocument()
    expect(calls).toBe(2)
  })
})
