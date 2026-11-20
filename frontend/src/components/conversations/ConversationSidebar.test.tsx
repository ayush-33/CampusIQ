import React from 'react'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ConversationSidebar } from './ConversationSidebar'
import * as convContext from '../../context/ConversationContext'
import type { ConversationContextValue } from '../../context/ConversationContext'

describe('ConversationSidebar', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  const mockContextDefaults: ConversationContextValue = {
    conversations: [
      {
        id: 'conv_1',
        title: 'Algorithms Midterm',
        created_at: '2026-11-07T10:00:00Z',
        updated_at: '2026-11-07T11:00:00Z',
        document_count: 2,
        message_count: 4,
      },
      {
        id: 'conv_2',
        title: 'Deep Learning Seminar',
        created_at: '2026-11-07T08:00:00Z',
        updated_at: '2026-11-07T09:00:00Z',
        document_count: 1,
        message_count: 0,
      },
    ],
    isLoadingConversations: false,
    conversationsError: null,
    totalConversations: 2,
    hasMoreConversations: false,
    loadMoreConversations: vi.fn(),
    refreshConversations: vi.fn(),

    activeConversationId: 'conv_1',
    activeConversation: null,
    isLoadingActiveConversation: false,
    activeConversationError: null,
    setActiveConversationId: vi.fn(),

    createConversation: vi.fn(),
    renameConversation: vi.fn(),
    deleteConversation: vi.fn(),

    attachedDocuments: [],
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

  it('renders conversations list with titles and counts', () => {
    vi.spyOn(convContext, 'useConversation').mockReturnValue(mockContextDefaults)

    render(<ConversationSidebar />)

    expect(screen.getByText('Algorithms Midterm')).toBeInTheDocument()
    expect(screen.getByText('Deep Learning Seminar')).toBeInTheDocument()
    expect(screen.getByText('2 docs')).toBeInTheDocument()
    expect(screen.getByText('4 msgs')).toBeInTheDocument()
    expect(screen.getByText('2 total')).toBeInTheDocument()
  })

  it('clears active conversation to open fresh workspace when New Study Session button is clicked', async () => {
    const selectSpy = vi.fn().mockResolvedValue(undefined)
    vi.spyOn(convContext, 'useConversation').mockReturnValue({
      ...mockContextDefaults,
      setActiveConversationId: selectSpy,
    })

    render(<ConversationSidebar />)

    const newBtn = screen.getByRole('button', { name: /New Study Session/i })
    await React.act(async () => {
      fireEvent.click(newBtn)
    })

    expect(selectSpy).toHaveBeenCalledWith(null)
  })

  it('triggers setActiveConversationId when a conversation is clicked', () => {
    const selectSpy = vi.fn()
    vi.spyOn(convContext, 'useConversation').mockReturnValue({
      ...mockContextDefaults,
      setActiveConversationId: selectSpy,
    })

    render(<ConversationSidebar />)

    fireEvent.click(screen.getByText('Deep Learning Seminar'))
    expect(selectSpy).toHaveBeenCalledWith('conv_2')
  })

  it('supports inline title renaming', async () => {
    const renameSpy = vi.fn().mockResolvedValue(undefined)
    vi.spyOn(convContext, 'useConversation').mockReturnValue({
      ...mockContextDefaults,
      renameConversation: renameSpy,
    })

    render(<ConversationSidebar />)

    // Click rename button for Algorithms Midterm
    const renameBtn = screen.getByLabelText('Rename Algorithms Midterm')
    fireEvent.click(renameBtn)

    const input = screen.getByDisplayValue('Algorithms Midterm')
    expect(input).toBeInTheDocument()

    fireEvent.change(input, { target: { value: 'Advanced Algorithms' } })
    fireEvent.click(screen.getByLabelText('Save title'))

    await waitFor(() => {
      expect(renameSpy).toHaveBeenCalledWith('conv_1', 'Advanced Algorithms')
    })
  })

  it('opens delete confirmation modal when delete icon is clicked', () => {
    vi.spyOn(convContext, 'useConversation').mockReturnValue(mockContextDefaults)

    render(<ConversationSidebar />)

    const deleteBtn = screen.getByLabelText('Delete Algorithms Midterm')
    fireEvent.click(deleteBtn)

    expect(screen.getByText('Delete Study Session?')).toBeInTheDocument()
  })
})
