import React from 'react'
import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { MessageThread } from './MessageThread'
import type { MessageResponse } from '../../types/conversation'

describe('MessageThread', () => {
  const mockMessages: MessageResponse[] = [
    {
      id: 'msg_1',
      conversation_id: 'conv_1',
      role: 'user',
      content: 'What is deep learning?',
      insufficient_evidence: false,
      retrieved_chunks_count: 0,
      created_at: '2026-11-07T10:00:00Z',
      citations: [],
    },
    {
      id: 'msg_2',
      conversation_id: 'conv_1',
      role: 'assistant',
      content: 'Deep learning uses multilayer neural networks [S1].',
      insufficient_evidence: false,
      retrieved_chunks_count: 3,
      created_at: '2026-11-07T10:00:05Z',
      citations: [
        {
          id: 'cit_1',
          message_id: 'msg_2',
          document_id: 'doc_1',
          source_id: 'S1',
          document_name: 'DeepLearningBook.pdf',
          page_number: 12,
          chunk_id: 'chk_10',
          excerpt: 'Deep learning is based on representation learning.',
          created_at: '2026-11-07T10:00:05Z',
        },
      ],
    },
  ]

  it('renders welcome screen when message list is empty and attached documents exist', () => {
    render(
      <MessageThread
        messages={[]}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={false}
        onLoadOlderMessages={vi.fn()}
        attachedDocsCount={2}
        isSubmittingTurn={false}
      />
    )

    expect(screen.getByText('Academic Study Session')).toBeInTheDocument()
    expect(screen.getByText('Strictly Grounded')).toBeInTheDocument()
    expect(
      screen.getByText(/Scoped exclusively to your 2 attached documents/i)
    ).toBeInTheDocument()
  })

  it('renders warning when no documents are attached and messages is empty', () => {
    const modalTriggerSpy = vi.fn()
    render(
      <MessageThread
        messages={[]}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={false}
        onLoadOlderMessages={vi.fn()}
        attachedDocsCount={0}
        onOpenDocModal={modalTriggerSpy}
        isSubmittingTurn={false}
      />
    )

    expect(screen.getByText('No Documents Attached')).toBeInTheDocument()
    const attachBtn = screen.getByRole('button', { name: /Attach Course Documents/i })
    fireEvent.click(attachBtn)
    expect(modalTriggerSpy).toHaveBeenCalledTimes(1)
  })

  it('renders chronological user and assistant messages with citations', () => {
    render(
      <MessageThread
        messages={mockMessages}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={false}
        onLoadOlderMessages={vi.fn()}
        attachedDocsCount={1}
        isSubmittingTurn={false}
      />
    )

    expect(screen.getByText('What is deep learning?')).toBeInTheDocument()
    expect(screen.getByText(/Deep learning uses multilayer neural networks/i)).toBeInTheDocument()
    expect(screen.getByText('3 chunks analyzed')).toBeInTheDocument()
    expect(screen.getByText('[S1]')).toBeInTheDocument()
    expect(screen.getByText('DeepLearningBook.pdf')).toBeInTheDocument()
    expect(screen.getByText('Page 12')).toBeInTheDocument()
  })

  it('renders insufficient evidence alert when flagged on assistant message', () => {
    const insufficientMsg: MessageResponse[] = [
      {
        id: 'msg_3',
        conversation_id: 'conv_1',
        role: 'assistant',
        content: 'I could not find information regarding quantum teleportation.',
        insufficient_evidence: true,
        retrieved_chunks_count: 0,
        created_at: '2026-11-07T10:05:00Z',
        citations: [],
      },
    ]

    render(
      <MessageThread
        messages={insufficientMsg}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={false}
        onLoadOlderMessages={vi.fn()}
        attachedDocsCount={1}
        isSubmittingTurn={false}
      />
    )

    expect(
      screen.getByText('Insufficient Evidence in Attached Documents')
    ).toBeInTheDocument()
  })

  it('triggers onLoadOlderMessages when clicking load older messages', () => {
    const loadSpy = vi.fn()
    render(
      <MessageThread
        messages={mockMessages}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={true}
        onLoadOlderMessages={loadSpy}
        attachedDocsCount={1}
        isSubmittingTurn={false}
      />
    )

    const btn = screen.getByRole('button', { name: /Load older messages/i })
    fireEvent.click(btn)
    expect(loadSpy).toHaveBeenCalledTimes(1)
  })

  it('renders structured Document Evidence and Additional AI Explanation sections', () => {
    const structuredMessages: MessageResponse[] = [
      {
        id: 'msg_structured',
        conversation_id: 'conv_1',
        role: 'assistant',
        content:
          '### Document Evidence\nConvolutional layers apply spatial filters [S1].\n\n### Additional AI Explanation\nThink of a filter like a sliding magnifying glass searching for edges.',
        insufficient_evidence: false,
        retrieved_chunks_count: 2,
        created_at: '2026-11-07T10:10:00Z',
        citations: [],
      },
    ]

    render(
      <MessageThread
        messages={structuredMessages}
        isLoadingMessages={false}
        isLoadingOlderMessages={false}
        hasOlderMessages={false}
        onLoadOlderMessages={vi.fn()}
        attachedDocsCount={1}
        isSubmittingTurn={false}
      />
    )

    expect(screen.getByText('Document Evidence')).toBeInTheDocument()
    expect(screen.getByText('Additional AI Explanation')).toBeInTheDocument()
    expect(screen.getByText(/Convolutional layers apply spatial filters/i)).toBeInTheDocument()
    expect(screen.getByText(/Think of a filter like a sliding magnifying glass/i)).toBeInTheDocument()
  })
})

